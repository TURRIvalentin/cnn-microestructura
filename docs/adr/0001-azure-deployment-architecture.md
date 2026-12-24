# ADR 0001 — Azure deployment architecture

- **Status:** accepted (2026-12-20)
- **Phase:** 5
- **Deciders:** project owner

## Context

Phase 4 produced a model-agnostic API image (FastAPI + ONNX Runtime, about 115 MB
compressed) and a model bundle (`model.onnx`, `head.npz`, `model.json`, about 46 MB) that must
never be committed or baked into the image. Phase 5 publishes a low-traffic demo on Azure,
deployed from GitHub, with a small and predictable bill.

Owner decisions (2026-12-20): region `eastus2`; Azure Container Registry Basic with managed
identity; minimum replicas 0 and maximum 2; `/health` public; a keyless public demo with
strict limits, API keys for programmatic use (see [ADR 0002](0002-public-access-and-cost-ceiling.md)).

## Decision

One resource group, everything declared in Bicep (`infra/`):

| resource | configuration |
|---|---|
| User-assigned managed identity `id-dferrite-app` | the app's only identity; roles: `AcrPull` (registry), `Storage Blob Data Reader` (container `models` only), `Key Vault Secrets User` (vault) |
| Azure Container Registry, Basic | admin user disabled; pulled with the managed identity |
| Storage account (models) | private container `models`; `allowBlobPublicAccess=false`, `allowSharedKeyAccess=false`, TLS 1.2, HTTPS only |
| Storage account (web) | static website (`$web`) for the demo page only; no model or data |
| Key Vault, RBAC mode | soft delete + purge protection; secret `api-keys`; referenced as a Container Apps secret through the identity |
| Log Analytics + Application Insights | workspace-based, 30-day retention, daily ingestion cap |
| Container Apps environment (Consumption) + app | external HTTPS ingress only (`allowInsecure=false`); 0.5 vCPU / 1 GiB; min 0, max 2 replicas; HTTP scale rule; liveness/readiness probes on `/health` |
| Budget on the resource group | alerts at 50/80/100 % of actual and 100 % of forecast spend |

### Model loading and verification

The image stays model-agnostic. At start-up the app:

1. gets a token for `https://storage.azure.com/` from the Container Apps identity endpoint
   (`IDENTITY_ENDPOINT` / `IDENTITY_HEADER`, `api-version=2019-08-01`, `client_id` of the
   user-assigned identity);
2. downloads the three bundle files **into memory** (no disk; works with a read-only root
   filesystem) with a size cap, timeouts and retries;
3. checks the SHA-256 of every file against `deploy/model.lock.json`, committed to git and
   passed to the app as environment variables by Bicep (`loadJsonContent`);
4. loads the bundle (which checks `model.onnx` and `head.npz` against `model.json` again).

Any mismatch or failure leaves the model unloaded: `/health` answers 503, the readiness probe
fails and no traffic is routed to that replica. After each deploy the workflow checks that
`/health` reports the `onnx_sha256` of `model.lock.json`.

*Why the identity endpoint over the Azure SDK:* two documented HTTP calls in the standard
library avoid adding `azure-identity`/`azure-storage-blob` and their dependency tree
(`msal`, `cryptography`, …) to a small image whose dependencies are audited and hash-pinned.
The trade-off is owning about 80 lines of client code, covered by tests against a fake server.

### GitHub → Azure (OIDC)

- A second user-assigned identity, `id-dferrite-deploy`, with a federated credential for
  `repo:TURRIvalentin/cnn-microestructura:ref:refs/heads/main` (subject format replaced by
  amendment 2, branch binding replaced by an environment in amendment 4). No Azure secret is
  stored in GitHub.
- **Required reviewers are not available** for environments in private repositories outside
  GitHub Enterprise ("If you are on a GitHub Free, GitHub Pro, or GitHub Team plan, required
  reviewers are only available for public repositories", GitHub Docs, checked 2026-12-20).
  The manual gate is therefore:
  - `deploy.yml` runs only on `workflow_dispatch`, only from `main`, only for the repository
    owner (`github.actor == github.repository_owner`);
  - input `action` defaults to `what-if`, which only previews changes;
  - `action: deploy` also requires input `confirm` to equal the commit's short SHA.
- Roles of `id-dferrite-deploy`, scoped to the resource group: `Contributor`, and
  `Role Based Access Control Administrator` **with a condition** that only allows assigning
  `AcrPull`, `AcrPush`, `Storage Blob Data Reader`, `Storage Blob Data Contributor` and
  `Key Vault Secrets User`.
- The owner runs the one-time bootstrap (resource group, deploy identity, federated
  credential, role assignments, API key and model upload) with their own `az login`. Claude
  does not run any Azure command without the owner's explicit confirmation.

### What is not used, and why

- **Private endpoints / VNet:** they would add an hourly management charge and more resources;
  the model is not secret (it can be reproduced from public data) and access is controlled by
  Entra ID RBAC without shared keys.
- **API Management / Front Door WAF:** fixed monthly cost far above the expected bill; the
  limits live in the app (ADR 0002).
- **Azure SDK in the image:** see above.

## Consequences

- Scale to zero means a cold start (image pull + model download + session creation, expected
  10–40 s); the demo page shows a message while it waits (ADR 0002).
- Rate limits are per replica (in memory); with at most 2 replicas the effective limit is at
  most twice the configured value.
- The OIDC trust is bound to the `main` branch, not to an environment; any workflow on `main`
  could request the token, so only `deploy.yml` uses `azure/login`, and the repository stays
  private with a single collaborator.
- Teardown is `az group delete` on the resource group (destructive; only with the owner's
  confirmation); Key Vault purge protection keeps the vault name reserved for its retention
  period.

## Amendment 1 (2026-12-20): details settled while writing the Bicep and the workflow

- **Key Vault without purge protection.** Soft delete is kept (7 days) but purge protection
  is off, so the temporary-deployment strategy of ADR 0002 (teardown, then redeploy with the
  same names) works; `teardown.sh` purges the vault. The vault's only secret is the API key
  list, which is regenerated for each window. This replaces "soft delete + purge
  protection" in the table above.
- **Deployment identity in its own resource group** (`rg-dferrite-cicd`), so deleting the
  application group does not delete the OIDC trust.
- **Two deployment stages.** The container app references the Key Vault secret `api-keys`
  and downloads the model at start-up, so both must exist before the app does: stage
  `infra` creates everything except the app; the owner then sets the key and uploads the
  model; stage `full` adds the image, the app and the demo page. The first stage also lets
  role assignments propagate before the app needs them.
- **Demo page on a static website** in a second storage account, enabled and filled by the
  workflow with Entra ID (data-plane operations are outside Bicep). The page polls
  `/health` and shows a cold-start message while the app scales from zero; it must not be
  served by the app itself, or nothing could be shown while the app sleeps.
- **Telemetry without the Azure SDK.** `dferrite.api.telemetry` posts `RequestData` items
  to the Application Insights ingestion endpoint (`/v2.1/track`) with the connection string,
  from a bounded in-memory queue (items are dropped rather than blocking requests). Items
  carry the route template, status, duration and predicted class only; the client IP tag
  is forced to `0.0.0.0`. The connection string is a Container Apps secret. Entra ID
  authentication for ingestion (local auth disabled) is a possible later hardening.
- **Ingress settings:** single active revision; liveness on the TCP port, readiness on
  `/health` (a replica without a verified model never receives traffic); HTTP scale rule at
  10 concurrent requests; 0.5 vCPU / 1 GiB; `ONNX_THREADS=1`.

## Amendment 2 (2026-12-24): the OIDC subject carries numeric ids

- **Subject.** The repository uses GitHub's immutable OIDC subjects
  (`use_immutable_subject: true` in `repos/{owner}/{repo}/actions/oidc/customization/sub`),
  so the `sub` claim is `repo:<owner>@<owner id>/<repo>@<repo id>:ref:refs/heads/main`,
  today `repo:TURRIvalentin@208203860/cnn-microestructura@1504444909:ref:refs/heads/main`.
  The first deploy run (2026-12-20) failed with `AADSTS700213` against a credential with the
  subject above; this replaces it.
- **Ids from the API, not hard-coded.** `bootstrap.sh` reads the owner and repository ids
  with `gh api`, checks them against the `sub_claim_prefix` GitHub reports, and updates an
  existing credential whose subject differs. A custom claim template (`use_default: false`)
  is refused instead of guessed.
- *Why:* ids do not change when the owner or the repository is renamed, so a renamed or
  re-created repository with the same name cannot inherit the trust; reading them from the
  API keeps the script correct if the repository is re-created (new id) or the setting
  changes. The cost is one more prerequisite: `gh`, signed in.

## Amendment 3 (2026-12-24): AcrPush as a fallback; role assignment names

- **`AcrPush` stays allowed but unassigned.** The workflow pushes the image with the
  deployment identity's `Contributor` role, which includes push and pull while the registry
  uses its default permissions mode ("RBAC Registry Permissions"). `AcrPush` remains in the
  condition of the RBAC Administrator role as the fallback: if pushing with `Contributor`
  stops working (for example the registry is switched to ABAC repository permissions), an
  `AcrPush` assignment on the registry for the deployment identity can be added in Bicep
  without touching the bootstrap. *Why not assign it now:* it would duplicate a permission
  `Contributor` already grants.
- **The app identity's role assignment names are seeded with the identity's resource id**
  (`guid(<scope id>, <identity resource id>, <role id>)`) instead of its principal id. The
  principal id only exists once the identity is created, so `what-if` reported those three
  assignments as "unsupported"; the resource id is known before deploying, so `what-if` can
  list them with their scopes. The assignments themselves (principal, role, scope) are
  unchanged.

## Amendment 4 (2026-12-24): trust bound to a GitHub environment once the repository is public

The repository becomes public, which changes two premises of the decision above: anyone can
read the workflows and their logs and propose pull requests, and environments with
**required reviewers** become available on the free plan (they were not for private
repositories, which is why the gate relied on `workflow_dispatch`, the owner check and the
typed SHA).

- **Environment `azure-deploy`.** The Deploy job runs in it. Its protection rules: the owner
  as required reviewer (`prevent_self_review` off, since the owner is the only reviewer and
  starts the runs) and a deployment branch policy that admits only `main`.
- **Federated credential bound to the environment**, `github-azure-deploy`, subject
  `repo:<owner>@<owner id>/<repo>@<repo id>:environment:azure-deploy` (immutable prefix read
  from the GitHub API by `bootstrap.sh`, amendment 2). The branch credential `github-main`
  is deleted once a run in the environment has signed in; `bootstrap.sh` no longer creates
  it and warns while it exists.
- **The existing gate stays**: `workflow_dispatch` only, `main` only, owner only, `what-if`
  by default, typed SHA for `deploy`. The environment adds a human approval of every run and
  makes it impossible for any other workflow or branch to obtain an Azure token, which
  answers the consequence above ("any workflow on `main` could request the token").
- **Order** (no window in which Deploy cannot sign in): create the environment, add the
  environment credential next to the branch one, merge this change, run a `what-if`, then
  delete the branch credential. The runbook is [docs/deploy/PUBLIC_REPO.md](../deploy/PUBLIC_REPO.md).
- **Also with the repository public:** a ruleset on `main` blocks force-push and deletion;
  secret scanning with push protection, Dependabot alerts and private vulnerability
  reporting are enabled; workflows from fork pull requests need approval; CI uses
  `pull_request` (not `pull_request_target`) with a read-only token and no secrets.
- *Why not environment secrets as well:* the client, tenant and subscription ids are
  identifiers, not credentials; moving them would not change who can obtain a token, which
  the federated credential and the environment already decide.
