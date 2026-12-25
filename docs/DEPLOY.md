# Deploying to Azure

How the owner brings the demo up on Azure and takes it down again. The design and its
reasons are in [ADR 0001](adr/0001-azure-deployment-architecture.md) (architecture) and
[ADR 0002](adr/0002-public-access-and-cost-ceiling.md) (limits, costs, alternatives).

> Nothing here runs automatically. Every Azure change is started by the owner: the scripts
> in `scripts/azure/` ask for confirmation, and the `Deploy` workflow only previews
> (`what-if`) unless it is explicitly told to deploy a given commit. The scripts read the
> answer from the terminal (`/dev/tty`), never from stdin: run them yourself in an
> interactive terminal; `yes | bash scripts/azure/...` or a run without a terminal stops
> before changing anything. For that reason the owner always runs them, never Claude Code
> (or another agent or CI job): it has no terminal to answer on, and it does not run Azure
> commands without the owner's confirmation (ADR 0001).

## What gets created

| resource group | contents | billed |
|---|---|---|
| `rg-dferrite-cicd` | deployment identity `id-dferrite-deploy` + GitHub OIDC federated credential `github-azure-deploy` (subject `repo:<owner>@<owner id>/<repo>@<repo id>:environment:azure-deploy`, read from the GitHub API) | free |
| `rg-dferrite` | app identity, Container Registry Basic, storage (`models` container + demo static site), Key Vault, Log Analytics + Application Insights, action group, request alert, budget, Container Apps environment and app | see ADR 0002 |

## Prerequisites (owner's machine)

- Azure CLI: `winget install -e --id Microsoft.AzureCLI`, then `az login`.
- **A bash shell: Git Bash (comes with Git for Windows) or WSL.** The scripts are bash and do
  not run in PowerShell or `cmd`. Only `bootstrap.sh` has run against Azure, in Git Bash on
  Windows: the checklist run (step 4) created the two resource groups, the deployment
  identity, its role assignments and the branch credential `github-main` (deleted on
  2026-12-24); on 2026-12-24 a stub test reached the real `az` by mistake and ran it again,
  which added `github-azure-deploy` ([PUBLIC_REPO.md](deploy/PUBLIC_REPO.md) step 5). The
  other scripts were tested only against a stand-in for `az`. Git Bash rewrites arguments
  that look like POSIX paths, so `common.sh` exempts Azure resource ids (`/subscriptions/...`)
  from that rewriting. In WSL,
  install the Azure CLI inside WSL rather than calling the Windows one. The scripts can be
  called from any directory: they switch to the repository root.
- Python 3.11 with the project's virtual environment **active** (`source .venv/Scripts/activate`
  in Git Bash) for `upload_model.sh`, which runs `scripts/model_lock.py`; and the exported
  model in `data/models/resnet18_logreg_v1/` (`python scripts/model_lock.py --check` must pass).
- **The GitHub CLI (`gh`), signed in (`gh auth login`).** The bootstrap reads the subject
  GitHub puts in this repository's OIDC tokens from the GitHub API: the repository uses
  immutable subjects, which carry the numeric ids of the owner and the repository
  (`repo:TURRIvalentin@208203860/cnn-microestructura@1504444909:environment:azure-deploy`),
  and those ids are taken from `gh api` rather than written in the script. `gh` also sets the
  secrets from the terminal.
- **The GitHub environment `azure-deploy`**, with the owner as required reviewer and only
  `main` allowed (created once, [PUBLIC_REPO.md](deploy/PUBLIC_REPO.md) step 4). Every Deploy
  run waits for the owner's approval: open the run and choose **Review deployments →
  azure-deploy → Approve**. Azure trusts only tokens issued to jobs in that environment.
- **Before the first deploy:** check the prices in the Azure pricing calculator, in
  particular the "Environment Management Hour" open item of ADR 0002.
- Optional, offline: `az bicep build --file infra/main.bicep` and
  `az bicep lint --file infra/main.bicep` compile and lint the templates without signing in
  (CI runs the same checks).

## Phase 5.6 checklist (owner, in order)

Each step needs the previous one. Nothing here is billed: billing starts in the deploy
session below.

1. [ ] **Install the Azure CLI** (`winget install -e --id Microsoft.AzureCLI`) and open a new
   Git Bash window so `az` is on the `PATH`; `az version` shows it.
2. [ ] **Sign in:** `az login`, then `az account show` and check that the subscription is
   the one to bill. With several subscriptions: `az account set --subscription <name or id>`.
3. [ ] **Check costs in the [pricing calculator](https://azure.microsoft.com/pricing/calculator/)**
   for East US 2: Container Apps (Consumption, 0.5 vCPU / 1 GiB, 0–2 replicas, the expected
   active seconds and requests), Container Registry Basic, Storage (a few hundred MB),
   Log Analytics (under the 5 GB free tier), Key Vault (operations only). **Check whether an
   "Environment Management Hour" charge appears for a Consumption-only environment** (ADR 0002,
   open item): if it does, stop here and decide on the alternatives in ADR 0002 before going on.
4. [ ] **Bootstrap:** `bash scripts/azure/bootstrap.sh`; read the summary it shows (it
   includes the federated credential subject and whether it will be added, updated or kept),
   type `yes`. Copy the four values it prints (they are identifiers, not passwords).
5. [ ] **GitHub secrets and variable:** set `AZURE_CLIENT_ID`, `AZURE_TENANT_ID`,
   `AZURE_SUBSCRIPTION_ID` (secrets) and `AZURE_DEPLOY_PRINCIPAL_ID` (variable) from step 4,
   plus `BUDGET_AMOUNT` (variable) and `ALERT_EMAIL` (secret), entered by you. See the table
   below.
6. [ ] **What-if:** Actions → Deploy → Run workflow with `action=what-if`, `stage=infra`
   (`confirm` empty). Read the run summary: it lists the resources it would create.
   **Stop and review it before any deploy.** Expected for `stage=infra`: **15 to create**,
   nothing unsupported: app identity, registry, two storage accounts with the blob service
   and the `models` container, Key Vault, Log Analytics, Application Insights, action group,
   budget, and four role assignments:

   | principal | role | scope |
   |---|---|---|
   | app identity (`principalId` shown as a `reference(...)`) | AcrPull | the registry |
   | app identity | Storage Blob Data Reader | the `models` container only |
   | app identity | Key Vault Secrets User | the vault |
   | deployment identity | Storage Blob Data Contributor | the web storage account only |

   Check the budget amount (`properties.amount`) and the daily cap of Log Analytics
   (`dailyQuotaGb: 0.15`); the alert e-mail appears as `[parameters('alertEmail')]`.
7. [ ] **Stop here until publication day.** Nothing is deployed ahead of time: the whole
   deployment runs in one session just before the project is published (next section),
   so nothing bills while there is nobody to see the demo.

## Deploy session (publication day)

One sitting of about an hour and a half, in Git Bash at the repository root, right before
the post goes out (the repository is already public). Steps 1–6 of the checklist must be
done; the infra what-if was last reviewed on 2026-12-24 (run 51654935484, commit `5c00174`,
the first run in the `azure-deploy` environment). Each step needs
the previous one; if a step fails, stop and see "If something fails" below.

**Before (no cost):**

1. `git switch main && git pull --ff-only && git status` — clean, and `HEAD` is what will be
   deployed. CI is green for it: `gh run list --workflow CI --limit 1`.
2. If more than a week has passed since the last price check, repeat checklist step 3
   (pricing calculator, "Environment Management Hour").
   **Accepted advisories:** read the `--ignore-vuln` entries in `.github/workflows/ci.yml`
   (today GHSA-rr9w-vmjp-9cg9, Pillow `ImageMath`, review by 2027-01-07). If a fixed release
   exists, update `requirements/api.lock.txt`, drop the entry and let CI pass before
   deploying: the image ships what that lock pins.
3. `az login`, `az account show` (the subscription to bill), `gh auth status`.
4. `source .venv/Scripts/activate && python scripts/model_lock.py --check`.
5. `bash scripts/azure/bootstrap.sh` — idempotent; expect "keep federated credential
   github-azure-deploy (subject already correct)" and no warning about `github-main`. Type
   `yes`.

**Infrastructure (billing starts at step 7):**

6. `gh workflow run deploy.yml -f action=what-if -f stage=infra`, then, after a few seconds
   (so the new run is listed), approve it (**Review deployments → azure-deploy → Approve** on
   the run page; every Deploy run below needs this) and
   `gh run watch "$(gh run list --workflow deploy.yml --limit 1 --json databaseId --jq '.[0].databaseId')"`.
   Read the summary against checklist step 6 (15 to create, the four role assignments, the
   budget amount).
7. `SHA="$(git rev-parse HEAD | cut -c1-7)"` and
   `gh workflow run deploy.yml -f action=deploy -f stage=infra -f confirm="$SHA"`; watch it as
   above. **Write down the time (UTC): T0, registry billing starts.**
8. Check the mailbox of `ALERT_EMAIL` for the Azure Monitor message saying it was added to
   action group `ag-dferrite` (proves alerts can reach you).
9. `bash scripts/azure/set_api_key.sh` — store the printed key in a password manager.
10. `bash scripts/azure/upload_model.sh` — uploads and verifies the bundle.

**App and demo:**

11. `gh workflow run deploy.yml -f action=what-if -f stage=full`; watch. Expect, in addition to
    the infra resources (unchanged or noise only): environment `cae-dferrite`, app
    `ca-dferrite-api` (image tag = the full commit SHA, 0.5 vCPU / 1 GiB, 0–2 replicas) and
    alert `alert-dferrite-requests`.
12. `gh workflow run deploy.yml -f action=deploy -f stage=full -f confirm="$SHA"`; watch. The
    smoke test must pass; the job summary prints the API and demo URLs. **Write down the
    time (UTC): T1, the Container Apps environment exists.**
13. By hand: open the demo URL, wait out the cold-start message, classify one real micrograph;
    `curl -s https://<fqdn>/health`; one programmatic call:
    `curl -s -X POST "https://<fqdn>/predict" -H "X-API-Key: <key>" -H "Content-Type: image/png" --data-binary @<micrograph>.png`.
14. Compare the deployed page with the README screenshots (`docs/figures/demo/`, taken
    locally with `scripts/demo_capture/capture.sh`). Retake them only if the page changed.
15. Commit the README with the demo URL and push (a push does not redeploy).
16. Publish: run the pre-publication check of Phase 6 and post. The repository is already
    public ([PUBLIC_REPO.md](deploy/PUBLIC_REPO.md), done on 2026-12-24).

**If something fails:** stage `full` rolls the app back by itself when there is a previous
image (there is none on the first deploy). To stop requests at once, run `kill_switch.sh`;
to stop all billing, run `teardown.sh`. Fix, push, and resume from the failed step.

### First-day billing check (Environment Management Hour)

ADR 0002 leaves one cost question open: whether the meter "Environment Management Hour"
(≈ USD 0.10/h, ≈ 2.40/day, ≈ 73/month) bills a Consumption-only Container Apps environment.
The calculator check reduces the risk; the bill is the proof. Cost data arrives 8–24 h late
(sometimes more), so:

1. **At T1 + 24 h and again at T1 + 48 h**: Azure portal → Cost Management → Cost analysis →
   scope: resource group `rg-dferrite` → view "Daily costs", **group by Meter**, from the T0
   date.
2. **Expected:** Container Registry "Basic Registry Unit" ≈ 0.17/day; storage and Key Vault
   cents; Container Apps vCPU, memory and requests at 0 (free grant).
3. **Red flag:** any "Environment Management Hour" line, or any Container Apps cost that
   accrues every hour while the app sits at 0 replicas.
4. **If the red flag appears**, decide the same day, with these numbers (ADR 0002,
   "Alternatives"): keep it for the promotion window knowingly (≈ 2.40/day, ≈ 34 for two
   weeks), or run `teardown.sh` and plan the switch to App Service B1. Waiting the 48 h for
   the data costs at most ≈ USD 5 of that meter.
5. Either way, the budget only e-mails (with the same delay): act on what the cost analysis
   shows, not on the absence of budget e-mails.

## What each script creates and deletes

| script | creates or changes | deletes | billed |
|---|---|---|---|
| `bootstrap.sh` | registers 8 resource providers on the subscription; resource group `rg-dferrite-cicd` with identity `id-dferrite-deploy` and its federated credential `github-azure-deploy` (GitHub environment `azure-deploy`, subject built from the ids `gh api` returns; a leftover `github-main` is reported with its delete command, never deleted); empty resource group `rg-dferrite`; on `rg-dferrite` only, Contributor and a conditional RBAC Administrator role for that identity. Idempotent: what exists is left as is, except a federated credential whose subject differs, which is updated | nothing | free |
| `set_api_key.sh` | a new version of secret `api-keys` in the Key Vault (with `--rotate`, the new key plus the previous first key); if missing, the role Key Vault Secrets Officer for you on that vault | nothing (older secret versions stay in the vault's history until teardown) | Key Vault operations, cents |
| `upload_model.sh` | blobs `models/<version>/model.onnx`, `head.npz`, `model.json` (overwritten if present); if missing, the role Storage Blob Data Contributor for you on the models account | nothing | ≈ 46 MB of storage |
| `kill_switch.sh` | disables the public ingress of `ca-dferrite-api` | nothing | stops request charges; the rest keeps billing |
| `teardown.sh` | purges the soft-deleted Key Vault so its name can be reused | resource group `rg-dferrite` and everything in it: app, environment, registry and images, storage (model copy, demo site), Key Vault, monitoring, alerts, budget, and the role assignments inside it | stops all billing |
| `teardown.sh --all` | as above | also `rg-dferrite-cicd` (deployment identity and federated credential) | — |

No script unregisters resource providers (free) or changes GitHub. After `teardown.sh --all`
the next bootstrap creates a new identity, so update the three `AZURE_*` secrets and the
variable again. Every script that changes something shows what it will do and waits for
`yes` (`teardown.sh`: the resource group name).

## One-time setup

1. **Bootstrap** (creates only free resources: two resource groups, an identity, role
   assignments):

   ```bash
   bash scripts/azure/bootstrap.sh
   ```

2. **GitHub secrets and variables** (Settings → Secrets and variables → Actions), using the
   values the bootstrap prints:

   | name | kind | value |
   |---|---|---|
   | `AZURE_CLIENT_ID` | secret | deployment identity client id |
   | `AZURE_TENANT_ID` | secret | tenant id |
   | `AZURE_SUBSCRIPTION_ID` | secret | subscription id |
   | `AZURE_DEPLOY_PRINCIPAL_ID` | variable | deployment identity object id |
   | `BUDGET_AMOUNT` | **variable** | monthly budget (whole number, billing currency), entered by the owner |
   | `ALERT_EMAIL` | secret | e-mail for budget and request alerts, entered by the owner |

   Neither is committed. The e-mail is a secret and never printed. The budget amount is a
   variable, not a secret: it is not sensitive, and GitHub masks every occurrence of a
   secret's value in the logs, so a short number like a budget hid the amount in the what-if
   and also masked unrelated numbers that contain it (a repository id, the 0.15 GB cap).
   The amount is visible in the logs of the Deploy runs, which become public if the
   repository does.

## Bringing the demo up

The `Deploy` workflow (Actions → Deploy → Run workflow) has three inputs: `action`
(`what-if` or `deploy`), `stage` (`infra` or `full`) and `confirm` (for `deploy`, the
7-character SHA of the commit shown in the run form). It only runs from `main`, only for
the repository owner, and only after the owner approves it in the `azure-deploy` environment.

1. **Infrastructure:** run `what-if` with `stage=infra` and read the summary. If it is as
   expected, run `deploy` with `stage=infra` and `confirm=<short sha>`.
2. **API key:** `bash scripts/azure/set_api_key.sh` stores a new key in Key Vault and prints
   it once (keep it in a password manager; it is only for programmatic use of `/predict`).
3. **Model:** `bash scripts/azure/upload_model.sh` checks the bundle against
   `deploy/model.lock.json`, uploads it to the private `models` container and verifies it.
4. **App and demo:** run `what-if` with `stage=full`, review, then `deploy` with
   `stage=full` and `confirm=<short sha>`. The workflow builds and pushes the image (tagged
   with the commit), deploys the container app, publishes the demo page with the API URL and
   a strict Content-Security-Policy, and runs a smoke test:
   - `/health` answers and reports the `onnx_sha256` of `deploy/model.lock.json`;
   - `/predict` without a key answers 401, `/docs` 404;
   - CORS preflight allowed for the demo origin and refused for another origin;
   - one real demo prediction (synthetic image) answers 200, a 6 MB body 413, and the
     per-IP limit answers 429 through the real ingress.

   If any check fails and a previous image exists, the app is rolled back to it.

The job summary lists the API URL and the demo URL.

## Updates

- New code: merge to `main`, then `what-if` and `deploy` with `stage=full`.
- New model: export it, run `python scripts/model_lock.py`, commit the lock, run
  `upload_model.sh`, then deploy `stage=full` (the app refuses a model that does not match
  the committed lock).
- Key rotation: `bash scripts/azure/set_api_key.sh --rotate` keeps the previous key as the
  second key; redeploy `stage=full` to apply it at once (otherwise within about 30 minutes);
  run it again later without `--rotate` to drop the old key.

## Pausing and taking it down

| need | action | what keeps billing |
|---|---|---|
| stop traffic now (flood, incident) | `bash scripts/azure/kill_switch.sh` | registry (≈ USD 0.17/day), storage, logs |
| resume after the kill switch | `Deploy` with `stage=full` | — |
| end of a promotion window | `bash scripts/azure/teardown.sh` | nothing in `rg-dferrite` |
| remove everything | `bash scripts/azure/teardown.sh --all` | nothing |

The intended mode is temporary deployments: bring the demo up for a promotion window and
tear it down afterwards (ADR 0002, "Temporary deployment strategy"). The next window needs
the bootstrap (idempotent), the infra deploy, the API key, the model upload and the full
deploy.

**The budget only sends e-mails; it never stops spending.** Cost data can lag by a day or
more, so act on the request alert and use the kill switch or teardown when needed.

## Demo page locally

```bash
docker run --rm -p 127.0.0.1:8088:8000 --read-only --tmpfs /tmp \
  -e API_KEYS="$(python -c 'import secrets; print(secrets.token_urlsafe(32))')" \
  -e DEMO_ENABLED=true -e CORS_ORIGINS=http://localhost:8092 \
  -v "$PWD/data/models/resnet18_logreg_v1:/models/resnet18_logreg_v1:ro" dferrite-api
python -m http.server 8092 --bind 127.0.0.1 --directory web
```

Open `http://localhost:8092/`. `web/config.js` points to `http://localhost:8088`; the
workflow replaces it with the deployed API URL.

## Troubleshooting

- **`azure/login` fails with `AADSTS700213: No matching federated identity record found`:**
  the federated credential's subject differs from the token's (the log prints the token's
  `subject claim`). Rerun `bash scripts/azure/bootstrap.sh`: it reads the current subject
  from the GitHub API and updates the credential. Changing the repository's OIDC subject
  settings, renaming or transferring it changes the subject too.
- **Role assignment or "forbidden" errors right after the bootstrap or the infra stage:**
  Entra ID and RBAC changes can take a few minutes to apply; wait and rerun.
- **`/health` stays 503 after a deploy:** the model is missing or does not match the lock.
  Check the container logs in Log Analytics (`ContainerAppConsoleLogs_CL`) for
  `model not loaded`, then rerun `upload_model.sh`.
- **The revision does not start and mentions `api-keys`:** the Key Vault secret does not
  exist yet; run `set_api_key.sh`.
- **`docker push` is denied in "Build and push the image" (stage `full`):** the deployment
  identity pushes with its Contributor role, which can push while the registry uses its
  default permissions mode ("RBAC Registry Permissions"). If that changes (for example the
  registry is switched to ABAC repository permissions), add an `AcrPush` assignment for
  `deployPrincipalId` on the registry in `infra/modules/registry.bicep`. The bootstrap's
  condition already allows the deployment identity to assign `AcrPush`, so no bootstrap
  change is needed (ADR 0001, amendment 3).
- **Static website errors when publishing the demo:** shared keys are disabled on the web
  storage account, so the workflow uses Entra ID (`--auth-mode login`); the deployment
  identity needs "Storage Blob Data Contributor" on it, which the Bicep assigns.
