# Deploying to Azure

How the owner brings the demo up on Azure and takes it down again. The design and its
reasons are in [ADR 0001](adr/0001-azure-deployment-architecture.md) (architecture) and
[ADR 0002](adr/0002-public-access-and-cost-ceiling.md) (limits, costs, alternatives).

> Nothing here runs automatically. Every Azure change is started by the owner: the scripts
> in `scripts/azure/` ask for confirmation, and the `Deploy` workflow only previews
> (`what-if`) unless it is explicitly told to deploy a given commit.

## What gets created

| resource group | contents | billed |
|---|---|---|
| `rg-dferrite-cicd` | deployment identity `id-dferrite-deploy` + GitHub OIDC federated credential | free |
| `rg-dferrite` | app identity, Container Registry Basic, storage (`models` container + demo static site), Key Vault, Log Analytics + Application Insights, action group, request alert, budget, Container Apps environment and app | see ADR 0002 |

## Prerequisites (owner's machine)

- Azure CLI: `winget install -e --id Microsoft.AzureCLI`, then `az login`.
- Git Bash (the scripts are bash), Python 3.11 (the repository's `.venv` is enough) and the
  exported model in `data/models/resnet18_logreg_v1/` (`python scripts/model_lock.py --check`
  must pass).
- Optionally the GitHub CLI (`gh`) to set secrets from the terminal.
- **Before the first deploy:** check the prices in the Azure pricing calculator, in
  particular the "Environment Management Hour" open item of ADR 0002.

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
   | `BUDGET_AMOUNT` | secret | monthly budget, entered by the owner |
   | `ALERT_EMAIL` | secret | e-mail for budget and request alerts, entered by the owner |

   The budget amount and the e-mail are never committed or printed by the workflow.

## Bringing the demo up

The `Deploy` workflow (Actions → Deploy → Run workflow) has three inputs: `action`
(`what-if` or `deploy`), `stage` (`infra` or `full`) and `confirm` (for `deploy`, the
7-character SHA of the commit shown in the run form). It only runs from `main` and only for
the repository owner.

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

- **Role assignment or "forbidden" errors right after the bootstrap or the infra stage:**
  Entra ID and RBAC changes can take a few minutes to apply; wait and rerun.
- **`/health` stays 503 after a deploy:** the model is missing or does not match the lock.
  Check the container logs in Log Analytics (`ContainerAppConsoleLogs_CL`) for
  `model not loaded`, then rerun `upload_model.sh`.
- **The revision does not start and mentions `api-keys`:** the Key Vault secret does not
  exist yet; run `set_api_key.sh`.
- **Static website errors when publishing the demo:** shared keys are disabled on the web
  storage account, so the workflow uses Entra ID (`--auth-mode login`); the deployment
  identity needs "Storage Blob Data Contributor" on it, which the Bicep assigns.
