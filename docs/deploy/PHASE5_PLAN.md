# Phase 5 plan — deployment to Azure

- **Approved:** 2026-12-20 (owner decisions recorded in [ADR 0001](../adr/0001-azure-deployment-architecture.md)
  and [ADR 0002](../adr/0002-public-access-and-cost-ceiling.md)).
- **Rule:** nothing is created, changed or deleted in Azure, and no bootstrap script is run,
  without the owner's explicit confirmation. The work stops before the first deploy to review
  the `what-if` output.

## Status (2026-12-20)

5.0–5.5 done (code, Bicep, demo page, scripts and workflow written and tested locally;
nothing created in Azure). Azure CLI installed; Bicep built and linted offline with no
warnings; scripts tested in Git Bash against a stand-in for `az`. Next: 5.6, by the owner,
following the checklist in [DEPLOY.md](../DEPLOY.md#phase-56-checklist-owner-in-order).
The App Service B1 alternative of ADR 0002 is not written until the owner has checked the
Container Apps environment meter in the pricing calculator.

## Stages

| stage | content | touches Azure? |
|---|---|---|
| 5.0 | This plan and ADRs 0001–0002 | no |
| 5.1 | API protection (API key, demo endpoint, per-IP/per-key rate limits, concurrency, timeouts, CORS, docs toggle); model loading from Blob into memory with SHA-256 verification against `deploy/model.lock.json`; hash-pinned lock (`pip-compile --generate-hashes`) and an image without a build backend; tests with fakes; local Docker check | no |
| 5.2 | Telemetry to Application Insights (opt-in by connection string; no bodies, no IPs, no query strings); Bicep modules in `infra/`; Bicep build and lint in CI (no Azure login) | no |
| 5.3 | Static demo page (`web/`): cold-start message while `/health` warms up, upload, result with probabilities, warnings and the low-confidence flag, attribution and privacy note; local test against the container | no |
| 5.4 | Owner-run scripts in `scripts/azure/` (bootstrap, API key, model upload with hash check, kill switch, teardown) and `docs/DEPLOY.md` | no (scripts only written) |
| 5.5 | `deploy.yml`: `workflow_dispatch`, `what-if` by default, `deploy` gated by owner, `main` and typed SHA; image to ACR tagged with the commit; post-deploy smoke test (`/health` SHA, 401 without key, 413, 429); rollback to the previous revision on failure | no (workflow only written) |
| 5.6 | Pre-deploy checks: Azure CLI installed; prices re-checked with the pricing calculator (including the "Environment Management Hour" open item); budget amount and alert e-mail supplied by the owner; **owner runs the bootstrap**; first `what-if` → **stop for review** | yes, by the owner |
| 5.7 | First deploy after the owner's OK; verification (SHA, limits through the real ingress, telemetry without personal data, budget and request alerts active); report | yes, after OK |

## Fixed values

Set in ADR 0002 before deployment; not tuned afterwards without a dated amendment:
- programmatic: 60 req/min per key, 10 MB;
- demo: 5 req/min and 50/day per IP, 60/min in total, concurrency 1, 5 MB;
- timeouts: body 15 s, prediction 10 s, queue 5 s;
- low-confidence threshold 0.6;
- replicas 0–2 of 0.5 vCPU / 1 GiB.

## Pending from the owner

- Monthly budget amount and alert e-mail: the owner stores them in GitHub, the amount as the
  repository variable `BUDGET_AMOUNT` and the e-mail as the secret `ALERT_EMAIL` (the amount
  was a secret until 2026-12-24, see ADR 0002 amendment 1); they are never committed or
  written in chat.
- Azure CLI installation on the owner's machine (`winget install -e --id Microsoft.AzureCLI`):
  done 2026-12-20 (2.94.1, Bicep CLI 0.50.24); `az login` is left to the owner.
