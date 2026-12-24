# Making the repository public

Runbook for the owner. The pre-publication check below was run on 2026-12-24 at commit
`97aa30e` (plus the local commits that add this file). Changing the visibility and every Azure
command are done by the owner. Repository: `TURRIvalentin/cnn-microestructura`
(owner id 208203860, repository id 1504444909).

## Pre-publication check (2026-12-24)

| check | result |
|---|---|
| Secrets, whole history (gitleaks 8.30.1, `--log-opts=--all`, 85 commits) | **clean** after review: 3 findings, all public Azure built-in role ids (Key Vault Secrets User / Officer), recorded in `.gitleaksignore` and marked `gitleaks:allow` |
| Secrets, tracked files of the working tree (gitleaks `dir`) | clean |
| Azure and GitHub secret patterns (`AccountKey=`, SAS `sig=`, instrumentation keys, private keys, `client_secret`, `ghp_`, `github_pat_`), whole history | none |
| GUIDs in the whole history | only the 8 built-in role ids and 2 test placeholders; no subscription, tenant or identity id |
| Heavy or forbidden files, whole history | none: largest blob 403 KB (a screenshot), `.git` 5 MB; no data, weights, `mlruns/`, TIFF, SQLite, zip or `.env` ever committed |
| Personal data | all 85 commits authored and committed by `208203860+TURRIvalentin@users.noreply.github.com`; no personal e-mail or local user path in any file or commit message; other addresses are `@example.com` test data and the AI-attribution address the git hooks reject (in their tests) |
| Code | `ruff check`, `ruff format --check` and the full `pytest` suite (253 tests) pass; CI green at `97aa30e` (including the Pillow copyleft assert in the built image) |
| Notebooks | committed without outputs (`tests/test_notebooks.py`) |
| GitHub | one branch (`main`), no tags, releases, issues, pull requests, deploy keys, webhooks, environments, artifacts or Pages; single collaborator; Actions default token read-only and cannot approve pull requests; `pull_request` (not `pull_request_target`) in CI; `deploy.yml` only on `workflow_dispatch` by the owner |
| Visible once public | Actions run logs (22 runs). The 4 Deploy runs show resource names, the deployment identity's object id, the OIDC subject and the budget amount (no secret: secrets are masked); one shows the AADSTS700213 failure |

Rerun the secret scan: `gitleaks git . --log-opts="--all" --redact`.

## Order of the steps

Do them in this order; each needs the previous one. Commands assume Git Bash in the repository
root, `gh auth status` signed in as the owner, and (for Azure) `az login`.

### 0. Before changing the visibility: delete the old Deploy runs (optional, recommended)

Run logs become public the moment the repository does, so delete them **before** step 1 if you
do not want them visible. They contain no secrets (see above).

```bash
gh run list --workflow deploy.yml --limit 50 --json databaseId,createdAt,conclusion
for id in $(gh run list --workflow deploy.yml --limit 50 --json databaseId --jq '.[].databaseId'); do
  gh run delete "$id"
done
```

### 1. Change the visibility

Settings → General → Danger Zone → **Change repository visibility**
(<https://github.com/TURRIvalentin/cnn-microestructura/settings>), or:

```bash
gh repo edit TURRIvalentin/cnn-microestructura --visibility public --accept-visibility-change-consequences
```

### 2. Security settings (available once public)

```bash
R=repos/TURRIvalentin/cnn-microestructura
gh api -X PATCH "$R" --input - <<'EOF'
{"security_and_analysis": {"secret_scanning": {"status": "enabled"},
                           "secret_scanning_push_protection": {"status": "enabled"}}}
EOF
gh api -X PUT "$R/vulnerability-alerts"                 # Dependabot alerts
gh api -X PUT "$R/private-vulnerability-reporting"      # SECURITY.md points to it
gh api -X PUT "$R/actions/permissions/fork-pr-contributor-approval" -f approval_policy=all_external_contributors
gh api "$R" --jq .security_and_analysis                 # check
```

Settings page: <https://github.com/TURRIvalentin/cnn-microestructura/settings/security_analysis>.

### 3. Rule for `main`: block force-push and deletion only

```bash
gh api -X POST repos/TURRIvalentin/cnn-microestructura/rulesets --input - <<'EOF'
{
  "name": "main: no force-push, no deletion",
  "target": "branch",
  "enforcement": "active",
  "conditions": {"ref_name": {"include": ["refs/heads/main"], "exclude": []}},
  "rules": [{"type": "non_fast_forward"}, {"type": "deletion"}],
  "bypass_actors": []
}
EOF
gh api repos/TURRIvalentin/cnn-microestructura/rulesets --jq '.[] | {id, name, enforcement}'
```

Page: <https://github.com/TURRIvalentin/cnn-microestructura/settings/rules>.

### 4. Environment `azure-deploy` with you as required reviewer

Only jobs in this environment will get an Azure token (step 5), and each run waits for your
approval. Only `main` may deploy to it.

```bash
R=repos/TURRIvalentin/cnn-microestructura
gh api -X PUT "$R/environments/azure-deploy" --input - <<'EOF'
{"wait_timer": 0, "prevent_self_review": false,
 "reviewers": [{"type": "User", "id": 208203860}],
 "deployment_branch_policy": {"protected_branches": false, "custom_branch_policies": true}}
EOF
gh api -X POST "$R/environments/azure-deploy/deployment-branch-policies" -f name=main -f type=branch
gh api "$R/environments/azure-deploy" --jq '{name, protection_rules, deployment_branch_policy}'
```

`prevent_self_review` must stay false: you are the only reviewer and you start the runs.
Page: <https://github.com/TURRIvalentin/cnn-microestructura/settings/environments>.

### 5. Azure: add the environment credential (keep the branch one for now)

> **Already created on 2026-12-24, without the owner's authorization.** A stub test of the
> updated `bootstrap.sh` reached the real Azure CLI (a broken `PATH`) and ran the bootstrap
> against the subscription. Its only new resource is this credential, `github-azure-deploy`
> with the subject below; nothing was deleted. Check it with the `list` command below, and
> check that the identity was not replaced (its `principalId` must still be the value of the
> `AZURE_DEPLOY_PRINCIPAL_ID` variable):
>
> ```bash
> az identity show -g rg-dferrite-cicd -n id-dferrite-deploy --query "{clientId:clientId, principalId:principalId}" -o table
> az monitor activity-log list --offset 6h --query "[?contains(resourceId, 'dferrite')].{time:eventTimestamp, operation:operationName.localizedValue, status:status.value}" -o table
> ```
>
> Keep it (it is exactly this step) or delete it until step 4 is done:
> `az identity federated-credential delete -g rg-dferrite-cicd --identity-name id-dferrite-deploy -n github-azure-deploy --yes`.
> If deleted, create it again with the command below.

```bash
az identity federated-credential create -g rg-dferrite-cicd --identity-name id-dferrite-deploy \
  -n github-azure-deploy --issuer "https://token.actions.githubusercontent.com" \
  --subject "repo:TURRIvalentin@208203860/cnn-microestructura@1504444909:environment:azure-deploy" \
  --audiences "api://AzureADTokenExchange"
az identity federated-credential list -g rg-dferrite-cicd --identity-name id-dferrite-deploy \
  --query "[].{name:name, subject:subject}" -o table
```

The subject keeps the repository's immutable prefix (as `gh api
repos/TURRIvalentin/cnn-microestructura/actions/oidc/customization/sub` reports it) followed by
`:environment:azure-deploy`. After the branch `oidc-environment` is merged, `bootstrap.sh`
creates the same credential by itself.

### 6. Push the OIDC amendment (ask Claude, after steps 4 and 5)

The local branch `oidc-environment` puts the Deploy job in the `azure-deploy` environment and
adds ADR 0001 amendment 4. It must reach `main` only after steps 4 and 5, or the next Deploy run
cannot sign in to Azure.

### 7. Final what-if

```bash
gh workflow run deploy.yml -f action=what-if -f stage=infra
gh run list --workflow deploy.yml --limit 1     # open the run and approve it:
# https://github.com/TURRIvalentin/cnn-microestructura/actions → the run → "Review deployments" → azure-deploy → Approve
```

Check in the log: `subject claim - repo:TURRIvalentin@208203860/cnn-microestructura@1504444909:environment:azure-deploy`,
`properties.amount: <your budget>`, `Resource changes: 15 to create.` If the sign-in fails with
AADSTS700213, the log prints the subject GitHub actually sent: create the credential of step 5
with that value.

### 8. Azure: remove the branch credential

Only after step 7 succeeded (it proves the environment credential works):

```bash
az identity federated-credential delete -g rg-dferrite-cicd --identity-name id-dferrite-deploy \
  -n github-main --yes
az identity federated-credential list -g rg-dferrite-cicd --identity-name id-dferrite-deploy \
  --query "[].{name:name, subject:subject}" -o table      # only github-azure-deploy remains
```

From then on, a workflow on `main` that is not in the `azure-deploy` environment, or a run you
do not approve, cannot get an Azure token.
