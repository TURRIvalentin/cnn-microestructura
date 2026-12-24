#!/usr/bin/env bash
# One-time (and idempotent) bootstrap, run by the OWNER with their own 'az login':
#   1. registers the resource providers the deployment uses;
#   2. creates rg-dferrite-cicd with the deployment identity and its GitHub OIDC federated
#      credential for the GitHub environment azure-deploy (ADR 0001, amendment 4); the
#      subject is read from the GitHub API (see github_subject_prefix), e.g.
#      repo:<owner>@<owner id>/<repo>@<repo id>:environment:azure-deploy, and an existing
#      credential with a different subject is updated. A leftover branch credential
#      (github-main) is reported, not deleted;
#   3. creates rg-dferrite and grants the deployment identity, on that group only:
#      Contributor, and Role Based Access Control Administrator restricted by a condition to
#      AcrPull, AcrPush, Storage Blob Data Reader/Contributor and Key Vault Secrets User;
#   4. prints the values to store in GitHub (secrets AZURE_CLIENT_ID, AZURE_TENANT_ID,
#      AZURE_SUBSCRIPTION_ID; variable AZURE_DEPLOY_PRINCIPAL_ID).
# It creates no billable resources (identities and resource groups are free).
#
# Usage: bash scripts/azure/bootstrap.sh   (needs 'az login' and 'gh auth login')

# shellcheck source=common.sh
source "$(dirname "$0")/common.sh"
require_login
require_tools gh

# Prefix of the 'sub' claim GitHub puts in this repository's OIDC tokens. With immutable
# subjects (the setting this repository has) it carries the numeric ids of the owner and the
# repository: repo:<owner>@<owner id>/<repo>@<repo id>. The ids are read from the GitHub API,
# never hard-coded, and checked against the prefix GitHub reports, if it reports one.
# Custom claim templates (use_default=false) change the whole format and are not supported.
github_subject_prefix() {
  local settings use_default immutable reported built
  settings="$(gh api "repos/$REPO/actions/oidc/customization/sub" \
    --jq '[.use_default, (.use_immutable_subject // false), (.sub_claim_prefix // "")] | @tsv')" \
    || die "could not read the OIDC subject settings of $REPO (run 'gh auth login')"
  IFS=$'\t' read -r use_default immutable reported <<<"$settings"
  [ "$use_default" = "true" ] \
    || die "$REPO uses a custom OIDC subject template; the bootstrap only supports the default one"
  if [ "$immutable" = "true" ]; then
    built="$(gh api "repos/$REPO" --jq '"repo:\(.owner.login)@\(.owner.id)/\(.name)@\(.id)"')" \
      || die "could not read the ids of $REPO from the GitHub API"
  else
    built="repo:$(gh api "repos/$REPO" --jq .full_name)" \
      || die "could not read $REPO from the GitHub API"
  fi
  if [ -n "$reported" ] && [ "$reported" != "$built" ]; then
    die "GitHub reports subject prefix '$reported' but the ids give '$built'"
  fi
  printf '%s\n' "$built"
}

# Only jobs in the GitHub environment (required reviewer, branch main only) get a token.
CREDENTIAL="github-${DEPLOY_ENVIRONMENT}"
SUBJECT="$(github_subject_prefix):environment:${DEPLOY_ENVIRONMENT}"
CURRENT_SUBJECT="$(az identity federated-credential show -g "$RG_CICD" \
  --identity-name "$DEPLOY_IDENTITY" -n "$CREDENTIAL" --query subject -o tsv 2>/dev/null || true)"
if [ -z "$CURRENT_SUBJECT" ]; then
  CREDENTIAL_ACTION="add federated credential $CREDENTIAL"
elif [ "$CURRENT_SUBJECT" != "$SUBJECT" ]; then
  CREDENTIAL_ACTION="UPDATE federated credential $CREDENTIAL (current subject: $CURRENT_SUBJECT)"
else
  CREDENTIAL_ACTION="keep federated credential $CREDENTIAL (subject already correct)"
fi
LEGACY_SUBJECT="$(az identity federated-credential show -g "$RG_CICD" \
  --identity-name "$DEPLOY_IDENTITY" -n github-main --query subject -o tsv 2>/dev/null || true)"

PROVIDERS=(Microsoft.App Microsoft.ContainerRegistry Microsoft.KeyVault Microsoft.Storage
  Microsoft.OperationalInsights Microsoft.Insights Microsoft.ManagedIdentity Microsoft.Consumption)

confirm "This will, in subscription $SUBSCRIPTION_ID:
  - register providers: ${PROVIDERS[*]}
  - create resource group $RG_CICD ($LOCATION) with identity $DEPLOY_IDENTITY
  - $CREDENTIAL_ACTION
    subject: $SUBJECT
  - create resource group $RG_APP ($LOCATION)
  - grant $DEPLOY_IDENTITY Contributor and conditional RBAC Administrator on $RG_APP only"

log "Registering resource providers"
for provider in "${PROVIDERS[@]}"; do
  az provider register --namespace "$provider" -o none
done

log "Resource groups"
az group create -n "$RG_CICD" -l "$LOCATION" --tags project=dferrite purpose=cicd -o none
az group create -n "$RG_APP" -l "$LOCATION" --tags project=dferrite -o none

log "Deployment identity"
az identity create -g "$RG_CICD" -n "$DEPLOY_IDENTITY" -l "$LOCATION" -o none
CLIENT_ID="$(az identity show -g "$RG_CICD" -n "$DEPLOY_IDENTITY" --query clientId -o tsv)"
PRINCIPAL_ID="$(az identity show -g "$RG_CICD" -n "$DEPLOY_IDENTITY" --query principalId -o tsv)"

log "Federated credential (GitHub OIDC): $SUBJECT"
if [ -z "$CURRENT_SUBJECT" ]; then
  az identity federated-credential create -g "$RG_CICD" --identity-name "$DEPLOY_IDENTITY" \
    -n "$CREDENTIAL" --issuer "https://token.actions.githubusercontent.com" \
    --subject "$SUBJECT" --audiences "api://AzureADTokenExchange" -o none
elif [ "$CURRENT_SUBJECT" != "$SUBJECT" ]; then
  az identity federated-credential update -g "$RG_CICD" --identity-name "$DEPLOY_IDENTITY" \
    -n "$CREDENTIAL" --issuer "https://token.actions.githubusercontent.com" \
    --subject "$SUBJECT" --audiences "api://AzureADTokenExchange" -o none
fi
if [ -n "$LEGACY_SUBJECT" ]; then
  printf '\nwarning: the branch credential github-main (%s) still exists. Once a Deploy run in\n' \
    "$LEGACY_SUBJECT"
  printf 'environment %s has signed in, delete it (docs/deploy/PUBLIC_REPO.md, step 8):\n' \
    "$DEPLOY_ENVIRONMENT"
  printf '  az identity federated-credential delete -g %s --identity-name %s -n github-main --yes\n' \
    "$RG_CICD" "$DEPLOY_IDENTITY"
fi

log "Role assignments on $RG_APP"
SCOPE="$(az group show -n "$RG_APP" --query id -o tsv)"
# New identities can take a few seconds to appear in Entra ID.
for attempt in 1 2 3 4 5 6; do
  if assign_role "$PRINCIPAL_ID" ServicePrincipal "$ROLE_CONTRIBUTOR" "$SCOPE" 2>/dev/null; then
    break
  fi
  [ "$attempt" = 6 ] && die "could not assign Contributor (identity not visible yet?)"
  sleep 10
done

# AcrPush is allowed but not assigned: the workflow pushes with Contributor, which can push
# in the registry's default permissions mode. It stays as the fallback if that ever stops
# working (ADR 0001, amendment 3).
ALLOWED="$ROLE_ACR_PULL, $ROLE_ACR_PUSH, $ROLE_BLOB_READER, $ROLE_BLOB_CONTRIBUTOR, $ROLE_KV_SECRETS_USER"
CONDITION="((!(ActionMatches{'Microsoft.Authorization/roleAssignments/write'})) OR (@Request[Microsoft.Authorization/roleAssignments:RoleDefinitionId] ForAnyOfAnyValues:GuidEquals {$ALLOWED})) AND ((!(ActionMatches{'Microsoft.Authorization/roleAssignments/delete'})) OR (@Resource[Microsoft.Authorization/roleAssignments:RoleDefinitionId] ForAnyOfAnyValues:GuidEquals {$ALLOWED}))"
EXISTING="$(az role assignment list --assignee "$PRINCIPAL_ID" --role "$ROLE_RBAC_ADMIN" \
  --scope "$SCOPE" --query "length(@)" -o tsv)"
if [ "$EXISTING" = "0" ]; then
  az role assignment create --assignee-object-id "$PRINCIPAL_ID" \
    --assignee-principal-type ServicePrincipal --role "$ROLE_RBAC_ADMIN" --scope "$SCOPE" \
    --condition "$CONDITION" --condition-version "2.0" \
    --description "dferrite deploy: may only assign the roles listed in ADR 0001" -o none
fi

log "Done. Store these in GitHub (Settings > Secrets and variables > Actions):"
cat <<EOF

  secret   AZURE_CLIENT_ID          = $CLIENT_ID
  secret   AZURE_TENANT_ID          = $TENANT_ID
  secret   AZURE_SUBSCRIPTION_ID    = $SUBSCRIPTION_ID
  variable AZURE_DEPLOY_PRINCIPAL_ID = $PRINCIPAL_ID

  federated credential subject       = $SUBJECT

  and, entered by you (never committed): variable BUDGET_AMOUNT (whole number) and
  secret ALERT_EMAIL.

With the GitHub CLI, for example:
  gh secret set AZURE_CLIENT_ID --body "$CLIENT_ID"
  gh variable set AZURE_DEPLOY_PRINCIPAL_ID --body "$PRINCIPAL_ID"
  gh variable set BUDGET_AMOUNT --body "<monthly amount>"
  gh secret set ALERT_EMAIL        (prompts for the value, so it stays out of the shell history)

Next: run the 'Deploy' workflow with action=what-if, stage=infra (docs/DEPLOY.md).
EOF
