#!/usr/bin/env bash
# One-time (and idempotent) bootstrap, run by the OWNER with their own 'az login':
#   1. registers the resource providers the deployment uses;
#   2. creates rg-dferrite-cicd with the deployment identity and its GitHub OIDC federated
#      credential (subject: repo:<owner>/<repo>:ref:refs/heads/main);
#   3. creates rg-dferrite and grants the deployment identity, on that group only:
#      Contributor, and Role Based Access Control Administrator restricted by a condition to
#      AcrPull, AcrPush, Storage Blob Data Reader/Contributor and Key Vault Secrets User;
#   4. prints the values to store in GitHub (secrets AZURE_CLIENT_ID, AZURE_TENANT_ID,
#      AZURE_SUBSCRIPTION_ID; variable AZURE_DEPLOY_PRINCIPAL_ID).
# It creates no billable resources (identities and resource groups are free).
#
# Usage: bash scripts/azure/bootstrap.sh

# shellcheck source=common.sh
source "$(dirname "$0")/common.sh"
require_login

PROVIDERS=(Microsoft.App Microsoft.ContainerRegistry Microsoft.KeyVault Microsoft.Storage
  Microsoft.OperationalInsights Microsoft.Insights Microsoft.ManagedIdentity Microsoft.Consumption)

confirm "This will, in subscription $SUBSCRIPTION_ID:
  - register providers: ${PROVIDERS[*]}
  - create resource group $RG_CICD ($LOCATION) with identity $DEPLOY_IDENTITY
  - add a federated credential for GitHub repo $REPO, branch $BRANCH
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

log "Federated credential (GitHub OIDC, branch $BRANCH)"
SUBJECT="repo:${REPO}:ref:refs/heads/${BRANCH}"
if ! az identity federated-credential show -g "$RG_CICD" --identity-name "$DEPLOY_IDENTITY" \
    -n github-main >/dev/null 2>&1; then
  az identity federated-credential create -g "$RG_CICD" --identity-name "$DEPLOY_IDENTITY" \
    -n github-main --issuer "https://token.actions.githubusercontent.com" \
    --subject "$SUBJECT" --audiences "api://AzureADTokenExchange" -o none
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

  and, entered by you (never committed): secrets BUDGET_AMOUNT and ALERT_EMAIL.

With the GitHub CLI, for example:
  gh secret set AZURE_CLIENT_ID --body "$CLIENT_ID"
  gh variable set AZURE_DEPLOY_PRINCIPAL_ID --body "$PRINCIPAL_ID"

Next: run the 'Deploy' workflow with action=what-if, stage=infra (docs/DEPLOY.md).
EOF
