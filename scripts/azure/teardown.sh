#!/usr/bin/env bash
# Take the deployment down, run by the OWNER (destructive, asks to type the group name):
#   - deletes the application resource group rg-dferrite (app, environment, registry,
#     storage with the model copy and demo site, Key Vault, monitoring, alerts, budget);
#   - purges the soft-deleted Key Vault so a later deploy can reuse its name;
#   - with --all, also deletes rg-dferrite-cicd (deployment identity and its federated
#     credential); otherwise it is kept, so the next window needs only bootstrap + deploy.
# Nothing in rg-dferrite is needed to rebuild: images are rebuilt from git, the model is
# re-uploaded from data/models, and the API key is regenerated.
#
# Usage: bash scripts/azure/teardown.sh [--all]

# shellcheck source=common.sh
source "$(dirname "$0")/common.sh"
require_login

ALL=false
[ "${1:-}" = "--all" ] && ALL=true

az group show -n "$RG_APP" >/dev/null 2>&1 || die "resource group $RG_APP does not exist"
VAULT="$(deployment_output keyVaultName 2>/dev/null || true)"

printf '\nResources that will be DELETED in %s:\n' "$RG_APP"
az resource list -g "$RG_APP" --query "[].{name:name, type:type}" -o table
$ALL && printf '\nand resource group %s (deployment identity).\n' "$RG_CICD"

printf '\nType the resource group name (%s) to confirm: ' "$RG_APP"
read -r typed
[ "$typed" = "$RG_APP" ] || die "cancelled"

log "Deleting $RG_APP (this takes several minutes)"
az group delete -n "$RG_APP" --yes -o none

if [ -n "$VAULT" ]; then
  log "Purging soft-deleted Key Vault $VAULT"
  az keyvault purge -n "$VAULT" -l "$LOCATION" -o none || \
    printf 'warning: could not purge %s; it will be purged automatically after 7 days\n' "$VAULT"
fi

if $ALL && az group show -n "$RG_CICD" >/dev/null 2>&1; then
  log "Deleting $RG_CICD"
  az group delete -n "$RG_CICD" --yes -o none
fi

log "Done. Remaining resource groups tagged project=dferrite:"
az group list --tag project=dferrite --query "[].name" -o tsv
