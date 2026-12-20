#!/usr/bin/env bash
# Create or rotate the API key list in Key Vault (secret "api-keys"), run by the OWNER.
#   set_api_key.sh            new single key (replaces any existing keys)
#   set_api_key.sh --rotate   new key first, previous first key kept as second (rotation)
# The new key is printed once: store it in a password manager. It is never written to disk.
# Grants the signed-in user "Key Vault Secrets Officer" on the vault if needed.
# The container app reads the secret at its next revision (redeploy) or within ~30 min.

# shellcheck source=common.sh
source "$(dirname "$0")/common.sh"
require_login
require_tools python

ROTATE=false
[ "${1:-}" = "--rotate" ] && ROTATE=true

VAULT="$(deployment_output keyVaultName)"
[ -n "$VAULT" ] || die "no Key Vault found: deploy stage 'infra' first"
VAULT_ID="$(az keyvault show -n "$VAULT" --query id -o tsv)"

confirm "This will set secret 'api-keys' in Key Vault $VAULT (rotate: $ROTATE) and, if needed,
grant you 'Key Vault Secrets Officer' on that vault."

ME="$(signed_in_object_id)"
assign_role "$ME" User "$ROLE_KV_SECRETS_OFFICER" "$VAULT_ID"

NEW_KEY="$(python -c 'import secrets; print(secrets.token_urlsafe(32))')"
VALUE="$NEW_KEY"
if $ROTATE; then
  PREVIOUS=""
  for attempt in 1 2 3 4 5 6; do
    PREVIOUS="$(az keyvault secret show --vault-name "$VAULT" -n api-keys --query value -o tsv 2>/dev/null || true)"
    [ -n "$PREVIOUS" ] && break
    [ "$attempt" = 6 ] && die "could not read the current keys to rotate (nothing changed)"
    sleep 20
  done
  VALUE="$NEW_KEY,${PREVIOUS%%,*}"
fi

# Role assignments can take a minute to apply: retry.
for attempt in 1 2 3 4 5 6; do
  if az keyvault secret set --vault-name "$VAULT" -n api-keys --value "$VALUE" \
      --content-type "comma-separated API keys" -o none 2>/dev/null; then
    break
  fi
  [ "$attempt" = 6 ] && die "could not write the secret (permissions still propagating?)"
  sleep 20
done

log "Secret 'api-keys' updated. Your new API key (shown once):"
printf '\n  %s\n\n' "$NEW_KEY"
