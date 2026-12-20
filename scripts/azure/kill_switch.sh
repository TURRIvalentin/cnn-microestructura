#!/usr/bin/env bash
# Emergency stop, run by the OWNER: disables the container app's ingress, so no request
# reaches the app or is billed as a request. Everything else stays deployed (the registry
# keeps billing about USD 0.17/day). To bring the service back, run the Deploy workflow
# (action=deploy, stage=full), which restores the ingress exactly as declared in Bicep.
# To stop all spending, use teardown.sh instead.
#
# Usage: bash scripts/azure/kill_switch.sh

# shellcheck source=common.sh
source "$(dirname "$0")/common.sh"
require_login

confirm "This will DISABLE public ingress of $APP_NAME in $RG_APP (the API and demo stop answering)."

az containerapp ingress disable -n "$APP_NAME" -g "$RG_APP" -o none
log "Ingress disabled. Restore it by running the Deploy workflow (stage=full)."
