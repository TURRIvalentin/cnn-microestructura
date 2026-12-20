#!/usr/bin/env bash
# Upload the model bundle to the private "models" container, run by the OWNER.
#   1. checks the local bundle against deploy/model.lock.json (scripts/model_lock.py --check);
#   2. grants the signed-in user "Storage Blob Data Contributor" on the models account if
#      needed (shared keys are disabled, so uploads use Entra ID);
#   3. uploads model.onnx, head.npz and model.json to models/<version>/;
#   4. compares each blob's Content-MD5 with the local file.
#
# Usage: bash scripts/azure/upload_model.sh [bundle dir relative to the repository root,
#        default data/models/<lock version>], with the project's .venv active.

# shellcheck source=common.sh
source "$(dirname "$0")/common.sh"
require_login
require_project_python

VERSION="$(python -c "import json; print(json.load(open('deploy/model.lock.json'))['version'])")"
BUNDLE="${1:-data/models/$VERSION}"
python scripts/model_lock.py --name "$VERSION" --check

ACCOUNT="$(deployment_output modelsAccountName)"
[ -n "$ACCOUNT" ] || die "no models storage account found: deploy stage 'infra' first"
ACCOUNT_ID="$(az storage account show -n "$ACCOUNT" -g "$RG_APP" --query id -o tsv)"

confirm "This will upload $BUNDLE/{model.onnx,head.npz,model.json} to
$ACCOUNT/models/$VERSION/ (overwriting) and, if needed, grant you
'Storage Blob Data Contributor' on $ACCOUNT."

ME="$(signed_in_object_id)"
assign_role "$ME" User "$ROLE_BLOB_CONTRIBUTOR" "$ACCOUNT_ID"

md5_b64() { python -c "import base64,hashlib,sys; print(base64.b64encode(hashlib.md5(open(sys.argv[1],'rb').read()).digest()).decode())" "$1"; }

for name in model.onnx head.npz model.json; do
  log "Uploading $name"
  for attempt in 1 2 3 4 5 6; do
    if az storage blob upload --auth-mode login --account-name "$ACCOUNT" -c models \
        -n "$VERSION/$name" -f "$BUNDLE/$name" --overwrite -o none 2>/dev/null; then
      break
    fi
    [ "$attempt" = 6 ] && die "upload failed (permissions still propagating?)"
    sleep 20
  done
  remote="$(az storage blob show --auth-mode login --account-name "$ACCOUNT" -c models \
    -n "$VERSION/$name" --query properties.contentSettings.contentMd5 -o tsv)"
  [ "$remote" = "$(md5_b64 "$BUNDLE/$name")" ] || die "$name: uploaded content differs"
done

log "Model $VERSION uploaded and verified. The app checks the SHA-256 digests again at start-up."
