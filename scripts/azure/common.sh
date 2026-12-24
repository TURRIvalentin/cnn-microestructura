#!/usr/bin/env bash
# Constants are used by the scripts that source this file.
# shellcheck disable=SC2034
# Shared settings and helpers for the owner-run Azure scripts (sourced, not executed).
# Every script that changes Azure shows what it will do and asks for confirmation.

set -euo pipefail

# Git Bash on Windows (MSYS) rewrites arguments that look like POSIX paths when it starts a
# Windows program, and az runs python.exe: '--scope /subscriptions/...' would arrive as
# 'C:/Program Files/Git/subscriptions/...'. Exclude Azure resource ids from that conversion
# (no effect on Linux, macOS or WSL).
export MSYS2_ARG_CONV_EXCL="/subscriptions${MSYS2_ARG_CONV_EXCL:+;$MSYS2_ARG_CONV_EXCL}"

# Run from the repository root, so relative paths (deploy/, data/, scripts/) resolve.
REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$REPO_ROOT"

LOCATION="${LOCATION:-eastus2}"
RG_APP="${RG_APP:-rg-dferrite}"            # everything the app needs; deleted by teardown.sh
RG_CICD="${RG_CICD:-rg-dferrite-cicd}"     # deployment identity only; survives teardown
DEPLOY_IDENTITY="${DEPLOY_IDENTITY:-id-dferrite-deploy}"
REPO="${REPO:-TURRIvalentin/cnn-microestructura}"
BRANCH="${BRANCH:-main}"                   # the only branch the environment accepts
DEPLOY_ENVIRONMENT="${DEPLOY_ENVIRONMENT:-azure-deploy}"  # GitHub environment trusted by Azure
APP_NAME="${APP_NAME:-ca-dferrite-api}"
DEPLOYMENT_NAME="${DEPLOYMENT_NAME:-main}"

# Built-in role definition ids.
ROLE_CONTRIBUTOR="b24988ac-6180-42a0-ab88-20f7382dd24c"
ROLE_RBAC_ADMIN="f58310d9-a9f6-439a-9e8d-f62e7b41a168"
ROLE_ACR_PULL="7f951dda-4ed3-4680-a7ca-43fe172d538d"
ROLE_ACR_PUSH="8311e382-0749-4cb8-b61a-304f252e45ec"
ROLE_BLOB_READER="2a2b9908-6ea1-4ae2-8e65-a410df84e7d1"
ROLE_BLOB_CONTRIBUTOR="ba92f5b4-2d11-453d-a403-e96b0029c9fe"
ROLE_KV_SECRETS_USER="4633458b-17de-408a-b874-0445c86b69e6"        # gitleaks:allow (public role id)
ROLE_KV_SECRETS_OFFICER="b86a8fe4-44ce-4948-aee5-eccb2c155cd7"     # gitleaks:allow (public role id)

log() { printf '\n==> %s\n' "$*"; }
die() { printf 'error: %s\n' "$*" >&2; exit 1; }

require_tools() {
  local tool
  for tool in "$@"; do
    command -v "$tool" >/dev/null 2>&1 || die "'$tool' is not installed (see docs/DEPLOY.md)"
  done
}

# The project's environment (.venv) must be active: scripts/model_lock.py imports dferrite.
require_project_python() {
  require_tools python
  python -c 'import dferrite' >/dev/null 2>&1 \
    || die "activate the project's virtual environment first (see docs/DEPLOY.md)"
}

require_login() {
  require_tools az
  az account show >/dev/null 2>&1 || die "run 'az login' first"
  SUBSCRIPTION_ID="$(az account show --query id -o tsv)"
  TENANT_ID="$(az account show --query tenantId -o tsv)"
  printf 'Subscription: %s (%s)\n' "$(az account show --query name -o tsv)" "$SUBSCRIPTION_ID"
}

# Answers to confirmations are read from the controlling terminal (/dev/tty), never from
# stdin: a pipe ('yes | bash bootstrap.sh'), a here-string or a redirected file cannot answer
# them, and a run without a terminal (CI, a background job, a tool with no TTY) stops here,
# before anything is changed. The question is written to the terminal as well, so it is
# shown even when stdout is redirected. Every script that changes something must ask
# through confirm or confirm_typed, before its first change (tests/test_azure_scripts.py).

# ask_terminal <variable> "<prompt>": shows the prompt on the terminal and stores the line
# typed there in <variable>.
ask_terminal() {
  local __line
  { printf '%s' "$2" >/dev/tty; } 2>/dev/null \
    || die "no terminal to confirm on: run this script yourself in an interactive terminal (answers are never read from stdin)"
  IFS= read -r __line </dev/tty || __line=""
  printf -v "$1" '%s' "$__line"
}

# confirm "<summary>": the user must type 'yes' on the terminal.
confirm() {
  local prompt answer
  printf -v prompt '\n%s\n\nType "yes" to continue: ' "$1"
  ask_terminal answer "$prompt"
  [ "$answer" = "yes" ] || die "cancelled"
}

# confirm_typed "<what>" "<expected>": the user must type <expected> on the terminal.
confirm_typed() {
  local prompt answer
  printf -v prompt '\nType %s (%s) to confirm: ' "$1" "$2"
  ask_terminal answer "$prompt"
  [ "$answer" = "$2" ] || die "cancelled"
}

# Deployment output from the last 'main' deployment of the app resource group.
deployment_output() {
  az deployment group show -g "$RG_APP" -n "$DEPLOYMENT_NAME" \
    --query "properties.outputs.$1.value" -o tsv
}

# assign_role <principal object id> <principal type> <role id> <scope>: idempotent.
assign_role() {
  local principal="$1" type="$2" role="$3" scope="$4"
  local existing
  existing="$(az role assignment list --assignee "$principal" --role "$role" --scope "$scope" \
    --query "length(@)" -o tsv)"
  if [ "$existing" = "0" ]; then
    az role assignment create --assignee-object-id "$principal" \
      --assignee-principal-type "$type" --role "$role" --scope "$scope" -o none
  fi
}

signed_in_object_id() {
  az ad signed-in-user show --query id -o tsv
}
