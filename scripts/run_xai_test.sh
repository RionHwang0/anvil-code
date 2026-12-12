#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
ENV_FILE="${ANVIL_CODE_XAI_ENV:-$ROOT_DIR/.env.xai}"

if [[ ! -f "$ENV_FILE" ]]; then
  echo "xAI environment file not found: $ENV_FILE" >&2
  echo "Create it from .env.xai.example and set OPENAI_API_KEY." >&2
  exit 2
fi

set -a
# shellcheck disable=SC1090
source "$ENV_FILE"
set +a

export ANVIL_CODE_SKIP_PROJECT_ENV=1
export ANVIL_CODE_MODEL_OVERRIDE="${OPENAI_MODEL:-grok-build-0.1}"
exec "$ROOT_DIR/scripts/python_runtime.sh" \
  "$ROOT_DIR/assistant.py" \
  "$@"
