#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT_DIR"

if [[ -n "${PYTHON_BIN:-}" ]]; then
  PYTHON_EXEC="$PYTHON_BIN"
elif [[ -x "$ROOT_DIR/.venv/bin/python" ]]; then
  PYTHON_EXEC="$ROOT_DIR/.venv/bin/python"
elif [[ -x "$ROOT_DIR/.venv-build/bin/python" ]]; then
  PYTHON_EXEC="$ROOT_DIR/.venv-build/bin/python"
else
  PYTHON_EXEC="python3"
fi

export PYTHONPYCACHEPREFIX="${PYTHONPYCACHEPREFIX:-${TMPDIR:-/tmp}/anvil-code-pycache}"
exec "$PYTHON_EXEC" "$@"
