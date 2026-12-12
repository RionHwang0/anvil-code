#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT_DIR"

PYTHON_BIN="${PYTHON_BIN:-python3}"
VENV_DIR="${VENV_DIR:-.venv-build}"
DIST_DIR="${DIST_DIR:-dist}"
BUILD_DIR="${BUILD_DIR:-build}"
ARTIFACT_DIR="${ARTIFACT_DIR:-release}"

"$PYTHON_BIN" -m venv "$VENV_DIR"
# shellcheck source=/dev/null
source "$VENV_DIR/bin/activate"

if [[ -n "${WHEELHOUSE:-}" ]]; then
  python -m pip install --no-index --find-links "$WHEELHOUSE" -r requirements-build.txt
else
  python -m pip install -r requirements-build.txt
fi

pyinstaller \
  --clean \
  --noconfirm \
  --distpath "$DIST_DIR" \
  --workpath "$BUILD_DIR" \
  anvil-code.spec

mkdir -p "$ARTIFACT_DIR"
artifact_tmp="$ARTIFACT_DIR/.anvil.$$.tmp"
trap 'rm -f "$artifact_tmp"' EXIT
cp "$DIST_DIR/anvil" "$artifact_tmp"
chmod +x "$artifact_tmp"
mv -f "$artifact_tmp" "$ARTIFACT_DIR/anvil"
trap - EXIT

"$ARTIFACT_DIR/anvil" --self-check --json >/dev/null
"$ARTIFACT_DIR/anvil" --version >/dev/null

cat <<EOF
Built $ARTIFACT_DIR/anvil

Install on the target Linux host:
  install -m 0755 $ARTIFACT_DIR/anvil /usr/local/bin/anvil

Run:
  OPENAI_BASE_URL=http://internal-vllm:8000/v1 \\
  OPENAI_API_KEY=dummy \\
  OPENAI_MODEL=qwen-3.6-35b \\
  anvil
EOF
