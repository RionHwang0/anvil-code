#!/usr/bin/env bash
# Build the Linux x86_64 executable inside an AlmaLinux 8 container (glibc 2.28),
# so it runs on RHEL/Rocky/Alma 8+ and Ubuntu 20.04+.
#
#   scripts/build_linux_in_container.sh            (docker, podman or nerdctl on a Linux x86_64 host,
#                                                   or an ARM host that can run amd64 containers)
# Output: release/linux-x86_64/anvil
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
ENGINE="${CONTAINER_ENGINE:-$(command -v docker || command -v podman || command -v nerdctl)}"
IMAGE="${BUILD_IMAGE:-almalinux:8}"
OUT_DIR="${OUT_DIR:-$ROOT_DIR/release/linux-x86_64}"
STAGE="$(mktemp -d)"
trap 'rm -rf "$STAGE"' EXIT

# Only what the build needs; never private environment files.
tar -C "$ROOT_DIR" --exclude='__pycache__' -cf - \
  assistant.py bin anvil_code anvil-code.spec requirements.txt requirements-build.txt .anvil-code \
  | tar -xf - -C "$STAGE"
mkdir -p "$STAGE/out"

"$ENGINE" run --rm --platform linux/amd64 -v "$STAGE:/work" -w /work "$IMAGE" bash -euc '
  if ! command -v python3.11 >/dev/null; then
    dnf -y -q install python3.11 python3.11-pip binutils >/dev/null
  fi
  python3.11 -m pip -q install -r requirements-build.txt
  python3.11 -m PyInstaller --clean --noconfirm --distpath /tmp/dist --workpath /tmp/build anvil-code.spec >/tmp/build.log 2>&1 \
    || { tail -30 /tmp/build.log; exit 1; }
  /tmp/dist/anvil --self-check --json >/dev/null
  /tmp/dist/anvil --version
  cp /tmp/dist/anvil /work/out/anvil
  chmod 0755 /work/out/anvil
  ldd --version | head -1
'
mkdir -p "$OUT_DIR"
cp "$STAGE/out/anvil" "$OUT_DIR/anvil"
echo "Built $OUT_DIR/anvil"
