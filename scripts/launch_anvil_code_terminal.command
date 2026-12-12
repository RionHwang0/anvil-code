#!/usr/bin/env bash
set -e

ROOT_DIR="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT_DIR"
unset NO_COLOR
export FORCE_COLOR=1
exec "$ROOT_DIR/bin/anvil"
