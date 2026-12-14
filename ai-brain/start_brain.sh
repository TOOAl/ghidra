#!/usr/bin/env sh
# Compatibility alias; keep the shared platform launcher as the sole policy owner.
set -eu
SCRIPT_DIR=$(CDPATH= cd -- "$(dirname -- "$0")" && pwd)
exec sh "$SCRIPT_DIR/start_mac_linux.sh" "$@"
