#!/usr/bin/env sh
set -eu
SCRIPT_DIR=$(CDPATH= cd -- "$(dirname -- "$0")" && pwd)
cd "$SCRIPT_DIR"

# Storage preference only; this does not isolate an external Ollama service.
export OLLAMA_MODELS="$SCRIPT_DIR/models"
# Native model engines must be started explicitly, never from the first GGUF.
# The bridge reads state/runtime_profile.json before permitting model requests.
exec python3 "$SCRIPT_DIR/run_brain.py" "$@"
