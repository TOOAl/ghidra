#!/usr/bin/env sh
# Offline-first setup checks for the portable AI Brain.
set -eu

SCRIPT_DIR=$(CDPATH= cd -- "$(dirname -- "$0")" && pwd)
cd "$SCRIPT_DIR"

PREPARE_CPU=0
ALLOW_NETWORK=0
for arg in "$@"; do
    case "$arg" in
        --prepare-cpu) PREPARE_CPU=1 ;;
        --allow-network) ALLOW_NETWORK=1 ;;
        --help)
            echo "Usage: sh ./setup_portable.sh [--prepare-cpu] [--allow-network]"
            echo "  --prepare-cpu   create an isolated optional NumPy/PyTorch CPU environment"
            echo "  --allow-network permit pip package-index access (otherwise use local wheelhouse)"
            exit 0
            ;;
        *) echo "Unknown option: $arg" >&2; exit 2 ;;
    esac
done
if [ "$ALLOW_NETWORK" -eq 1 ] && [ "$PREPARE_CPU" -ne 1 ]; then
    echo "--allow-network requires --prepare-cpu." >&2
    exit 2
fi

for dir in state models runtime vault skills specimens brain_knowledge brain_snapshots; do
    mkdir -p "$SCRIPT_DIR/$dir"
done

PY_EXE=""
for candidate in "$SCRIPT_DIR/runtime/python/bin/python3" "$SCRIPT_DIR/runtime/python/bin/python"; do
    if [ -x "$candidate" ] &&
       "$candidate" -c 'import sys; raise SystemExit(sys.version_info < (3, 10))' >/dev/null 2>&1; then
        PY_EXE="$candidate"
        break
    fi
done
if [ -z "$PY_EXE" ]; then
    for candidate in python3 python; do
        if command -v "$candidate" >/dev/null 2>&1 &&
           "$candidate" -c 'import sys; raise SystemExit(sys.version_info < (3, 10))' >/dev/null 2>&1; then
            PY_EXE="$candidate"
            break
        fi
    done
fi

if [ -z "$PY_EXE" ]; then
    echo "[AI Brain] Python 3.10 or newer was not found in runtime/python or on PATH." >&2
    echo "           Stage a matching portable runtime at runtime/python before transfer." >&2
    exit 2
fi

for script in run_brain.py portable_launcher.py start_brain.sh start_mac_linux.sh; do
    [ ! -f "$SCRIPT_DIR/$script" ] || chmod +x "$SCRIPT_DIR/$script"
done

if [ "$PREPARE_CPU" -eq 1 ]; then
    if [ "$ALLOW_NETWORK" -eq 1 ]; then
        "$PY_EXE" "$SCRIPT_DIR/brain_engine/cpu_dependencies.py" \
            --root "$SCRIPT_DIR" --install --allow-network
    else
        "$PY_EXE" "$SCRIPT_DIR/brain_engine/cpu_dependencies.py" \
            --root "$SCRIPT_DIR" --install
    fi
fi

echo "AI Brain portable setup checks passed."
echo "Python: $($PY_EXE --version 2>&1)"
echo "The memory UI uses the Python standard library."
echo "Optional CPU Python dependencies use an isolated environment."
echo "  Prepare offline from runtime/wheelhouse/cpu: sh ./setup_portable.sh --prepare-cpu"
echo "  Explicit network installation: sh ./setup_portable.sh --prepare-cpu --allow-network"
echo "Local GGUF inference also needs runtime/llama-server and models/*.gguf."
echo "Setup never downloads a native runtime or model."
echo "Start with: sh ./start_brain.sh"
