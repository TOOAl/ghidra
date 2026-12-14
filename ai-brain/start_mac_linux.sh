#!/usr/bin/env sh
set -eu
SCRIPT_DIR=$(CDPATH= cd -- "$(dirname -- "$0")" && pwd)
cd "$SCRIPT_DIR"

OS_TAG=$(uname -s | tr '[:upper:]' '[:lower:]')
ARCH_TAG=$(uname -m | tr '[:upper:]' '[:lower:]')
case "$OS_TAG:$ARCH_TAG" in
    darwin:x86_64|darwin:amd64) PLATFORM_TAG=macos-x86_64 ;;
    darwin:arm64|darwin:aarch64) PLATFORM_TAG=macos-arm64 ;;
    linux:x86_64|linux:amd64) PLATFORM_TAG=linux-x86_64 ;;
    linux:arm64|linux:aarch64) PLATFORM_TAG=linux-arm64 ;;
    *) PLATFORM_TAG="" ;;
esac

# Default shared data and model storage to this drive without overriding an
# explicitly configured root.
if [ -z "${AI_BRAIN_DATA_ROOT:-}" ]; then
    export AI_BRAIN_DATA_ROOT="$SCRIPT_DIR"
fi
# A multi-platform external drive shares one data root but keeps native app and
# Ghidra runtimes in per-OS/architecture directories. This path needs no host
# Python: the CI-built onedir app includes its own interpreter.
if [ -n "$PLATFORM_TAG" ]; then
    OFFLINE_APP_DIR="$SCRIPT_DIR/apps/$PLATFORM_TAG/AI_Brain"
    OFFLINE_APP="$OFFLINE_APP_DIR/AI_Brain"
    OFFLINE_LAUNCHER="$OFFLINE_APP_DIR/start_brain.sh"
    if [ -L "$OFFLINE_APP" ]; then
        echo "[AI Brain] Refusing a symlinked native app executable." >&2
        exit 2
    fi
    if [ -f "$OFFLINE_APP" ] && [ ! -x "$OFFLINE_APP" ]; then
        if ! chmod u+x "$OFFLINE_APP" 2>/dev/null; then
            echo "[AI Brain] The drive filesystem does not permit executing the native app." >&2
            echo "           Use a writable filesystem/mount with executable permissions." >&2
            exit 2
        fi
    fi
    if [ -x "$OFFLINE_APP" ]; then
        if [ -L "$OFFLINE_LAUNCHER" ] || [ ! -f "$OFFLINE_LAUNCHER" ]; then
            echo "[AI Brain] The native app's platform launcher is missing or unsafe." >&2
            exit 2
        fi
        export AI_BRAIN_DATA_ROOT="${AI_BRAIN_DATA_ROOT:-$SCRIPT_DIR}"
        export BRAIN_TOOLCHAIN_DIR="${BRAIN_TOOLCHAIN_DIR:-$AI_BRAIN_DATA_ROOT/runtime/ghidra/$PLATFORM_TAG}"
        unset JAVA_HOME JDK_HOME JRE_HOME JDK_JAVA_OPTIONS JAVA_TOOL_OPTIONS _JAVA_OPTIONS
        unset JAVA_OPTS JAVA_OPTIONS GHIDRA_HOME GHIDRA_INSTALL_DIR GHIDRA_JAVA_HOME
        unset GHIDRA_PYTHON GHIDRA_WORKER
        unset PYTHONHOME PYTHONPATH PYTHONEXECUTABLE PYTHONUSERBASE PYTHONSTARTUP
        unset VIRTUAL_ENV CONDA_PREFIX
        exec sh "$OFFLINE_LAUNCHER" "$@"
    fi
    if [ -d "$OFFLINE_APP_DIR" ]; then
        echo "[AI Brain] The native app package exists but its executable is missing." >&2
        exit 2
    fi
fi

PY_EXE=""
# Prefer the relocatable, OS/architecture-specific interpreter on the drive.
PYTHON_RUNTIME="$AI_BRAIN_DATA_ROOT/runtime/python/$PLATFORM_TAG"
for candidate in \
    "$PYTHON_RUNTIME/bin/python3" \
    "$PYTHON_RUNTIME/bin/python3.11" \
    "$PYTHON_RUNTIME/bin/python"; do
    if [ -x "$candidate" ] &&
       PYTHONHOME="$PYTHON_RUNTIME" PYTHONPATH= \
           "$candidate" -c 'import sys; raise SystemExit(sys.version_info < (3, 10))' \
           >/dev/null 2>&1; then
        PY_EXE="$candidate"
        break
    fi
done

if [ -z "$PY_EXE" ]; then
    for candidate in \
        "$SCRIPT_DIR/runtime/python/bin/python3" \
        "$SCRIPT_DIR/runtime/python/bin/python"; do
        if [ -x "$candidate" ] &&
           PYTHONHOME="$SCRIPT_DIR/runtime/python" PYTHONPATH= \
               "$candidate" -c 'import sys; raise SystemExit(sys.version_info < (3, 10))' \
               >/dev/null 2>&1; then
            PY_EXE="$candidate"
            break
        fi
    done
fi

# A source-only transfer may not yet include a portable runtime; then use Python
# already present on the host without downloading or installing anything.
if [ -z "$PY_EXE" ]; then
    for candidate in python3 python; do
        if command -v "$candidate" >/dev/null 2>&1 &&
           "$candidate" -c 'import sys; raise SystemExit(sys.version_info < (3, 10))' >/dev/null 2>&1; then
            PY_EXE="$candidate"
            break
        fi
    done
fi

# Reuse a prepared venv only for the matching OS/CPU architecture. Venvs are
# host-Python based, so validate the interpreter and fall back to the bundled runtime.
for candidate in "$SCRIPT_DIR/runtime/venvs/${OS_TAG}-${ARCH_TAG}-py"*/bin/python; do
    if [ -x "$candidate" ] &&
       "$candidate" -c 'import sys; raise SystemExit(sys.version_info < (3, 10))' >/dev/null 2>&1; then
        PY_EXE="$candidate"
        break
    fi
done

# Point a selected standalone interpreter at its relocated stdlib prefix.
case "$PY_EXE" in
    "$PYTHON_RUNTIME"/*) export PYTHONHOME="$PYTHON_RUNTIME" ;;
    "$SCRIPT_DIR/runtime/python/"*) export PYTHONHOME="$SCRIPT_DIR/runtime/python" ;;
esac

if [ -z "$PY_EXE" ]; then
    echo "[AI Brain] Python 3.10 or newer was not found." >&2
    echo "           Stage a matching runtime under runtime/python or provide Python on PATH." >&2
    exit 2
fi

# The shared entry point may manage a bundled CPU engine after RAM preflight.
exec "$PY_EXE" "$SCRIPT_DIR/run_brain.py" --host 127.0.0.1 --port 8765 "$@"
