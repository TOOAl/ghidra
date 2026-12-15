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
# POSIX bundles are stored as ordinary tar files in the exFAT layout. Restore
# symlinks and executable bits to a local cache before launching; shared data
# and the model remain on the external drive.
if [ -n "$PLATFORM_TAG" ]; then
    NATIVE_CACHE_DIR=""
    NATIVE_ARCHIVE="$SCRIPT_DIR/native_payloads/$PLATFORM_TAG.tar.gz"
    if [ -L "$SCRIPT_DIR/native_payloads" ] || [ -L "$NATIVE_ARCHIVE" ]; then
        echo "[AI Brain] Native payload path must not be a symbolic link." >&2
        exit 2
    fi
    if [ -d "$SCRIPT_DIR/native_payloads" ] && [ ! -f "$NATIVE_ARCHIVE" ]; then
        echo "[AI Brain] This drive has no native payload for $PLATFORM_TAG." >&2
        exit 2
    fi
    if [ -d "$SCRIPT_DIR/apps" ] &&
        [ ! -d "$SCRIPT_DIR/apps/$PLATFORM_TAG/AI_Brain" ] &&
        [ ! -f "$NATIVE_ARCHIVE" ]; then
        echo "[AI Brain] This drive has no native app for $PLATFORM_TAG." >&2
        echo "           Do not use a host Python as a substitute for a missing app." >&2
        exit 2
    fi
    if [ -f "$NATIVE_ARCHIVE" ]; then
        NATIVE_SIDECAR="$NATIVE_ARCHIVE.sha256"
        if [ ! -f "$NATIVE_SIDECAR" ]; then
            echo "[AI Brain] Native payload checksum file is missing." >&2
            exit 2
        fi
        EXPECTED_SHA=$(awk 'NR == 1 { print $1; exit }' "$NATIVE_SIDECAR")
        case "$EXPECTED_SHA" in
            *[!0123456789abcdef]*|'')
                echo "[AI Brain] Native payload checksum format is invalid." >&2
                exit 2
                ;;
        esac
        if [ "${#EXPECTED_SHA}" -ne 64 ]; then
            echo "[AI Brain] Native payload checksum has the wrong length." >&2
            exit 2
        fi
        if command -v sha256sum >/dev/null 2>&1; then
            ACTUAL_SHA=$(sha256sum "$NATIVE_ARCHIVE" | awk '{ print $1 }')
        elif command -v shasum >/dev/null 2>&1; then
            ACTUAL_SHA=$(shasum -a 256 "$NATIVE_ARCHIVE" | awk '{ print $1 }')
        else
            echo "[AI Brain] sha256sum or shasum is required to verify the native payload." >&2
            exit 2
        fi
        if [ "$ACTUAL_SHA" != "$EXPECTED_SHA" ]; then
            echo "[AI Brain] Native payload checksum mismatch; refusing to extract it." >&2
            exit 2
        fi

        if [ -n "${AI_BRAIN_NATIVE_CACHE:-}" ]; then
            CACHE_BASE=$AI_BRAIN_NATIVE_CACHE
        elif [ "$OS_TAG" = "darwin" ] && [ -n "${HOME:-}" ]; then
            CACHE_BASE="$HOME/Library/Caches"
        elif [ -n "${XDG_CACHE_HOME:-}" ]; then
            CACHE_BASE=$XDG_CACHE_HOME
        elif [ -n "${HOME:-}" ]; then
            CACHE_BASE="$HOME/.cache"
        else
            echo "[AI Brain] Set HOME or AI_BRAIN_NATIVE_CACHE to a local cache folder." >&2
            exit 2
        fi
        case "$CACHE_BASE" in
            /*) ;;
            *)
                echo "[AI Brain] AI_BRAIN_NATIVE_CACHE must be an absolute local path." >&2
                exit 2
                ;;
        esac
        CACHE_PARENT="$CACHE_BASE/AI_Brain_Portable/$PLATFORM_TAG"
        NATIVE_CACHE_DIR="$CACHE_PARENT/$EXPECTED_SHA"
        APP_CACHED="$NATIVE_CACHE_DIR/apps/$PLATFORM_TAG/AI_Brain/AI_Brain"
        LAUNCHER_CACHED="$NATIVE_CACHE_DIR/apps/$PLATFORM_TAG/AI_Brain/start_brain.sh"
        GHIDRA_CACHED="$NATIVE_CACHE_DIR/runtime/ghidra/$PLATFORM_TAG/GHIDRA_RUNTIME_MANIFEST.json"
        CACHE_MARKER="$NATIVE_CACHE_DIR/.ai-brain-payload-sha256"
        if [ -L "$NATIVE_CACHE_DIR" ]; then
            echo "[AI Brain] Native cache path is a symbolic link; refusing it." >&2
            exit 2
        fi
        if [ ! -f "$CACHE_MARKER" ] ||
            [ "$(cat "$CACHE_MARKER" 2>/dev/null || true)" != "$EXPECTED_SHA" ] ||
            [ ! -x "$APP_CACHED" ] || [ ! -f "$LAUNCHER_CACHED" ] || [ ! -f "$GHIDRA_CACHED" ]; then
            if [ -e "$NATIVE_CACHE_DIR" ]; then
                echo "[AI Brain] An incomplete native cache already exists; refusing to overwrite it." >&2
                echo "           Ask an adult to inspect or choose another local cache folder." >&2
                exit 2
            fi
            if ! mkdir -p "$CACHE_PARENT"; then
                echo "[AI Brain] Cannot create the local native cache directory." >&2
                exit 2
            fi
            TEMP_CACHE=$(mktemp -d "$CACHE_PARENT/.extract-XXXXXX") || {
                echo "[AI Brain] Cannot create a temporary native cache directory." >&2
                exit 2
            }
            if ! tar -xzf "$NATIVE_ARCHIVE" -C "$TEMP_CACHE"; then
                rm -rf "$TEMP_CACHE"
                echo "[AI Brain] Native payload could not be unpacked to the local cache." >&2
                echo "           Use a local filesystem that supports symlinks and executable files." >&2
                exit 2
            fi
            APP_CACHED="$TEMP_CACHE/apps/$PLATFORM_TAG/AI_Brain/AI_Brain"
            LAUNCHER_CACHED="$TEMP_CACHE/apps/$PLATFORM_TAG/AI_Brain/start_brain.sh"
            GHIDRA_CACHED="$TEMP_CACHE/runtime/ghidra/$PLATFORM_TAG/GHIDRA_RUNTIME_MANIFEST.json"
            if [ ! -x "$APP_CACHED" ] || [ ! -f "$LAUNCHER_CACHED" ] || [ ! -f "$GHIDRA_CACHED" ]; then
                rm -rf "$TEMP_CACHE"
                echo "[AI Brain] Native payload is incomplete after extraction." >&2
                exit 2
            fi
            printf '%s\n' "$EXPECTED_SHA" > "$TEMP_CACHE/.ai-brain-payload-sha256"
            if ! mv "$TEMP_CACHE" "$NATIVE_CACHE_DIR"; then
                rm -rf "$TEMP_CACHE"
                echo "[AI Brain] Could not publish the native payload in the local cache." >&2
                exit 2
            fi
        fi
    fi

    if [ -n "$NATIVE_CACHE_DIR" ]; then
        OFFLINE_APP_DIR="$NATIVE_CACHE_DIR/apps/$PLATFORM_TAG/AI_Brain"
        BRAIN_TOOLCHAIN_DIR="$NATIVE_CACHE_DIR/runtime/ghidra/$PLATFORM_TAG"
    else
        OFFLINE_APP_DIR="$SCRIPT_DIR/apps/$PLATFORM_TAG/AI_Brain"
        BRAIN_TOOLCHAIN_DIR="${BRAIN_TOOLCHAIN_DIR:-$AI_BRAIN_DATA_ROOT/runtime/ghidra/$PLATFORM_TAG}"
    fi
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
