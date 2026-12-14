#!/usr/bin/env python3
"""Build a native, self-contained AI Brain app directory.

The output is a PyInstaller ``onedir`` package: Python, CPU PyTorch, and
Transformers are bundled; the destination PC installs none of them. Inference
runs inside the AI Brain process from the shared ``models/brain_model`` directory.
No llama-server, model subprocess, or network endpoint is required. The app
artifact contains code only; models and user state are assembled once at the
external-drive root and shared across OS-specific app directories.

Run this on each native OS/architecture; PyInstaller does not cross-build.
"""

from __future__ import annotations

import argparse
import hashlib
import importlib.metadata
import json
import os
import platform
import shutil
import subprocess
import sys
import tempfile
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
from brain_engine.model_contract import (  # noqa: E402 - add project root first
    MANIFEST_NAME as MODEL_MANIFEST_NAME,
)
from brain_engine.model_contract import (  # noqa: E402
    MODEL_CLASS,
    MODEL_DIR_NAME,
    MODEL_FILES_SHA256,
    MODEL_FORMAT,
    MODEL_ID,
    MODEL_REVISION,
    MODEL_TYPE,
    REQUIRED_MODEL_FILES,
)

SPEC = ROOT / "AI_Brain.spec"
PYINSTALLER_VERSION = "6.22.3"
INFERENCE_DEPENDENCIES = {
    "numpy": "1.26.4",
    "torch": "2.2.2",
    "transformers": "4.51.3",
    "huggingface-hub": "0.30.2",
    "tokenizers": "0.21.4",
    "safetensors": "0.8.0",
}
APP_NAME = "AI_Brain"
APP_ASSETS = ("web", "config")


class BundleBuildError(RuntimeError):
    """The self-contained package cannot be safely built from these inputs."""


def _machine_name() -> str:
    machine = platform.machine().strip().lower()
    return {
        "amd64": "x86_64",
        "x64": "x86_64",
        "aarch64": "arm64",
    }.get(machine, machine or "unknown")


def _platform_name() -> str:
    name = platform.system()
    if name not in {"Linux", "Windows", "Darwin"}:
        raise BundleBuildError(
            f"unsupported build operating system: {name or 'unknown'}"
        )
    return {"Darwin": "macos"}.get(name, name.lower())


def _check_source_directory(path: Path, label: str) -> Path:
    if path.is_symlink():
        raise BundleBuildError(f"{label} must not be a symlink: {path}")
    try:
        resolved = path.resolve(strict=True)
    except OSError as exc:
        raise BundleBuildError(f"{label} does not exist: {path}") from exc
    if not resolved.is_dir():
        raise BundleBuildError(f"{label} is not a directory: {path}")
    return resolved


def _copy_tree_without_links(
    source: Path,
    destination: Path,
    *,
    excluded_directories: set[str] | None = None,
) -> int:
    """Copy regular files only; reject links and special files instead of following them."""
    source = _check_source_directory(source, "copy source")
    excluded = excluded_directories or set()
    destination.mkdir(parents=True, exist_ok=True)
    copied = 0

    for current, directory_names, filenames in os.walk(source, followlinks=False):
        current_path = Path(current)
        relative_dir = current_path.relative_to(source)
        destination_dir = destination / relative_dir
        destination_dir.mkdir(parents=True, exist_ok=True)

        for name in list(directory_names):
            source_dir = current_path / name
            if source_dir.is_symlink():
                raise BundleBuildError(
                    f"refusing symbolic link in payload: {source_dir}"
                )
            if name in excluded:
                directory_names.remove(name)
                continue
            if not source_dir.is_dir():
                raise BundleBuildError(
                    f"refusing non-directory payload entry: {source_dir}"
                )
            (destination_dir / name).mkdir(parents=True, exist_ok=True)

        for name in filenames:
            source_file = current_path / name
            if source_file.is_symlink():
                raise BundleBuildError(
                    f"refusing symbolic link in payload: {source_file}"
                )
            if not source_file.is_file():
                raise BundleBuildError(
                    f"refusing non-regular payload entry: {source_file}"
                )
            shutil.copy2(source_file, destination_dir / name)
            copied += 1
    return copied


def _stage_pyinstaller_output(source: Path, destination: Path) -> None:
    """Move a native onedir tree without rewriting framework symlinks.

    On macOS, PyInstaller's bundled Python.framework contains directory links
    such as ``Versions/3.11/Resources``. A recursive copy can fail while
    traversing those links (EISDIR); the build workspace and staging directory
    share a filesystem, so an atomic rename preserves the tree byte-for-byte.
    """
    if source.is_symlink() or not source.is_dir():
        raise BundleBuildError(f"PyInstaller output is not a real directory: {source}")
    if destination.exists() or destination.is_symlink():
        raise FileExistsError(f"refusing to overwrite staged app output: {destination}")
    try:
        os.replace(source, destination)
    except OSError as exc:
        raise BundleBuildError(
            f"could not move PyInstaller output into staging: {exc}"
        ) from exc


def _copy_assets(bundle_root: Path) -> None:
    for name in APP_ASSETS:
        source = ROOT / name
        if source.is_dir():
            _copy_tree_without_links(source, bundle_root / name)
    contract = ROOT / "evaluation" / "language_forge_acceptance_v2.json"
    if contract.is_file() and not contract.is_symlink():
        target = bundle_root / "evaluation" / contract.name
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(contract, target)


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _file_inventory(bundle_root: Path) -> list[dict[str, Any]]:
    inventory = []
    root_resolved = bundle_root.resolve()
    for path in sorted(
        bundle_root.rglob("*"),
        key=lambda item: item.relative_to(bundle_root).as_posix(),
    ):
        relative = path.relative_to(bundle_root).as_posix()
        if relative == "PORTABLE_BUILD_MANIFEST.json":
            continue
        if path.is_symlink():
            try:
                resolved = path.resolve(strict=True)
                resolved.relative_to(root_resolved)
            except (OSError, RuntimeError, ValueError) as exc:
                raise BundleBuildError(
                    f"bundle contains a broken or escaping symlink: {path}"
                ) from exc
            link_target = os.readlink(path)
            if resolved.is_dir():
                inventory.append(
                    {
                        "path": relative,
                        "entry_type": "directory_symlink",
                        "symlink_target": link_target,
                    }
                )
                continue
            if not resolved.is_file():
                raise BundleBuildError(
                    f"bundle symlink does not point to a file or directory: {path}"
                )
            content_path = resolved
        elif path.is_file():
            content_path = path
            link_target = None
        else:
            continue
        inventory.append(
            {
                "path": relative,
                "size_bytes": content_path.stat().st_size,
                "sha256": _sha256(content_path),
                **({"symlink_target": link_target} if link_target is not None else {}),
            }
        )
    return inventory


def _write_launchers(bundle_root: Path) -> None:
    native_library_variable = (
        "DYLD_LIBRARY_PATH" if _platform_name() == "macos" else "LD_LIBRARY_PATH"
    )
    sh_text = """#!/bin/sh
set -eu
SCRIPT_DIR=${0%/*}
[ "$SCRIPT_DIR" != "$0" ] || SCRIPT_DIR=.
SCRIPT_DIR=$(CDPATH= cd "$SCRIPT_DIR" && pwd)
if [ ! -x "$SCRIPT_DIR/AI_Brain" ]; then
    echo "[AI Brain] This package is not a runnable Linux/macOS build for this architecture." >&2
    echo "           Use the matching OS/architecture package; do not install Python." >&2
    exit 2
fi
if [ -L "$SCRIPT_DIR/runtime" ] || [ -L "$SCRIPT_DIR/runtime/tmp" ]; then
    echo "[AI Brain] Refusing a symlinked runtime temp path." >&2
    exit 2
fi
if [ ! -d "$SCRIPT_DIR/runtime" ] && ! /bin/mkdir "$SCRIPT_DIR/runtime"; then
    echo "[AI Brain] Cannot create the drive-local runtime directory." >&2
    exit 2
fi
if [ ! -d "$SCRIPT_DIR/runtime/tmp" ] && ! /bin/mkdir "$SCRIPT_DIR/runtime/tmp"; then
    echo "[AI Brain] Cannot create the drive-local temporary directory." >&2
    exit 2
fi
export TMPDIR="$SCRIPT_DIR/runtime/tmp"
export TEMP="$TMPDIR"
export TMP="$TMPDIR"
export PATH="$SCRIPT_DIR/runtime:$SCRIPT_DIR/runtime/lib:$SCRIPT_DIR/runtime/bin:$SCRIPT_DIR/_internal"
export @NATIVE_LIBRARY_VARIABLE@="$SCRIPT_DIR/runtime:$SCRIPT_DIR/runtime/lib:$SCRIPT_DIR/runtime/bin:$SCRIPT_DIR/_internal"
exec "$SCRIPT_DIR/AI_Brain" --host 127.0.0.1 --port 8765 "$@"
""".replace("@NATIVE_LIBRARY_VARIABLE@", native_library_variable)
    sh_path = bundle_root / "start_brain.sh"
    sh_path.write_text(sh_text, encoding="utf-8", newline="\n")
    sh_path.chmod(sh_path.stat().st_mode | 0o111)

    bat_text = r"""@echo off
setlocal
cd /d "%~dp0"
if not exist "%~dp0AI_Brain.exe" (
    echo [AI Brain] This package is not a runnable Windows build for this architecture.
    echo            Use the matching package. No Python installation is needed.
    exit /b 2
)
if not exist "%~dp0runtime\." (
    mkdir "%~dp0runtime" >nul 2>&1
    if errorlevel 1 (
        echo [AI Brain] Cannot create the drive-local runtime directory.
        exit /b 2
    )
)
if not exist "%~dp0runtime\tmp\." (
    mkdir "%~dp0runtime\tmp" >nul 2>&1
    if errorlevel 1 (
        echo [AI Brain] Cannot create the drive-local temporary directory.
        exit /b 2
    )
)
set "TEMP=%~dp0runtime\tmp"
set "TMP=%TEMP%"
if defined SystemRoot (
    set "PATH=%~dp0runtime;%~dp0runtime\lib;%~dp0runtime\bin;%~dp0_internal;%SystemRoot%\System32"
) else (
    set "PATH=%~dp0runtime;%~dp0runtime\lib;%~dp0runtime\bin;%~dp0_internal"
)
"%~dp0AI_Brain.exe" --host 127.0.0.1 --port 8765 %*
exit /b %errorlevel%
"""
    (bundle_root / "start_brain.bat").write_text(
        bat_text, encoding="utf-8", newline="\r\n"
    )


def _model_package_summary(
    model_root: Path | None, *, verify_hashes: bool = True
) -> dict[str, Any]:
    """Validate the fixed base-model contract outside the app bundle."""
    if model_root is None:
        return {
            "assets_complete": False,
            "model_files": [],
            "reason": "model_not_staged",
        }
    model_root = Path(model_root).expanduser()
    if model_root.is_symlink():
        return {
            "assets_complete": False,
            "model_files": [],
            "reason": "model_path_is_symlink",
        }
    try:
        model_root = model_root.resolve(strict=True)
        if not model_root.is_dir():
            return {
                "assets_complete": False,
                "model_files": [],
                "reason": "model_directory_unavailable",
            }
        manifest_path = model_root / MODEL_MANIFEST_NAME
        if manifest_path.is_symlink() or not manifest_path.is_file():
            return {
                "assets_complete": False,
                "model_files": [],
                "reason": "model_manifest_missing",
            }
        model = json.loads(manifest_path.read_text(encoding="utf-8"))
    except (OSError, UnicodeError, json.JSONDecodeError):
        return {
            "assets_complete": False,
            "model_files": [],
            "reason": "model_manifest_invalid",
        }
    expected_files = model.get("files") if isinstance(model, dict) else None
    if (
        not isinstance(model, dict)
        or model.get("format") != MODEL_FORMAT
        or model.get("model_id") != MODEL_ID
        or model.get("model_type") != MODEL_TYPE
        or model.get("model_class") != MODEL_CLASS
        or model.get("source_revision") != MODEL_REVISION
        or model.get("weights_file") != "model.safetensors"
        or model.get("weights_sha256") != MODEL_FILES_SHA256["model.safetensors"]
        or model.get("adapter_included") is not False
        or not isinstance(expected_files, dict)
        or not REQUIRED_MODEL_FILES.issubset(expected_files)
    ):
        return {
            "assets_complete": False,
            "model_files": [],
            "reason": "model_manifest_contract_invalid",
        }
    if any(
        not isinstance(name, str)
        or Path(name).name != name
        or not isinstance(expected_hash, str)
        or (name in MODEL_FILES_SHA256 and expected_hash != MODEL_FILES_SHA256[name])
        for name, expected_hash in expected_files.items()
    ):
        return {
            "assets_complete": False,
            "model_files": [],
            "reason": "model_manifest_hash_invalid",
        }
    if (
        expected_files.get("model.safetensors")
        != MODEL_FILES_SHA256["model.safetensors"]
    ):
        return {
            "assets_complete": False,
            "model_files": [],
            "reason": "model_weights_hash_contract_invalid",
        }
    for name, expected_hash in expected_files.items():
        path = model_root / name
        if path.is_symlink() or not path.is_file():
            return {
                "assets_complete": False,
                "model_files": [],
                "reason": f"model_file_missing:{name}",
            }
        if verify_hashes and _sha256(path) != expected_hash:
            return {
                "assets_complete": False,
                "model_files": [],
                "reason": f"model_hash_mismatch:{name}",
            }
    return {
        "assets_complete": True,
        "model_id": MODEL_ID,
        "model_type": MODEL_TYPE,
        "source_revision": MODEL_REVISION,
        "model_files": [
            f"models/{MODEL_DIR_NAME}/{name}" for name in sorted(expected_files)
        ],
        "license_notice": f"models/{MODEL_DIR_NAME}/LICENSE.txt",
        "adapter_included": False,
        "reason": None,
    }


def _write_readme(bundle_root: Path, manifest: dict[str, Any]) -> None:
    inference = manifest["local_cpu_inference"]
    if inference["assets_complete"]:
        inference_line = (
            "The pinned Qwen3-0.6B base checkpoint is verified at the shared drive root. "
            "The native app loaded it and observed a nonempty response in-process; "
            "no model server, model subprocess, or network endpoint was used. "
            f"Semantic correctness was not evaluated. Inference smoke: {inference['inference_verified']}."
        )
    else:
        inference_line = (
            "No pinned model package was supplied to this build. This is a UI-only "
            "development package and does not meet the offline local-inference release contract."
        )
    text = f"""# AI Brain native app component

This OS/architecture-specific PyInstaller onedir app carries Python, CPU PyTorch,
and Transformers. The target computer does not install Python, Java, packages, or
a model server. Model generation executes inside the AI Brain app process.

Place this directory at `apps/<platform-tag>/AI_Brain` on the external drive.
Launch the whole drive with its root `start_windows.bat` or
`start_mac_linux.sh`; those launchers select this native app and use the shared
`models/`, `state/`, `vault/`, and `runtime/` directories at the drive root.

## Local model status

{inference_line}

`PORTABLE_BUILD_MANIFEST.json` records the native build target, app hashes, model
identity, and actual smoke-test evidence. The experimental failed LoRA adapter is
not included. A nonempty response proves execution, not answer quality.

Ghidra and its native decompiler are packaged separately under the drive-level
`runtime/ghidra/<platform-tag>` directory.
"""
    (bundle_root / "README_PORTABLE.txt").write_text(text, encoding="utf-8")


def _write_manifest(
    bundle_root: Path,
    *,
    model_summary: dict[str, Any] | None = None,
    smoke_test_passed: bool,
    model_inference_test_passed: bool = False,
) -> dict[str, Any]:
    model = model_summary or _model_package_summary(None)
    warnings = []
    if not model.get("assets_complete"):
        warnings.append("pinned Qwen3 base-model package is not supplied")
    if model.get("assets_complete") and not model_inference_test_passed:
        warnings.append(
            "model assets are present but no real in-process response was observed"
        )
    if model_inference_test_passed and not model.get("assets_complete"):
        raise BundleBuildError(
            "model inference cannot be verified without a complete pinned model"
        )

    inference_verified = bool(
        model_inference_test_passed and model.get("assets_complete")
    )
    manifest: dict[str, Any] = {
        "schema": 3,
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "package": "AI Brain Portable App",
        "package_mode": "PyInstaller onedir",
        "target": {
            "os": _platform_name(),
            "architecture": _machine_name(),
            "python_version_at_build": platform.python_version(),
        },
        "build_tool": {"name": "PyInstaller", "version": PYINSTALLER_VERSION},
        "host_python_required_for_core_ui": False,
        "host_package_install_required_for_core_ui": False,
        "external_network_required_for_core_ui": False,
        "optional_external_integrations_bundled": False,
        "user_data_included": False,
        "shared_data_root": "external-drive root",
        "runtime_temp_location": "drive-root/runtime/tmp",
        "local_cpu_inference": {
            "execution_mode": "in_process",
            "implementation": "Transformers + PyTorch CPU",
            "implementation_versions": INFERENCE_DEPENDENCIES,
            "separate_model_server_required": False,
            "model_subprocess_required": False,
            "network_required": False,
            "model_id": model.get("model_id"),
            "source_revision": model.get("source_revision"),
            "model_files": model.get("model_files", []),
            "license_notice": model.get("license_notice"),
            "assets_complete": bool(model.get("assets_complete")),
            "model_request_sent": inference_verified,
            "inference_verified": inference_verified,
            "verification_scope": (
                "The frozen app loaded the pinned shared-drive model and returned a nonempty "
                "/api/chat response in-process; semantic correctness was not evaluated."
                if inference_verified
                else "No real model response was observed by this build."
            ),
            "semantic_correctness_verified": False,
        },
        "smoke_test_passed": smoke_test_passed,
        "limitations": [
            "Requires a matching OS/architecture and normal system libraries.",
            "The generic base model is not certified as an AI Brain specialist; the failed LoRA adapter is excluded.",
            "A nonempty response proves execution only, not semantic correctness.",
            "The local model license is recorded, not legally evaluated.",
        ],
        "warnings": warnings,
    }
    manifest["files"] = _file_inventory(bundle_root)
    manifest_path = bundle_root / "PORTABLE_BUILD_MANIFEST.json"
    manifest_path.write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    return manifest


def build_bundle(
    output: str | os.PathLike[str],
    *,
    model_source: str | os.PathLike[str] | None = None,
    allow_memory_only: bool = False,
    smoke_test: bool = True,
) -> Path:
    """Build atomically to a new output directory on the current platform."""
    if sys.version_info < (3, 10):
        raise BundleBuildError("the build host Python must be 3.10 or newer")
    if not SPEC.is_file():
        raise BundleBuildError(f"PyInstaller spec is missing: {SPEC}")

    requested_output = Path(output).expanduser()
    if requested_output.name in {"", ".", ".."}:
        raise BundleBuildError("output must name a new directory")
    output_path = requested_output.parent.resolve() / requested_output.name
    if output_path.exists() or output_path.is_symlink():
        raise FileExistsError(f"refusing to overwrite existing output: {output_path}")
    if output_path == ROOT or ROOT in output_path.parents:
        raise BundleBuildError("output must be outside the AI Brain source directory")
    output_path.parent.mkdir(parents=True, exist_ok=True)

    model_root = (
        Path(model_source).expanduser().resolve(strict=True)
        if model_source is not None
        else None
    )
    model_summary = _model_package_summary(model_root, verify_hashes=True)
    if model_root is not None and not model_summary["assets_complete"]:
        raise BundleBuildError(
            "supplied model package failed the pinned manifest/hash contract: "
            + str(model_summary.get("reason") or "invalid_model")
        )
    if model_root is None and not allow_memory_only:
        raise BundleBuildError(
            "a verified pinned Qwen3 base model is required for a release build; "
            "use --allow-memory-only only for UI development tests"
        )

    try:
        import PyInstaller  # noqa: PLC0415
    except ImportError as exc:
        raise BundleBuildError(
            "PyInstaller is a build-time tool only; install it with "
            "python -m pip install -r requirements-build.txt"
        ) from exc
    detected_version = getattr(PyInstaller, "__version__", "unknown")
    if detected_version != PYINSTALLER_VERSION:
        raise BundleBuildError(
            f"build requires PyInstaller {PYINSTALLER_VERSION}; found {detected_version}"
        )
    mismatched_inference = []
    for distribution, expected in INFERENCE_DEPENDENCIES.items():
        try:
            actual = importlib.metadata.version(distribution)
        except importlib.metadata.PackageNotFoundError:
            actual = "missing"
        if actual != expected:
            mismatched_inference.append(
                f"{distribution}={actual} (requires {expected})"
            )
    if mismatched_inference:
        raise BundleBuildError(
            "in-process inference dependencies do not match the portable lock: "
            + "; ".join(mismatched_inference)
            + "; install requirements-build.txt before freezing"
        )

    output_name = output_path.name
    smoke_passed = False
    with tempfile.TemporaryDirectory(
        prefix=".ai-brain-build-", dir=str(output_path.parent)
    ) as temp_name:
        work_root = Path(temp_name)
        dist_path = work_root / "dist"
        work_path = work_root / "work"
        payload_root = work_root / output_name
        command = [
            sys.executable,
            "-m",
            "PyInstaller",
            "--noconfirm",
            "--clean",
            "--distpath",
            str(dist_path),
            "--workpath",
            str(work_path),
            str(SPEC),
        ]
        result = subprocess.run(
            command,
            cwd=ROOT,
            capture_output=True,
            text=True,
            check=False,
        )
        if result.returncode != 0:
            output_text = (result.stdout + "\n" + result.stderr).strip()
            if "Python shared library" in output_text:
                detail = (
                    "PyInstaller cannot freeze this build interpreter because its shared "
                    "Python library is absent. Use a shared-library-enabled build "
                    "interpreter from the platform matrix; do not install anything on "
                    "the destination host."
                )
            else:
                detail = output_text[-6000:] or "PyInstaller returned a non-zero status"
            raise BundleBuildError(f"PyInstaller build failed: {detail}")

        dist_app = dist_path / APP_NAME
        executable = dist_app / (APP_NAME + ".exe" if os.name == "nt" else APP_NAME)
        if not dist_app.is_dir() or not executable.is_file():
            raise BundleBuildError(f"PyInstaller output is incomplete: {dist_app}")
        _stage_pyinstaller_output(dist_app, payload_root)
        _copy_assets(payload_root)
        (payload_root / "runtime" / "tmp").mkdir(parents=True, exist_ok=True)
        # Keep models and user state out of each OS app. The frozen executable
        # is smoke-tested against the same shared-data root used by the drive.
        _write_launchers(payload_root)
        model_inference_test_passed = False

        if smoke_test:
            smoke_command = [
                sys.executable,
                str(ROOT / "tools" / "test_frozen_bundle.py"),
                "--bundle",
                str(payload_root),
            ]
            if model_summary["assets_complete"]:
                smoke_command.extend(
                    ["--model-inference", "--model-source", str(model_root)]
                )
            try:
                smoke = subprocess.run(
                    smoke_command,
                    cwd=ROOT,
                    capture_output=True,
                    text=True,
                    timeout=1800 if model_summary["assets_complete"] else 240,
                    check=False,
                )
            except subprocess.TimeoutExpired as exc:
                raise BundleBuildError(
                    "frozen app/model smoke test exceeded its time limit"
                ) from exc
            if smoke.returncode != 0:
                output_text = (smoke.stdout + "\n" + smoke.stderr).strip()
                raise BundleBuildError(
                    "frozen app smoke test failed: "
                    + (output_text[-6000:] or "no diagnostic output")
                )
            smoke_passed = True
            try:
                receipt = json.loads(smoke.stdout)
            except json.JSONDecodeError as exc:
                raise BundleBuildError(
                    "frozen app smoke test returned invalid JSON"
                ) from exc
            model_inference_test_passed = bool(receipt.get("model_inference_verified"))
            if model_summary["assets_complete"] and not model_inference_test_passed:
                raise BundleBuildError(
                    "the model files were staged, but the frozen app did not produce "
                    "a verified nonempty in-process response"
                )

        manifest = _write_manifest(
            payload_root,
            model_summary=model_summary,
            smoke_test_passed=smoke_passed,
            model_inference_test_passed=model_inference_test_passed,
        )
        _write_readme(payload_root, manifest)
        # The manifest is excluded from its own hash inventory, avoiding a
        # self-referential checksum. Include the README written just above.
        manifest["files"] = _file_inventory(payload_root)
        (payload_root / "PORTABLE_BUILD_MANIFEST.json").write_text(
            json.dumps(manifest, ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
        )
        os.replace(payload_root, output_path)

    return output_path


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output",
        required=True,
        type=Path,
        help="new native app directory; existing paths are never overwritten",
    )
    parser.add_argument(
        "--model-source",
        type=Path,
        help="direct path to the pinned models/brain_model directory; it is used for a real frozen inference smoke test but is not copied into the app",
    )
    parser.add_argument(
        "--allow-memory-only",
        action="store_true",
        help="development-only UI package; not eligible for offline model release",
    )
    parser.add_argument(
        "--skip-smoke-test",
        action="store_true",
        help="build without launching the app; manifest records that neither UI nor inference was smoke-tested",
    )
    args = parser.parse_args(argv)
    try:
        destination = build_bundle(
            args.output,
            model_source=args.model_source,
            allow_memory_only=args.allow_memory_only,
            smoke_test=not args.skip_smoke_test,
        )
    except (
        BundleBuildError,
        FileExistsError,
        OSError,
        subprocess.TimeoutExpired,
    ) as exc:
        print(f"[AI Brain] Portable package build failed: {exc}", file=sys.stderr)
        return 2
    print(f"[AI Brain] Portable package created: {destination}")
    print(f"[AI Brain] Target: {_platform_name()}/{_machine_name()}")
    print(
        "[AI Brain] The folder includes Python; the destination host needs no Python installation."
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
