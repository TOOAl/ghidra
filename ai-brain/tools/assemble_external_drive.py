#!/usr/bin/env python3
"""Assemble and verify the multi-OS AI Brain external-drive layout.

Native apps and Ghidra runtimes must already have been built and smoke-tested on
their target OS/CPU. This tool does not cross-compile, install packages, boot an
OS, or write to a drive unless an explicit new ``--output`` path is supplied.

Example (run on a machine where the external drive is mounted):

  python tools/assemble_external_drive.py \
    --app windows-x86_64=/path/to/windows-app \
    --app macos-arm64=/path/to/macos-app \
    --app linux-x86_64=/path/to/linux-app \
    --ghidra windows-x86_64=/path/to/windows-ghidra \
    --ghidra macos-arm64=/path/to/macos-ghidra \
    --ghidra linux-x86_64=/path/to/linux-ghidra \
    --shared-data /path/to/ai-brain-data \
    --output /Volumes/AI_BRAIN/AI_Brain_Portable

The output path must be new. Shared-data directories are copied with hidden
entries and in-scope symlinks preserved. The known failed experimental LoRA
folder is deliberately excluded; the pinned Qwen3 base model is mandatory.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import stat
import sys
import tarfile
import tempfile
from datetime import datetime, timezone
from pathlib import Path, PurePosixPath, PureWindowsPath
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
from brain_engine.model_contract import (  # noqa: E402
    MANIFEST_NAME as MODEL_MANIFEST_NAME,
)
from brain_engine.model_contract import (  # noqa: E402
    MODEL_FILES_SHA256,
    MODEL_ID,
    MODEL_REVISION,
)
from tools.build_frozen_app import (  # noqa: E402
    INFERENCE_DEPENDENCIES,
    _model_package_summary,
)

APP_TARGETS = {
    "windows-x86_64": {
        "os": "windows",
        "architecture": "x86_64",
        "executable": "AI_Brain.exe",
    },
    "macos-x86_64": {"os": "macos", "architecture": "x86_64", "executable": "AI_Brain"},
    "macos-arm64": {"os": "macos", "architecture": "arm64", "executable": "AI_Brain"},
    "linux-x86_64": {"os": "linux", "architecture": "x86_64", "executable": "AI_Brain"},
    "linux-arm64": {"os": "linux", "architecture": "arm64", "executable": "AI_Brain"},
}
DATA_DIRECTORIES = (
    "state",
    "models",
    "vault",
    "data",
    "brain_knowledge",
    "brain_snapshots",
    "skills",
    "specimens",
    "config",
    "evaluation",
    "research/alternative_datasets",
)
SKIP_MODEL_DIRECTORY = "models/brain_specialist"
EXFAT_STORAGE_LAYOUT = "exfat-local-cache-v1"
RESERVED_ROOT_NAMES = {
    "apps",
    "runtime",
    "native_payloads",
    "start_windows.bat",
    "start_mac_linux.sh",
    "start_brain.bat",
    "start_brain.sh",
    "README_EXTERNAL_DRIVE.txt",
    "PORTABLE_BEGINNER_GUIDE.md",
    "EXTERNAL_DRIVE_MANIFEST.json",
}


class DriveAssemblyError(RuntimeError):
    """The multi-platform external-drive package is incomplete or unsafe."""


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for block in iter(lambda: source.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def _read_json(path: Path, label: str) -> dict[str, Any]:
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, UnicodeError, json.JSONDecodeError) as exc:
        raise DriveAssemblyError(f"{label} is missing or invalid: {path}") from exc
    if not isinstance(value, dict):
        raise DriveAssemblyError(f"{label} must be a JSON object: {path}")
    return value


def _safe_relative(raw: Any, label: str) -> PurePosixPath:
    if not isinstance(raw, str) or not raw or "\\" in raw or "\x00" in raw:
        raise DriveAssemblyError(f"invalid {label} path: {raw!r}")
    path = PurePosixPath(raw)
    win = PureWindowsPath(raw)
    if (
        path.is_absolute()
        or win.is_absolute()
        or win.drive
        or ".." in path.parts
        or any(":" in part for part in path.parts)
    ):
        raise DriveAssemblyError(f"unsafe {label} path: {raw!r}")
    return path


def _tree_entries(root: Path, *, exclude: set[str] | None = None) -> dict[str, Path]:
    """List files and links without traversing symlinked directories."""
    excluded = exclude or set()
    entries: dict[str, Path] = {}
    for current, directory_names, filenames in os.walk(root, followlinks=False):
        current_path = Path(current)
        for name in list(directory_names):
            item = current_path / name
            relative = item.relative_to(root).as_posix()
            if relative in excluded:
                directory_names.remove(name)
                continue
            if item.is_symlink():
                entries[relative] = item
                directory_names.remove(name)
        for name in filenames:
            item = current_path / name
            relative = item.relative_to(root).as_posix()
            if relative not in excluded:
                entries[relative] = item
    return entries


def _verify_inventory(
    root: Path,
    files: Any,
    *,
    manifest_name: str,
    size_keys: tuple[str, ...],
    require_exact_tree: bool = True,
) -> None:
    if not isinstance(files, list):
        raise DriveAssemblyError(f"file inventory is missing in {root / manifest_name}")
    expected: dict[str, dict[str, Any]] = {}
    for entry in files:
        if not isinstance(entry, dict):
            raise DriveAssemblyError("file inventory entries must be objects")
        relative = _safe_relative(entry.get("path"), "inventory")
        key = relative.as_posix()
        if key == manifest_name or key in expected:
            raise DriveAssemblyError(
                f"duplicate/self-referential inventory path: {key}"
            )
        expected[key] = entry

    for key, entry in expected.items():
        path = root.joinpath(*PurePosixPath(key).parts)
        try:
            info = path.lstat()
        except OSError as exc:
            raise DriveAssemblyError(f"inventory file is missing: {key}") from exc
        if stat.S_ISLNK(info.st_mode):
            link_target = os.readlink(path)
            if entry.get("symlink_target") != link_target:
                raise DriveAssemblyError(f"symlink target changed: {key}")
            try:
                resolved_root = root.resolve(strict=True)
                resolved = path.resolve(strict=True)
                resolved.relative_to(resolved_root)
            except (OSError, RuntimeError, ValueError) as exc:
                raise DriveAssemblyError(f"broken or escaping symlink: {key}") from exc
            entry_type = entry.get("entry_type")
            if resolved.is_dir():
                if entry_type != "directory_symlink":
                    raise DriveAssemblyError(
                        f"directory symlink is not declared in inventory: {key}"
                    )
                if any(name in entry for name in size_keys) or "sha256" in entry:
                    raise DriveAssemblyError(
                        f"directory symlink must not claim file content hashes: {key}"
                    )
                continue
            if not resolved.is_file() or entry_type is not None:
                raise DriveAssemblyError(
                    f"inventory symlink does not point to a regular file: {key}"
                )
            content = resolved
        elif stat.S_ISREG(info.st_mode):
            if "symlink_target" in entry or "entry_type" in entry:
                raise DriveAssemblyError(
                    f"expected a symlink but found a regular file: {key}"
                )
            content = path
        else:
            raise DriveAssemblyError(f"unsupported special file in package: {key}")

        expected_size = next(
            (entry.get(name) for name in size_keys if name in entry), None
        )
        actual_size = content.stat().st_size
        if type(expected_size) is not int or actual_size != expected_size:
            raise DriveAssemblyError(
                f"file size mismatch for {key}: expected {expected_size}, "
                f"found {actual_size}"
            )
        expected_hash = entry.get("sha256")
        if not isinstance(expected_hash, str) or _sha256(content) != expected_hash:
            raise DriveAssemblyError(f"SHA-256 mismatch: {key}")

    if require_exact_tree:
        actual = _tree_entries(root, exclude={manifest_name})
        extras = sorted(set(actual) - set(expected))
        missing = sorted(set(expected) - set(actual))
        if extras or missing:
            details = []
            if extras:
                details.append("unlisted=" + ", ".join(extras[:5]))
            if missing:
                details.append("missing=" + ", ".join(missing[:5]))
            raise DriveAssemblyError(
                "file inventory does not match tree: " + "; ".join(details)
            )


def _verify_app(app_dir: Path, target: str) -> dict[str, Any]:
    if target not in APP_TARGETS:
        raise DriveAssemblyError(f"unsupported app target: {target}")
    app_dir = app_dir.expanduser().resolve(strict=True)
    if not app_dir.is_dir():
        raise DriveAssemblyError(f"app package is not a directory: {app_dir}")
    manifest_path = app_dir / "PORTABLE_BUILD_MANIFEST.json"
    manifest = _read_json(manifest_path, "native app manifest")
    if (
        manifest.get("schema") != 3
        or manifest.get("package") != "AI Brain Portable App"
        or manifest.get("package_mode") != "PyInstaller onedir"
        or manifest.get("target", {}).get("os") != APP_TARGETS[target]["os"]
        or manifest.get("target", {}).get("architecture")
        != APP_TARGETS[target]["architecture"]
        or manifest.get("smoke_test_passed") is not True
    ):
        raise DriveAssemblyError(
            f"native app manifest does not match tested target {target}"
        )
    inference = manifest.get("local_cpu_inference")
    if (
        not isinstance(inference, dict)
        or inference.get("execution_mode") != "in_process"
        or inference.get("model_id") != MODEL_ID
        or inference.get("source_revision") != MODEL_REVISION
        or inference.get("assets_complete") is not True
        or inference.get("inference_verified") is not True
        or inference.get("separate_model_server_required") is not False
        or inference.get("model_subprocess_required") is not False
        or inference.get("network_required") is not False
        or inference.get("semantic_correctness_verified") is not False
        or inference.get("implementation_versions") != INFERENCE_DEPENDENCIES
    ):
        raise DriveAssemblyError(
            f"native app {target} lacks a verified in-process Qwen3 response receipt"
        )
    executable = app_dir / APP_TARGETS[target]["executable"]
    if executable.is_symlink() or not executable.is_file():
        raise DriveAssemblyError(
            f"native executable is missing or symlinked: {executable}"
        )
    if target.startswith(("macos-", "linux-")) and not os.access(executable, os.X_OK):
        raise DriveAssemblyError(
            f"native executable lost its execute bit: {executable}"
        )
    launcher_name = (
        "start_brain.bat" if target.startswith("windows-") else "start_brain.sh"
    )
    launcher = app_dir / launcher_name
    if launcher.is_symlink() or not launcher.is_file():
        raise DriveAssemblyError(
            f"native app platform launcher is missing or symlinked: {launcher}"
        )
    expected_model_files = set(inference.get("model_files", []))
    if not expected_model_files or any(
        not isinstance(item, str) or not item.startswith("models/brain_model/")
        for item in expected_model_files
    ):
        raise DriveAssemblyError(
            f"native app {target} does not name the shared base-model files"
        )
    _verify_inventory(
        app_dir,
        manifest.get("files"),
        manifest_name="PORTABLE_BUILD_MANIFEST.json",
        size_keys=("size_bytes",),
    )
    return manifest


def _verify_ghidra(runtime_dir: Path, target: str) -> dict[str, Any]:
    runtime_dir = runtime_dir.expanduser().resolve(strict=True)
    if not runtime_dir.is_dir():
        raise DriveAssemblyError(f"Ghidra runtime is not a directory: {runtime_dir}")
    manifest_path = runtime_dir / "GHIDRA_RUNTIME_MANIFEST.json"
    manifest = _read_json(manifest_path, "Ghidra runtime manifest")
    smoke = manifest.get("smoke_test")
    if (
        manifest.get("kind") != "offline-ghidra-runtime"
        or manifest.get("target") != target
        or manifest.get("host_python_required_at_runtime") is not False
        or manifest.get("host_java_required_at_runtime") is not False
        or not isinstance(smoke, dict)
        or smoke.get("ok") is not True
    ):
        raise DriveAssemblyError(
            f"Ghidra runtime {target} was not natively smoke-tested"
        )
    for relative_key in ("native_decompiler", "headless_launcher", "worker_executable"):
        relative = _safe_relative(manifest.get(relative_key), "Ghidra runtime")
        path = runtime_dir.joinpath(*relative.parts)
        if not path.is_file() or path.is_symlink():
            raise DriveAssemblyError(
                f"Ghidra runtime is missing {relative_key}: {path}"
            )
        if not target.startswith("windows-") and not os.access(path, os.X_OK):
            raise DriveAssemblyError(
                f"Ghidra runtime executable lost its execute bit: {path}"
            )
    _verify_inventory(
        runtime_dir,
        manifest.get("files"),
        manifest_name="GHIDRA_RUNTIME_MANIFEST.json",
        size_keys=("bytes",),
    )
    return manifest


def _assert_safe_symlink(path: Path, source_root: Path) -> None:
    target_text = os.readlink(path)
    target = Path(target_text)
    if (
        target.is_absolute()
        or PureWindowsPath(target_text).is_absolute()
        or PureWindowsPath(target_text).drive
    ):
        raise DriveAssemblyError(
            f"absolute symlink is not portable: {path.relative_to(source_root)}"
        )
    try:
        resolved = (path.parent / target).resolve(strict=True)
        resolved.relative_to(source_root.resolve(strict=True))
    except (OSError, ValueError) as exc:
        raise DriveAssemblyError(
            f"broken or out-of-scope symlink: {path.relative_to(source_root)}"
        ) from exc


def _copy_entry(
    source: Path,
    destination: Path,
    *,
    source_root: Path,
    skipped: list[str],
    skip_model_adapter: bool = False,
    skip_model_base: bool = False,
) -> None:
    relative = source.relative_to(source_root).as_posix()
    if skip_model_base and relative == "models/brain_model":
        if source.is_symlink() or (source.exists() and not source.is_dir()):
            raise DriveAssemblyError(
                "shared-data models/brain_model must be a real directory "
                "before it can be replaced"
            )
        if source.exists():
            skipped.append(relative)
        return
    if skip_model_adapter and relative == SKIP_MODEL_DIRECTORY:
        skipped.append(relative)
        return
    if source.is_symlink():
        _assert_safe_symlink(source, source_root)
        destination.parent.mkdir(parents=True, exist_ok=True)
        try:
            destination.symlink_to(
                os.readlink(source), target_is_directory=source.resolve().is_dir()
            )
        except (OSError, NotImplementedError) as exc:
            raise DriveAssemblyError(
                f"destination filesystem cannot preserve required symlink: {relative}"
            ) from exc
        return
    try:
        info = source.lstat()
    except OSError as exc:
        raise DriveAssemblyError(f"cannot inspect shared data: {source}") from exc
    if stat.S_ISDIR(info.st_mode):
        destination.mkdir(parents=True, exist_ok=True)
        for child in sorted(source.iterdir(), key=lambda item: item.name.casefold()):
            child_relative = child.relative_to(source_root).as_posix()
            if skip_model_adapter and child_relative == SKIP_MODEL_DIRECTORY:
                skipped.append(child_relative)
                continue
            _copy_entry(
                child,
                destination / child.name,
                source_root=source_root,
                skipped=skipped,
                skip_model_adapter=skip_model_adapter,
                skip_model_base=skip_model_base,
            )
        try:
            shutil.copystat(source, destination, follow_symlinks=False)
        except OSError:
            pass
        return
    if not stat.S_ISREG(info.st_mode):
        raise DriveAssemblyError(f"unsupported special file in shared data: {relative}")
    destination.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(source, destination, follow_symlinks=False)


def _copy_shared_data(
    source_root: Path,
    destination_root: Path,
    *,
    include_git: bool,
    skip_model_base: bool = False,
) -> list[str]:
    source_root = source_root.expanduser().resolve(strict=True)
    if not source_root.is_dir():
        raise DriveAssemblyError(
            f"shared-data source is not a directory: {source_root}"
        )
    skipped: list[str] = []
    model_base = source_root / "models" / "brain_model"
    if skip_model_base and model_base.is_symlink():
        raise DriveAssemblyError("shared-data models/brain_model must not be a symlink")
    for name in DATA_DIRECTORIES:
        source = source_root.joinpath(*PurePosixPath(name).parts)
        if not source.exists() and not source.is_symlink():
            continue
        if name == "models" and source.is_symlink():
            raise DriveAssemblyError(
                "models/ must be a real directory so the model stays on-drive"
            )
        _copy_entry(
            source,
            destination_root / name,
            source_root=source_root,
            skipped=skipped,
            skip_model_adapter=(name == "models"),
            skip_model_base=skip_model_base,
        )
    if include_git:
        git_source = source_root / ".git"
        if git_source.exists() or git_source.is_symlink():
            if ".git" in RESERVED_ROOT_NAMES:
                raise DriveAssemblyError("reserved .git name collision")
            _copy_entry(
                git_source,
                destination_root / ".git",
                source_root=source_root,
                skipped=skipped,
            )
    return sorted(set(skipped))


def _copy_pinned_model(source_root: Path, destination_root: Path) -> None:
    """Copy only the validated model payload, excluding unrelated model files."""
    if source_root.is_symlink():
        raise DriveAssemblyError(
            f"pinned model source must not be a symlink: {source_root}"
        )
    try:
        source_root = source_root.expanduser().resolve(strict=True)
    except OSError as exc:
        raise DriveAssemblyError(
            f"pinned model source is missing: {source_root}"
        ) from exc
    summary = _model_package_summary(source_root, verify_hashes=True)
    if not summary["assets_complete"]:
        raise DriveAssemblyError(
            "pinned model source failed identity/hash validation: "
            + str(summary.get("reason"))
        )
    try:
        manifest = _read_json(
            source_root / MODEL_MANIFEST_NAME, "pinned model manifest"
        )
    except DriveAssemblyError:
        raise
    model_files = manifest.get("files")
    if not isinstance(model_files, dict) or set(model_files) != set(MODEL_FILES_SHA256):
        raise DriveAssemblyError(
            "pinned model manifest has an unexpected file inventory"
        )

    destination_root.mkdir(parents=True, exist_ok=False)
    for name in sorted(model_files):
        source = source_root / name
        if source.is_symlink() or not source.is_file():
            raise DriveAssemblyError(
                f"pinned model file is missing or unsafe: {source}"
            )
        target = destination_root / name
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(source, target)
    shutil.copy2(
        source_root / MODEL_MANIFEST_NAME, destination_root / MODEL_MANIFEST_NAME
    )


def _verify_model_at_drive_root(root: Path, expected_files: set[str]) -> None:
    model_root = root / "models" / "brain_model"
    summary = _model_package_summary(model_root, verify_hashes=True)
    if not summary["assets_complete"]:
        raise DriveAssemblyError(
            "shared model copy failed the pinned identity/hash contract: "
            + str(summary.get("reason"))
        )
    actual = set(summary.get("model_files", []))
    if actual != expected_files:
        raise DriveAssemblyError(
            "shared model file set differs from the app smoke-test receipts"
        )


def _write_root_launchers(source_root: Path, package_root: Path) -> None:
    for name in (
        "start_windows.bat",
        "start_mac_linux.sh",
        "start_brain.bat",
        "start_brain.sh",
    ):
        source = source_root / name
        if not source.is_file() or source.is_symlink():
            raise DriveAssemblyError(
                f"drive-level launcher is missing or unsafe: {source}"
            )
        shutil.copy2(source, package_root / name)


def _write_readme(
    package_root: Path,
    apps: list[str],
    runtimes: list[str],
    *,
    include_git: bool,
    exfat_compatible: bool = False,
) -> None:
    app_lines = "\n".join(f"- `{tag}`" for tag in apps)
    runtime_lines = "\n".join(f"- `{tag}`" for tag in runtimes)
    git_line = (
        "The shared-data source's top-level `.git/` directory was copied by "
        "explicit request."
        if include_git
        else (
            "The shared-data source's top-level `.git/` is omitted; `.git/` "
            "directories inside selected data folders are preserved."
        )
    )
    if exfat_compatible:
        start_text = (
            "- Windows x64 runs directly from this drive: double-click "
            "`start_windows.bat`.\n"
            "- macOS/Linux: run `sh ./start_mac_linux.sh`. The launcher checks "
            "and unpacks that OS's native app/runtime into a local user cache."
        )
        link_text = (
            "The visible drive tree contains no symlinks. macOS/Linux native "
            "apps and Ghidra runtimes are preserved inside per-target tar.gz "
            "payloads under `native_payloads/`; their symlinks and executable "
            "bits are restored in the local cache when launched. Shared-data "
            "symlinks are not supported in this exFAT layout."
        )
        filesystem_text = (
            "The external drive can use exFAT. Windows runs directly from it. "
            "macOS/Linux need writable local cache space and the host `tar` "
            "plus `sha256sum` or `shasum`; those launchers extract native "
            "binaries to the user's cache while models and shared data remain "
            "on the external drive. Do not delete the cache while the app is "
            "running."
        )
    else:
        start_text = (
            "- Windows x64: double-click `start_windows.bat`.\n"
            "- macOS/Linux: run `sh ./start_mac_linux.sh` from this drive's root."
        )
        link_text = (
            "Hidden entries under the selected shared-data directories are "
            "preserved. Relative symlinks are retained only when they resolve "
            "within the shared-data source; an unsupported or broken link "
            "aborts the copy instead of silently dereferencing it."
        )
        filesystem_text = (
            "Keep the drive writable and use a filesystem that permits the "
            "required executable permissions and symlinks; if a POSIX "
            "executable bit is lost, the launcher reports that instead of "
            "falling back to a host Python."
        )
    text = f"""# AI Brain multi-OS external-drive package

This directory is an application/data drive, not boot media. It does not install
or start an operating system. The same `models/`, memories, vault, and user data
are shared by native apps built for:

{app_lines}

Ghidra's native decompiler and standalone worker are included for:

{runtime_lines}

## Start

{start_text}

No host Python, Java, pip, Ollama, llama-server, or hosted inference service is
required by these frozen apps. Inference uses the pinned Qwen3-0.6B base model
inside the AI Brain process, from the shared `models/brain_model` directory.
The failed experimental LoRA is not shipped. A smoke test proved a nonempty
local response on each packaged target; it did not certify semantic correctness.

## Shared data and transfer scope

{link_text}
{git_line}
The known failed adapter folder `models/brain_specialist/` is excluded. The
external-drive manifest records SHA-256 hashes and the copy-time verification.

## Requirements and limitations

Run only the app matching the host OS/CPU. {filesystem_text} A compatible OS
system runtime and sufficient free RAM on the actual PC are still required.
Memory checks happen on that PC before model load. macOS may apply Gatekeeper
checks to unsigned locally built binaries. No Windows/macOS physical-device test
or physical-drive copy is implied by this file.
"""
    (package_root / "README_EXTERNAL_DRIVE.txt").write_text(text, encoding="utf-8")
    guide_source = ROOT / "PORTABLE_BEGINNER_GUIDE.md"
    if not guide_source.is_file() or guide_source.is_symlink():
        raise DriveAssemblyError(
            f"Korean beginner guide is missing or unsafe: {guide_source}"
        )
    shutil.copy2(guide_source, package_root / guide_source.name)


def _pack_exfat_native_payloads(
    root: Path, targets: list[str]
) -> dict[str, dict[str, Any]]:
    """Move POSIX bundles into verified tar archives for exFAT storage.

    exFAT cannot represent POSIX symlinks or executable mode bits. The native
    macOS/Linux trees therefore remain intact inside ordinary archive files on
    the external drive and are unpacked to the host's native cache at launch.
    """
    posix_targets = [
        target for target in sorted(targets) if not target.startswith("windows-")
    ]
    if not posix_targets:
        return {}

    payload_root = root / "native_payloads"
    payload_root.mkdir(parents=True, exist_ok=False)
    payloads: dict[str, dict[str, Any]] = {}
    for target in posix_targets:
        app_root = root / "apps" / target / "AI_Brain"
        runtime_root = root / "runtime" / "ghidra" / target
        if (
            not app_root.is_dir()
            or app_root.is_symlink()
            or not runtime_root.is_dir()
            or runtime_root.is_symlink()
        ):
            raise DriveAssemblyError(
                f"cannot create exFAT native archive for incomplete target {target}"
            )
        archive_path = payload_root / f"{target}.tar.gz"
        with tarfile.open(
            archive_path, mode="w:gz", compresslevel=1, format=tarfile.PAX_FORMAT
        ) as archive:
            archive.add(app_root, arcname=f"apps/{target}/AI_Brain", recursive=True)
            archive.add(
                runtime_root,
                arcname=f"runtime/ghidra/{target}",
                recursive=True,
            )
        _verify_native_payload_archive(archive_path, root, target)
        digest = _sha256(archive_path)
        sidecar_path = Path(str(archive_path) + ".sha256")
        sidecar_path.write_text(
            f"{digest}  {archive_path.name}\n", encoding="ascii"
        )
        payloads[target] = {
            "archive": archive_path.relative_to(root).as_posix(),
            "sha256_file": sidecar_path.relative_to(root).as_posix(),
            "bytes": archive_path.stat().st_size,
            "sha256": digest,
        }
        shutil.rmtree(app_root)
        shutil.rmtree(runtime_root)
        for parent in (app_root.parent, runtime_root.parent):
            try:
                parent.rmdir()
            except OSError:
                pass

    remaining_links = sorted(
        relative
        for relative, path in _tree_entries(root).items()
        if path.is_symlink()
    )
    if remaining_links:
        raise DriveAssemblyError(
            "exFAT package cannot contain symlinks outside its native archives: "
            + ", ".join(remaining_links[:5])
        )
    return payloads


def _verify_native_payload_archive(
    archive_path: Path, source_root: Path, target: str
) -> None:
    """Prove a native archive faithfully preserves its verified source trees."""
    expected_roots = {
        f"apps/{target}/AI_Brain": source_root / "apps" / target / "AI_Brain",
        f"runtime/ghidra/{target}": source_root / "runtime" / "ghidra" / target,
    }
    expected_files: dict[str, Path] = {}
    expected_directories: set[str] = set()
    for archive_root, tree_root in expected_roots.items():
        expected_directories.add(archive_root)
        for relative, path in _tree_entries(tree_root).items():
            expected_files[f"{archive_root}/{relative}"] = path
        for current, directory_names, _filenames in os.walk(
            tree_root, followlinks=False
        ):
            current_path = Path(current)
            for name in directory_names:
                directory = current_path / name
                if directory.is_symlink():
                    continue
                relative = directory.relative_to(tree_root).as_posix()
                expected_directories.add(f"{archive_root}/{relative}")

    seen_directories: set[str] = set()
    seen_files: set[str] = set()
    seen_members: set[str] = set()
    try:
        with tarfile.open(archive_path, mode="r:gz") as archive:
            for member in archive:
                raw_name = member.name.rstrip("/") if member.isdir() else member.name
                relative = _safe_relative(raw_name, "native payload archive")
                name = relative.as_posix()
                if name != raw_name or name in seen_members:
                    raise DriveAssemblyError(
                        f"duplicate or non-canonical native payload member: {raw_name}"
                    )
                seen_members.add(name)
                allowed_root = next(
                    (
                        root
                        for root in expected_roots
                        if name == root or name.startswith(root + "/")
                    ),
                    None,
                )
                if allowed_root is None:
                    raise DriveAssemblyError(
                        f"native payload contains an out-of-scope member: {name}"
                    )
                source_path = expected_roots[allowed_root]
                suffix = name[len(allowed_root) :].lstrip("/")
                if suffix:
                    source_path = source_path.joinpath(*PurePosixPath(suffix).parts)

                if member.isdir():
                    if (
                        name not in expected_directories
                        or source_path.is_symlink()
                        or not source_path.is_dir()
                    ):
                        raise DriveAssemblyError(
                            f"native payload directory changed: {name}"
                        )
                    seen_directories.add(name)
                    continue
                expected = expected_files.get(name)
                if expected is None:
                    raise DriveAssemblyError(
                        f"native payload has an unlisted file: {name}"
                    )
                seen_files.add(name)
                if expected.is_symlink():
                    if not member.issym() or member.linkname != os.readlink(expected):
                        raise DriveAssemblyError(
                            f"native payload symlink changed: {name}"
                        )
                    continue
                if not member.isfile() or not expected.is_file():
                    raise DriveAssemblyError(
                        f"native payload file type changed: {name}"
                    )
                info = expected.stat()
                if member.size != info.st_size:
                    raise DriveAssemblyError(f"native payload size changed: {name}")
                if (member.mode & 0o777) != (info.st_mode & 0o777):
                    raise DriveAssemblyError(
                        f"native payload permissions changed: {name}"
                    )
                stream = archive.extractfile(member)
                if stream is None:
                    raise DriveAssemblyError(
                        f"native payload file is unreadable: {name}"
                    )
                with stream:
                    size = 0
                    digest = hashlib.sha256()
                    for block in iter(lambda: stream.read(1 << 20), b""):
                        size += len(block)
                        digest.update(block)
                if size != info.st_size or digest.hexdigest() != _sha256(expected):
                    raise DriveAssemblyError(
                        f"native payload content changed: {name}"
                    )
    except (OSError, tarfile.TarError) as exc:
        raise DriveAssemblyError(
            f"native payload archive cannot be verified: {archive_path}"
        ) from exc
    if seen_directories != expected_directories:
        missing_directories = sorted(expected_directories - seen_directories)
        raise DriveAssemblyError(
            "native payload archive is missing source directories: "
            + ", ".join(missing_directories[:5])
        )
    if seen_files != set(expected_files):
        missing = sorted(set(expected_files) - seen_files)
        raise DriveAssemblyError(
            "native payload archive is missing source files: " + ", ".join(missing[:5])
        )


def _category(relative: str) -> str:
    if relative.startswith("native_payloads/"):
        return "native_payload_archive"
    if relative.startswith("apps/"):
        return "native_app"
    if relative.startswith("runtime/ghidra/"):
        return "ghidra_runtime"
    if relative.startswith("models/brain_model/"):
        return "pinned_model"
    if any(
        relative == name or relative.startswith(name + "/") for name in DATA_DIRECTORIES
    ):
        return "shared_data"
    return "drive_launcher"


def _drive_inventory(root: Path) -> list[dict[str, Any]]:
    inventory = []
    resolved_root = root.resolve(strict=True)
    for relative, path in sorted(
        _tree_entries(root, exclude={"EXTERNAL_DRIVE_MANIFEST.json"}).items()
    ):
        category = _category(relative)
        if path.is_symlink():
            try:
                target = path.resolve(strict=True)
                target.relative_to(resolved_root)
            except (OSError, RuntimeError, ValueError) as exc:
                raise DriveAssemblyError(
                    f"drive contains a broken/escaping symlink: {relative}"
                ) from exc
            link_target = os.readlink(path)
            if target.is_dir():
                inventory.append(
                    {
                        "path": relative,
                        "category": category,
                        "entry_type": "directory_symlink",
                        "symlink_target": link_target,
                    }
                )
                continue
            if not target.is_file():
                raise DriveAssemblyError(
                    f"drive symlink must point to a file or directory: {relative}"
                )
            payload = target
        elif path.is_file():
            payload = path
            link_target = None
        else:
            raise DriveAssemblyError(f"unsupported special file in drive: {relative}")
        inventory.append(
            {
                "path": relative,
                "category": category,
                "bytes": payload.stat().st_size,
                "sha256": _sha256(payload),
                **({"symlink_target": link_target} if link_target is not None else {}),
            }
        )
    return inventory


def _verify_drive_manifest(
    root: Path,
    manifest: dict[str, Any],
    *,
    verify_shared_data: bool,
    exact_tree: bool,
) -> None:
    entries = manifest.get("files")
    if not isinstance(entries, list):
        raise DriveAssemblyError("external-drive manifest has no file inventory")
    expected: dict[str, dict[str, Any]] = {}
    for entry in entries:
        if not isinstance(entry, dict):
            raise DriveAssemblyError("external-drive inventory entry is invalid")
        rel = _safe_relative(entry.get("path"), "external-drive inventory").as_posix()
        if rel == "EXTERNAL_DRIVE_MANIFEST.json" or rel in expected:
            raise DriveAssemblyError(
                f"duplicate or recursive external-drive entry: {rel}"
            )
        expected[rel] = entry

    resolved_root = root.resolve(strict=True)
    for relative, entry in expected.items():
        path = root / relative
        skip_content = (
            entry.get("category") == "shared_data" and not verify_shared_data
        )
        if skip_content and path.is_symlink() != ("symlink_target" in entry):
            raise DriveAssemblyError(f"shared-data link type changed: {relative}")
        try:
            info = path.lstat()
        except OSError as exc:
            if skip_content and "symlink_target" not in entry:
                continue
            raise DriveAssemblyError(f"drive file is missing: {relative}") from exc

        if stat.S_ISLNK(info.st_mode):
            if entry.get("symlink_target") != os.readlink(path):
                message = (
                    "shared-data symlink target changed: "
                    if skip_content
                    else "drive symlink changed: "
                )
                raise DriveAssemblyError(f"{message}{relative}")
            try:
                payload = path.resolve(strict=True)
                payload.relative_to(resolved_root)
            except (OSError, RuntimeError, ValueError) as exc:
                raise DriveAssemblyError(
                    f"drive symlink is broken or escaping: {relative}"
                ) from exc
            entry_type = entry.get("entry_type")
            if payload.is_dir():
                if entry_type != "directory_symlink":
                    raise DriveAssemblyError(
                        f"drive directory symlink is not declared: {relative}"
                    )
                if "bytes" in entry or "sha256" in entry:
                    raise DriveAssemblyError(
                        f"drive directory symlink claims file hashes: {relative}"
                    )
                continue
            if not payload.is_file() or entry_type is not None:
                raise DriveAssemblyError(
                    f"drive symlink does not target an inventoried file: {relative}"
                )
        elif stat.S_ISREG(info.st_mode):
            if "symlink_target" in entry or "entry_type" in entry:
                raise DriveAssemblyError(f"drive symlink was replaced: {relative}")
            payload = path
        else:
            raise DriveAssemblyError(f"drive contains a special file: {relative}")

        if skip_content:
            continue
        if payload.stat().st_size != entry.get("bytes") or _sha256(
            payload
        ) != entry.get("sha256"):
            raise DriveAssemblyError(f"drive content changed: {relative}")

    if exact_tree:
        actual = _tree_entries(root, exclude={"EXTERNAL_DRIVE_MANIFEST.json"})
        if set(actual) != set(expected):
            extras = sorted(set(actual) - set(expected))
            missing = sorted(set(expected) - set(actual))
            detail = []
            if extras:
                detail.append("unlisted=" + ", ".join(extras[:5]))
            if missing:
                detail.append("missing=" + ", ".join(missing[:5]))
            raise DriveAssemblyError(
                "drive tree differs from copy receipt: " + "; ".join(detail)
            )


def _verify_exfat_native_payload_receipts(
    root: Path,
    manifest: dict[str, Any],
    targets: list[str],
    expected_model_files: set[str],
) -> None:
    payloads = manifest.get("native_payloads")
    expected_targets = {
        target for target in targets if not target.startswith("windows-")
    }
    if not isinstance(payloads, dict) or set(payloads) != expected_targets:
        raise DriveAssemblyError("exFAT native payload target inventory is invalid")

    inventory = {
        entry.get("path"): entry
        for entry in manifest.get("files", [])
        if isinstance(entry, dict)
    }
    for target in sorted(expected_targets):
        details = payloads.get(target)
        if not isinstance(details, dict):
            raise DriveAssemblyError(f"exFAT payload receipt is invalid: {target}")
        archive_relative = f"native_payloads/{target}.tar.gz"
        sidecar_relative = archive_relative + ".sha256"
        if (
            details.get("archive") != archive_relative
            or details.get("sha256_file") != sidecar_relative
        ):
            raise DriveAssemblyError(f"exFAT payload paths are invalid: {target}")
        archive_path = root / archive_relative
        sidecar_path = root / sidecar_relative
        archive_entry = inventory.get(archive_relative)
        sidecar_entry = inventory.get(sidecar_relative)
        if (
            not isinstance(archive_entry, dict)
            or not isinstance(sidecar_entry, dict)
            or archive_entry.get("bytes") != details.get("bytes")
            or archive_entry.get("sha256") != details.get("sha256")
            or not archive_path.is_file()
            or archive_path.is_symlink()
            or archive_path.stat().st_size != details.get("bytes")
            or _sha256(archive_path) != details.get("sha256")
        ):
            raise DriveAssemblyError(f"exFAT native payload hash mismatch: {target}")
        if not sidecar_path.is_file() or sidecar_path.is_symlink():
            raise DriveAssemblyError(
                f"exFAT native payload checksum is missing: {target}"
            )
        try:
            sidecar_digest = sidecar_path.read_text(encoding="ascii").split()[0]
        except (OSError, UnicodeError, IndexError) as exc:
            raise DriveAssemblyError(
                f"exFAT native payload checksum is invalid: {target}"
            ) from exc
        if sidecar_digest != details.get("sha256"):
            raise DriveAssemblyError(
                f"exFAT native payload checksum disagrees with manifest: {target}"
            )

        app_manifest_name = f"apps/{target}/AI_Brain/PORTABLE_BUILD_MANIFEST.json"
        ghidra_manifest_name = f"runtime/ghidra/{target}/GHIDRA_RUNTIME_MANIFEST.json"
        expected_roots = (
            f"apps/{target}/AI_Brain",
            f"runtime/ghidra/{target}",
        )
        seen: set[str] = set()
        symlinks: set[str] = set()
        try:
            with tarfile.open(archive_path, mode="r:gz") as archive:
                members = archive.getmembers()
                member_by_name: dict[str, tarfile.TarInfo] = {}
                for member in members:
                    raw_name = (
                        member.name.rstrip("/") if member.isdir() else member.name
                    )
                    relative = _safe_relative(raw_name, "exFAT native payload")
                    name = relative.as_posix()
                    if name != raw_name or name in member_by_name:
                        raise DriveAssemblyError(
                            f"duplicate or non-canonical exFAT payload path: {raw_name}"
                        )
                    if not any(
                        name == prefix or name.startswith(prefix + "/")
                        for prefix in expected_roots
                    ):
                        raise DriveAssemblyError(
                            f"exFAT payload contains an out-of-scope path: {name}"
                        )
                    if member.islnk() or not (
                        member.isdir() or member.isfile() or member.issym()
                    ):
                        raise DriveAssemblyError(
                            f"unsupported entry in exFAT payload: {name}"
                        )
                    member_by_name[name] = member
                    seen.add(name)
                    if member.issym():
                        raw_target = member.linkname
                        target_path = PurePosixPath(raw_target)
                        windows_target = PureWindowsPath(raw_target)
                        if (
                            not raw_target
                            or "\x00" in raw_target
                            or "\\" in raw_target
                            or target_path.is_absolute()
                            or windows_target.is_absolute()
                            or windows_target.drive
                        ):
                            raise DriveAssemblyError(
                                f"unsafe symlink in exFAT payload: {name}"
                            )
                        parts: list[str] = []
                        for part in (*relative.parent.parts, *target_path.parts):
                            if part in {"", "."}:
                                continue
                            if part == "..":
                                if not parts:
                                    raise DriveAssemblyError(
                                        f"escaping symlink in exFAT payload: {name}"
                                    )
                                parts.pop()
                            else:
                                parts.append(part)
                        resolved = PurePosixPath(*parts)
                        if not any(
                            resolved == prefix or prefix in resolved.parents
                            for prefix in map(PurePosixPath, expected_roots)
                        ):
                            raise DriveAssemblyError(
                                f"symlink escapes its exFAT payload root: {name}"
                            )
                        symlinks.add(name)

                for name in seen:
                    parts = PurePosixPath(name).parts
                    if any(
                        PurePosixPath(*parts[:length]).as_posix() in symlinks
                        for length in range(1, len(parts))
                    ):
                        raise DriveAssemblyError(
                            f"exFAT payload traverses a symlink: {name}"
                        )

                def read_json_member(name: str) -> dict[str, Any]:
                    member = member_by_name.get(name)
                    if member is None or not member.isfile():
                        raise DriveAssemblyError(
                            f"exFAT payload is missing required manifest: {name}"
                        )
                    source = archive.extractfile(member)
                    if source is None:
                        raise DriveAssemblyError(
                            f"cannot read exFAT payload manifest: {name}"
                        )
                    try:
                        payload = json.loads(source.read().decode("utf-8"))
                    except (UnicodeError, json.JSONDecodeError) as exc:
                        raise DriveAssemblyError(
                            f"invalid exFAT payload manifest: {name}"
                        ) from exc
                    if not isinstance(payload, dict):
                        raise DriveAssemblyError(
                            f"invalid exFAT payload manifest: {name}"
                        )
                    return payload

                app_manifest = read_json_member(app_manifest_name)
                ghidra_manifest = read_json_member(ghidra_manifest_name)
        except (OSError, tarfile.TarError) as exc:
            raise DriveAssemblyError(
                f"cannot inspect exFAT native payload archive: {archive_path}"
            ) from exc

        target_info = APP_TARGETS.get(target)
        app_target = app_manifest.get("target", {})
        inference = app_manifest.get("local_cpu_inference", {})
        if (
            target_info is None
            or app_target.get("os") != target_info["os"]
            or app_target.get("architecture") != target_info["architecture"]
            or set(inference.get("model_files", [])) != expected_model_files
            or ghidra_manifest.get("target") != target
        ):
            raise DriveAssemblyError(
                f"exFAT native payload manifests do not match target {target}"
            )


def verify_external_drive(
    path: str | os.PathLike[str], *, verify_shared_data: bool = False
) -> dict[str, Any]:
    root = Path(path).expanduser().resolve(strict=True)
    if not root.is_dir():
        raise DriveAssemblyError(f"external-drive package is not a directory: {root}")
    manifest = _read_json(
        root / "EXTERNAL_DRIVE_MANIFEST.json", "external-drive manifest"
    )
    if (
        manifest.get("schema") != 1
        or manifest.get("package") != "AI Brain external-drive package"
    ):
        raise DriveAssemblyError("unsupported external-drive manifest schema")
    _verify_drive_manifest(
        root,
        manifest,
        verify_shared_data=verify_shared_data,
        exact_tree=verify_shared_data,
    )
    app_targets = manifest.get("app_targets")
    ghidra_targets = manifest.get("ghidra_targets")
    if not isinstance(app_targets, list) or not isinstance(ghidra_targets, list):
        raise DriveAssemblyError("external-drive target inventory is invalid")
    if set(app_targets) != set(ghidra_targets):
        raise DriveAssemblyError("app and Ghidra target sets differ")
    storage_layout = manifest.get("storage_layout", "direct")
    if storage_layout not in {"direct", EXFAT_STORAGE_LAYOUT}:
        raise DriveAssemblyError("unsupported external-drive storage layout")
    if storage_layout == EXFAT_STORAGE_LAYOUT and any(
        item.is_symlink() for item in _tree_entries(root).values()
    ):
        raise DriveAssemblyError("exFAT storage layout contains an unsupported symlink")
    model_summary = _model_package_summary(
        root / "models" / "brain_model", verify_hashes=True
    )
    if not model_summary["assets_complete"]:
        raise DriveAssemblyError(
            "pinned model verification failed: " + str(model_summary.get("reason"))
        )
    expected_model_files = set(model_summary["model_files"])
    if storage_layout == EXFAT_STORAGE_LAYOUT:
        _verify_exfat_native_payload_receipts(
            root, manifest, app_targets, expected_model_files
        )
    elif "native_payloads" in manifest:
        raise DriveAssemblyError(
            "direct storage layout unexpectedly lists payload archives"
        )

    for target in app_targets:
        if storage_layout == EXFAT_STORAGE_LAYOUT and not target.startswith("windows-"):
            continue
        app = _verify_app(root / "apps" / target / "AI_Brain", target)
        if (
            set(app["local_cpu_inference"].get("model_files", []))
            != expected_model_files
        ):
            raise DriveAssemblyError(
                f"app {target} was smoke-tested against another model file set"
            )
        _verify_ghidra(root / "runtime" / "ghidra" / target, target)
    for launcher in (
        "start_windows.bat",
        "start_mac_linux.sh",
        "start_brain.bat",
        "start_brain.sh",
    ):
        if not (root / launcher).is_file():
            raise DriveAssemblyError(f"drive-level launcher is missing: {launcher}")
    return {
        "ok": True,
        "root": str(root),
        "app_targets": app_targets,
        "ghidra_targets": ghidra_targets,
        "storage_layout": storage_layout,
        "model_id": MODEL_ID,
        "shared_data_hashes_checked": verify_shared_data,
        "file_count": len(manifest.get("files", [])),
    }


def _parse_target_paths(values: list[str], label: str) -> dict[str, Path]:
    result: dict[str, Path] = {}
    for value in values:
        target, separator, raw_path = value.partition("=")
        if not separator or not target or not raw_path:
            raise DriveAssemblyError(f"{label} must be TARGET=PATH: {value!r}")
        if target in result:
            raise DriveAssemblyError(f"duplicate {label} target: {target}")
        result[target] = Path(raw_path).expanduser()
    return result


def _estimate_tree_bytes(root: Path, *, exclude: set[str] | None = None) -> int:
    total = 0
    for path in _tree_entries(root, exclude=exclude).values():
        try:
            total += path.lstat().st_size
        except OSError as exc:
            raise DriveAssemblyError(f"cannot size package input: {path}") from exc
    return total


def assemble_external_drive(
    *,
    apps: dict[str, Path],
    ghidra: dict[str, Path],
    shared_data: Path,
    output: Path,
    model_source: Path | None = None,
    include_git: bool = False,
    allow_partial: bool = False,
    exfat_compatible: bool = False,
) -> Path:
    if not apps or set(apps) - set(APP_TARGETS):
        raise DriveAssemblyError("at least one supported native app target is required")
    if set(ghidra) != set(apps):
        raise DriveAssemblyError(
            "provide exactly one native Ghidra runtime for every app target"
        )
    if not allow_partial:
        if "windows-x86_64" not in apps:
            raise DriveAssemblyError("release assembly requires Windows x86_64")
        if not any(tag.startswith("macos-") for tag in apps):
            raise DriveAssemblyError(
                "release assembly requires at least one native macOS target"
            )
        if not any(tag.startswith("linux-") for tag in apps):
            raise DriveAssemblyError(
                "release assembly requires at least one native Linux target"
            )

    source_root = shared_data.expanduser().resolve(strict=True)
    if not source_root.is_dir():
        raise DriveAssemblyError(
            f"shared-data source is not a directory: {source_root}"
        )
    requested_model_source = model_source or (source_root / "models" / "brain_model")
    if requested_model_source.is_symlink():
        raise DriveAssemblyError("pinned model source must not be a symlink")
    try:
        source_model = requested_model_source.expanduser().resolve(strict=True)
    except OSError as exc:
        raise DriveAssemblyError(
            f"pinned model source is missing: {requested_model_source}"
        ) from exc
    if not source_model.is_dir():
        raise DriveAssemblyError(
            f"pinned model source is not a directory: {source_model}"
        )
    model_summary = _model_package_summary(source_model, verify_hashes=True)
    if not model_summary["assets_complete"]:
        raise DriveAssemblyError(
            "shared-data source must contain the pinned Qwen3 base package at "
            "models/brain_model: " + str(model_summary.get("reason"))
        )

    app_manifests: dict[str, dict[str, Any]] = {}
    ghidra_manifests: dict[str, dict[str, Any]] = {}
    model_files = set(model_summary["model_files"])
    for target, app_path in apps.items():
        manifest = _verify_app(app_path, target)
        if set(manifest["local_cpu_inference"].get("model_files", [])) != model_files:
            raise DriveAssemblyError(
                f"app {target} was tested against a different model package"
            )
        app_manifests[target] = manifest
    for target, runtime_path in ghidra.items():
        ghidra_manifests[target] = _verify_ghidra(runtime_path, target)

    output = output.expanduser()
    if output.name in {"", ".", ".."}:
        raise DriveAssemblyError(
            "output must name a new directory under the mounted drive"
        )
    output_path = output.parent.resolve() / output.name
    if output_path.exists() or output_path.is_symlink():
        raise FileExistsError(
            f"refusing to overwrite existing drive package: {output_path}"
        )
    protected_inputs = [
        source_root,
        source_model,
        *(p.expanduser().resolve(strict=True) for p in apps.values()),
        *(p.expanduser().resolve(strict=True) for p in ghidra.values()),
    ]
    if any(
        output_path == item or output_path in item.parents for item in protected_inputs
    ):
        raise DriveAssemblyError(
            "output may not be inside a shared-data or build input directory"
        )
    output_path.parent.mkdir(parents=True, exist_ok=True)

    estimate = sum(
        _estimate_tree_bytes(p.expanduser().resolve(strict=True)) for p in apps.values()
    )
    estimate += sum(
        _estimate_tree_bytes(p.expanduser().resolve(strict=True))
        for p in ghidra.values()
    )
    for name in DATA_DIRECTORIES:
        candidate = source_root.joinpath(*PurePosixPath(name).parts)
        if candidate.exists() and not candidate.is_symlink():
            excluded = set()
            if name == "models":
                excluded.add(
                    PurePosixPath(SKIP_MODEL_DIRECTORY).relative_to("models").as_posix()
                )
                excluded.add("brain_model")
            estimate += _estimate_tree_bytes(candidate, exclude=excluded)
    estimate += _estimate_tree_bytes(source_model)
    if include_git and (source_root / ".git").is_dir():
        estimate += _estimate_tree_bytes(source_root / ".git")
    reserve = max(256 << 20, (estimate + 9) // 10)
    if exfat_compatible:
        archive_scratch = sum(
            _estimate_tree_bytes(apps[target].expanduser().resolve(strict=True))
            + _estimate_tree_bytes(ghidra[target].expanduser().resolve(strict=True))
            for target in apps
            if not target.startswith("windows-")
        )
        reserve += archive_scratch
    free = shutil.disk_usage(output_path.parent).free
    if free < estimate + reserve:
        raise DriveAssemblyError(
            f"insufficient destination space: need {estimate + reserve:,} bytes "
            f"including reserve; available {free:,} bytes"
        )

    with tempfile.TemporaryDirectory(
        prefix=".ai-brain-drive-stage-", dir=str(output_path.parent)
    ) as temp_name:
        stage_root = Path(temp_name) / "AI_Brain_External_Drive"
        stage_root.mkdir()
        (stage_root / "apps").mkdir()
        for target, app_path in apps.items():
            destination = stage_root / "apps" / target / "AI_Brain"
            destination.parent.mkdir(parents=True, exist_ok=True)
            shutil.copytree(
                app_path.expanduser().resolve(strict=True), destination, symlinks=True
            )
        (stage_root / "runtime" / "ghidra").mkdir(parents=True)
        (stage_root / "runtime" / "tmp").mkdir(parents=True)
        for target, runtime_path in ghidra.items():
            destination = stage_root / "runtime" / "ghidra" / target
            shutil.copytree(
                runtime_path.expanduser().resolve(strict=True),
                destination,
                symlinks=True,
            )
        skipped = _copy_shared_data(
            source_root,
            stage_root,
            include_git=include_git,
            skip_model_base=True,
        )
        _copy_pinned_model(source_model, stage_root / "models" / "brain_model")
        _verify_model_at_drive_root(stage_root, model_files)
        _write_root_launchers(ROOT, stage_root)
        _write_readme(
            stage_root,
            sorted(apps),
            sorted(ghidra),
            include_git=include_git,
            exfat_compatible=exfat_compatible,
        )
        native_payloads = (
            _pack_exfat_native_payloads(stage_root, sorted(apps))
            if exfat_compatible
            else {}
        )

        inventory = _drive_inventory(stage_root)
        manifest: dict[str, Any] = {
            "schema": 1,
            "created_at_utc": datetime.now(timezone.utc).isoformat(),
            "package": "AI Brain external-drive package",
            "application_drive_only_not_boot_media": True,
            **(
                {
                    "storage_layout": EXFAT_STORAGE_LAYOUT,
                    "native_payloads": native_payloads,
                }
                if exfat_compatible
                else {}
            ),
            "app_targets": sorted(apps),
            "ghidra_targets": sorted(ghidra),
            "shared_model": {
                "model_id": MODEL_ID,
                "source_revision": MODEL_REVISION,
                "model_files": sorted(model_files),
                "execution_mode": "in_process",
                "separate_model_server_required": False,
                "network_required": False,
                "semantic_correctness_verified": False,
            },
            "shared_data": {
                "selected_directories": list(DATA_DIRECTORIES),
                "hidden_entries_preserved": True,
                "in_scope_symlinks_preserved": not exfat_compatible,
                "top_level_git_included": include_git,
                "excluded_failed_adapter_directory": SKIP_MODEL_DIRECTORY,
                "skipped_entries": skipped,
            },
            "copy_verification": {
                "initial_full_tree_hash_check_passed": True,
                "app_and_ghidra_manifests_checked": True,
                "model_hashes_checked_after_copy": True,
            },
            "limitations": [
                "Native builds were smoke-tested only on matching build hosts; "
                "this is not a physical Windows/macOS/external-drive test.",
                "A nonempty local response proves inference execution, not "
                "semantic correctness.",
                "The generic Qwen3 base model is not certified as a specialist; "
                "the failed LoRA adapter is excluded.",
            ],
            "files": inventory,
        }
        (stage_root / "EXTERNAL_DRIVE_MANIFEST.json").write_text(
            json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
        )
        _verify_drive_manifest(
            stage_root, manifest, verify_shared_data=True, exact_tree=True
        )
        # Verify the staged tree a second time through the public verification
        # path before atomically publishing it on the target volume.
        verify_external_drive(stage_root, verify_shared_data=True)
        if output_path.exists() or output_path.is_symlink():
            raise FileExistsError(
                f"refusing to overwrite existing drive package: {output_path}"
            )
        os.replace(stage_root, output_path)

    return output_path


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--app",
        action="append",
        default=[],
        metavar="TARGET=DIR",
        help="smoke-tested frozen app directory; repeat per OS/architecture",
    )
    parser.add_argument(
        "--ghidra",
        action="append",
        default=[],
        metavar="TARGET=DIR",
        help="native smoke-tested Ghidra runtime directory; repeat per app target",
    )
    parser.add_argument(
        "--shared-data",
        type=Path,
        default=ROOT,
        help="source root containing private state/vault/data (default: ai-brain)",
    )
    parser.add_argument(
        "--model-source",
        type=Path,
        help=(
            "separate verified pinned model directory; defaults to "
            "--shared-data/models/brain_model"
        ),
    )
    parser.add_argument(
        "--output", type=Path, help="new folder on the mounted external drive"
    )
    parser.add_argument(
        "--include-git",
        action="store_true",
        help="also preserve shared-data source's top-level .git directory, if present",
    )
    parser.add_argument(
        "--allow-partial",
        action="store_true",
        help="testing only: permit an incomplete OS target set",
    )
    parser.add_argument(
        "--exfat-compatible",
        action="store_true",
        help=(
            "store macOS/Linux native bundles in tar payloads and extract them "
            "to a local cache at launch, avoiding symlinks on exFAT"
        ),
    )
    parser.add_argument(
        "--verify",
        type=Path,
        help="verify an existing assembled drive package without modifying it",
    )
    parser.add_argument(
        "--verify-shared-data",
        action="store_true",
        help="also compare mutable state/vault/data hashes to their copy-time receipt",
    )
    args = parser.parse_args(argv)
    try:
        if args.verify:
            result = verify_external_drive(
                args.verify, verify_shared_data=args.verify_shared_data
            )
            print(json.dumps(result, ensure_ascii=False, indent=2))
            return 0
        if args.output is None:
            parser.error("--output is required unless --verify is used")
        destination = assemble_external_drive(
            apps=_parse_target_paths(args.app, "--app"),
            ghidra=_parse_target_paths(args.ghidra, "--ghidra"),
            shared_data=args.shared_data,
            output=args.output,
            model_source=args.model_source,
            include_git=args.include_git,
            allow_partial=args.allow_partial,
            exfat_compatible=args.exfat_compatible,
        )
    except (DriveAssemblyError, FileExistsError, OSError) as exc:
        print(f"[AI Brain] External-drive assembly failed: {exc}", file=sys.stderr)
        return 2
    print(f"[AI Brain] Verified external-drive package created: {destination}")
    print(
        "[AI Brain] It contains native apps/runtimes, one shared model, and data; "
        "it is not OS boot media."
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
