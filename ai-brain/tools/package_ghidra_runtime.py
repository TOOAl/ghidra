#!/usr/bin/env python3
"""Package a native Ghidra distribution and self-contained PyGhidra worker.

Run on the target OS/architecture with a native Ghidra ZIP/TAR archive or
extracted distribution directory, plus the build dependencies from
``requirements-ghidra-worker.txt`` installed. The
result is relocatable under ``runtime/ghidra/<platform-tag>`` and includes a
real Ghidra analysis smoke test run with host Python/Java overrides removed.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import platform
import shutil
import stat
import subprocess
import sys
import tarfile
import tempfile
import zipfile
from datetime import datetime, timezone
from pathlib import Path, PurePosixPath, PureWindowsPath
from typing import Any

try:  # Supports both ``python tools/package_ghidra_runtime.py`` and module imports.
    from .build_ghidra_worker import WORKER_NAME, WorkerBuildError, build_worker
except ImportError:  # pragma: no cover - exercised by the direct CLI invocation
    from build_ghidra_worker import WORKER_NAME, WorkerBuildError, build_worker

ROOT = Path(__file__).resolve().parents[1]
TARGETS = {
    "windows-x86_64": ("Windows", {"amd64", "x86_64"}, "win_x86_64", "decompile.exe"),
    "macos-x86_64": ("Darwin", {"x86_64", "amd64"}, "mac_x86_64", "decompile"),
    "macos-arm64": ("Darwin", {"arm64", "aarch64"}, "mac_arm_64", "decompile"),
    "linux-x86_64": ("Linux", {"x86_64", "amd64"}, "linux_x86_64", "decompile"),
    "linux-arm64": ("Linux", {"arm64", "aarch64"}, "linux_arm_64", "decompile"),
}
# Keep every analysis language, extension, symbol database, configuration file,
# and license. Only developer build tools are irrelevant to a runtime package.
DROP_PATHS = ("Ghidra/Dev",)
_HOST_RUNTIME_OVERRIDES = (
    "JAVA_HOME",
    "JDK_HOME",
    "JRE_HOME",
    "JDK_JAVA_OPTIONS",
    "JAVA_TOOL_OPTIONS",
    "_JAVA_OPTIONS",
    "JAVA_OPTS",
    "JAVA_OPTIONS",
    "CLASSPATH",
    "GHIDRA_HOME",
    "GHIDRA_JAVA_HOME",
    "PYTHONHOME",
    "PYTHONPATH",
    "PYTHONEXECUTABLE",
    "PYTHONUSERBASE",
    "PYTHONSTARTUP",
    "VIRTUAL_ENV",
    "CONDA_PREFIX",
)


class GhidraPackageError(RuntimeError):
    """The native Ghidra runtime is not safe to package for this target."""


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for block in iter(lambda: source.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def _validate_target(tag: str) -> tuple[str, str, str]:
    if tag not in TARGETS:
        raise GhidraPackageError(f"unsupported Ghidra target tag: {tag}")
    system, machines, platform_dir, binary = TARGETS[tag]
    machine = platform.machine().lower()
    if platform.system() != system or machine not in machines:
        raise GhidraPackageError(
            f"must build {tag} natively; this runner is {platform.system()}/{machine}"
        )
    return platform_dir, binary, system


def _safe_extract(source_archive: Path, destination: Path) -> None:
    """Extract ZIP or TAR only after rejecting traversal and special files."""
    destination.mkdir(parents=True, exist_ok=True)
    destination_resolved = destination.resolve(strict=True)
    seen_files: set[str] = set()

    def safe_target(raw_name: str) -> tuple[Path, str]:
        name = PurePosixPath(raw_name)
        windows_name = PureWindowsPath(raw_name)
        if (
            not raw_name
            or "\x00" in raw_name
            or "\\" in raw_name
            or name.is_absolute()
            or windows_name.is_absolute()
            or windows_name.drive
            or ".." in name.parts
            or any(":" in part for part in name.parts)
        ):
            raise GhidraPackageError(f"unsafe path in Ghidra archive: {raw_name!r}")
        relative = Path(*name.parts)
        target = destination / relative
        try:
            target.resolve(strict=False).relative_to(destination_resolved)
        except ValueError as exc:
            raise GhidraPackageError(
                f"Ghidra archive path escapes extraction directory: {raw_name!r}"
            ) from exc
        return target, relative.as_posix().casefold()

    def register_file(raw_name: str, key: str) -> None:
        if key in seen_files:
            raise GhidraPackageError(
                f"duplicate file path in Ghidra archive: {raw_name!r}"
            )
        seen_files.add(key)

    if zipfile.is_zipfile(source_archive):
        with zipfile.ZipFile(source_archive) as archive:
            for info in archive.infolist():
                raw_name = info.filename
                target, key = safe_target(raw_name)
                mode = info.external_attr >> 16
                file_type = stat.S_IFMT(mode)
                if stat.S_ISLNK(mode) or file_type not in {
                    0,
                    stat.S_IFREG,
                    stat.S_IFDIR,
                }:
                    raise GhidraPackageError(
                        f"special file in Ghidra zip: {raw_name!r}"
                    )
                if info.is_dir() and file_type not in {0, stat.S_IFDIR}:
                    raise GhidraPackageError(
                        f"directory type mismatch in Ghidra zip: {raw_name!r}"
                    )
                if not info.is_dir() and file_type == stat.S_IFDIR:
                    raise GhidraPackageError(
                        f"file type mismatch in Ghidra zip: {raw_name!r}"
                    )
                if info.is_dir():
                    target.mkdir(parents=True, exist_ok=True)
                    continue
                register_file(raw_name, key)
                target.parent.mkdir(parents=True, exist_ok=True)
                if target.exists():
                    raise GhidraPackageError(
                        f"file/directory collision in Ghidra zip: {raw_name!r}"
                    )
                with archive.open(info) as source, target.open("xb") as output:
                    shutil.copyfileobj(source, output, length=1 << 20)
                if mode:
                    try:
                        target.chmod(mode & 0o777)
                    except OSError:
                        pass
        return

    if not tarfile.is_tarfile(source_archive):
        raise GhidraPackageError(
            f"Ghidra distribution is not a readable ZIP/TAR archive: {source_archive}"
        )
    with tarfile.open(source_archive, mode="r:*") as archive:
        for member in archive.getmembers():
            raw_name = member.name
            target, key = safe_target(raw_name)
            if (
                member.issym()
                or member.islnk()
                or not (member.isdir() or member.isfile())
            ):
                raise GhidraPackageError(f"special file in Ghidra tar: {raw_name!r}")
            if member.isdir():
                target.mkdir(parents=True, exist_ok=True)
                continue
            register_file(raw_name, key)
            target.parent.mkdir(parents=True, exist_ok=True)
            if target.exists():
                raise GhidraPackageError(
                    f"file/directory collision in Ghidra tar: {raw_name!r}"
                )
            source = archive.extractfile(member)
            if source is None:
                raise GhidraPackageError(
                    f"could not read Ghidra tar member: {raw_name!r}"
                )
            with source, target.open("xb") as output:
                shutil.copyfileobj(source, output, length=1 << 20)
            try:
                target.chmod(member.mode & 0o777)
            except OSError:
                pass


def _trim_distribution(root: Path, target: str) -> Path:
    roots = sorted(
        path
        for path in root.iterdir()
        if path.is_dir() and path.name.startswith("ghidra_")
    )
    if len(roots) != 1:
        raise GhidraPackageError(f"expected one ghidra_* root, found {len(roots)}")
    ghidra_root = roots[0]
    for relative in DROP_PATHS:
        shutil.rmtree(ghidra_root / relative, ignore_errors=True)

    processors = ghidra_root / "Ghidra" / "Processors"
    if not processors.is_dir() or not (processors / "x86").is_dir():
        raise GhidraPackageError(
            "native distribution is missing the x86 processor module"
        )

    _system, _machines, platform_dir, decompiler_name = TARGETS[target]
    decompiler = (
        ghidra_root
        / "Ghidra"
        / "Features"
        / "Decompiler"
        / "os"
        / platform_dir
        / decompiler_name
    )
    if not decompiler.is_file():
        raise GhidraPackageError(
            f"native decompiler missing for {target}: {decompiler}"
        )
    headless_name = (
        "analyzeHeadless.bat" if target.startswith("windows-") else "analyzeHeadless"
    )
    headless = ghidra_root / "support" / headless_name
    if not headless.is_file():
        raise GhidraPackageError(f"native headless launcher missing: {headless}")
    if not target.startswith("windows-"):
        for script in (headless, *headless.parent.glob("*.sh"), decompiler):
            if script.is_file():
                script.chmod(script.stat().st_mode | 0o111)
    return ghidra_root


def _clean_worker_environment(scratch: Path, ghidra_root: Path) -> dict[str, str]:
    env = os.environ.copy()
    for key in _HOST_RUNTIME_OVERRIDES:
        env.pop(key, None)
    isolated_home = scratch / "home"
    (isolated_home / "AppData" / "Roaming").mkdir(parents=True, exist_ok=True)
    (isolated_home / "AppData" / "Local").mkdir(parents=True, exist_ok=True)
    empty_path = scratch / "empty-path"
    empty_path.mkdir(parents=True, exist_ok=True)
    env.update(
        {
            "GHIDRA_INSTALL_DIR": str(ghidra_root),
            "AI_BRAIN_GHIDRA_PROJECT_DIR": str(scratch / "projects"),
            "HOME": str(isolated_home),
            "USERPROFILE": str(isolated_home),
            "APPDATA": str(isolated_home / "AppData" / "Roaming"),
            "LOCALAPPDATA": str(isolated_home / "AppData" / "Local"),
            "PATH": str(empty_path),
            "TMPDIR": str(scratch),
            "TEMP": str(scratch),
            "TMP": str(scratch),
        }
    )
    return env


def _run_runtime_smoke(
    staging: Path, ghidra_root: Path, worker: Path
) -> dict[str, Any]:
    sample = ROOT / "tests" / "fixtures" / "ghidra_smoke.elf"
    if not sample.is_file() or sample.read_bytes()[:4] != b"\x7fELF":
        raise GhidraPackageError(
            f"portable Ghidra smoke fixture is missing or invalid: {sample}"
        )
    sample_hash = _sha256(sample)
    try:
        with tempfile.TemporaryDirectory(
            prefix="ai-brain-ghidra-smoke-", dir=str(staging)
        ) as scratch_name:
            scratch = Path(scratch_name)
            facts_path = scratch / "facts.json"
            env = _clean_worker_environment(scratch, ghidra_root)
            try:
                result = subprocess.run(
                    [str(worker), str(sample), str(facts_path), "400"],
                    cwd=staging,
                    env=env,
                    capture_output=True,
                    text=True,
                    timeout=1800,
                    check=False,
                )
            except (OSError, subprocess.TimeoutExpired) as exc:
                raise GhidraPackageError(
                    "isolated Ghidra smoke worker failed to start: "
                    f"{type(exc).__name__}"
                ) from exc
            if result.returncode != 0 or not facts_path.is_file():
                detail = ((result.stderr or "") + "\n" + (result.stdout or "")).strip()[
                    -3000:
                ]
                raise GhidraPackageError(
                    "isolated native Ghidra analysis failed "
                    f"(rc={result.returncode}): {detail or 'facts file missing'}"
                )
            try:
                facts = json.loads(facts_path.read_text(encoding="utf-8"))
            except (OSError, UnicodeError, json.JSONDecodeError) as exc:
                raise GhidraPackageError(
                    f"Ghidra smoke facts are unreadable: {type(exc).__name__}"
                ) from exc
    except OSError as exc:
        raise GhidraPackageError(
            f"could not create drive-local smoke workspace: {exc}"
        ) from exc

    functions = facts.get("functions") if isinstance(facts, dict) else None
    if (
        not isinstance(facts, dict)
        or facts.get("backend") != "analyzeHeadless"
        or facts.get("binary") != sample.name
        or facts.get("source_sha256") != sample_hash
        or facts.get("source_size") != sample.stat().st_size
        or not isinstance(functions, list)
        or not functions
        or not all(isinstance(function, dict) for function in functions)
    ):
        raise GhidraPackageError(
            "Ghidra smoke receipt does not match the bundled ELF fixture"
        )
    decompiled = sum(
        bool(
            isinstance(function.get("decompile"), str) and function["decompile"].strip()
        )
        for function in functions
    )
    if decompiled == 0:
        errors = facts.get("decompile_errors", [])
        details = "; ".join(
            f"{item.get('function', '<unknown>')}: {item.get('reason', 'no details')}"
            for item in errors[:5]
            if isinstance(item, dict)
        ) if isinstance(errors, list) else ""
        raise GhidraPackageError(
            "Ghidra smoke analysis produced no decompiled C functions"
            + (f": {details[:1200]}" if details else "")
        )
    return {
        "ok": True,
        "sample": sample.name,
        "sample_sha256": sample_hash,
        "functions": len(functions),
        "decompiled_functions": decompiled,
        "worker_executable": worker.name,
        "host_python_environment_removed": True,
        "host_java_environment_removed": True,
        "host_java_path_removed": True,
        "temporary_workspace": "removed after smoke test",
    }


def _inventory_files(root: Path) -> list[dict[str, Any]]:
    inventory: list[dict[str, Any]] = []
    resolved_root = root.resolve(strict=True)
    for path in sorted(root.rglob("*")):
        relative = path.relative_to(root).as_posix()
        if path.is_symlink():
            try:
                resolved_target = path.resolve(strict=True)
                resolved_target.relative_to(resolved_root)
            except (OSError, RuntimeError, ValueError) as exc:
                raise GhidraPackageError(
                    "runtime package contains a missing or escaping symlink: "
                    f"{relative}"
                ) from exc
            link_target = os.readlink(path)
            if resolved_target.is_dir():
                inventory.append(
                    {
                        "path": relative,
                        "entry_type": "directory_symlink",
                        "symlink_target": link_target,
                    }
                )
                continue
            if not resolved_target.is_file():
                raise GhidraPackageError(
                    "runtime package symlink must target a file or directory: "
                    f"{relative}"
                )
            inventory.append(
                {
                    "path": relative,
                    "symlink_target": link_target,
                    "bytes": resolved_target.stat().st_size,
                    "sha256": _sha256(resolved_target),
                }
            )
        elif path.is_file():
            inventory.append(
                {
                    "path": relative,
                    "bytes": path.stat().st_size,
                    "sha256": _sha256(path),
                }
            )
    return inventory


def _copy_distribution_tree(source: Path, destination: Path) -> None:
    """Copy an extracted distribution without following or importing links."""
    source_root = source.resolve(strict=True)
    if not source_root.is_dir() or source.is_symlink():
        raise GhidraPackageError(
            f"Ghidra distribution source must be a real directory: {source}"
        )
    destination.mkdir(parents=True, exist_ok=True)
    for current, directory_names, filenames in os.walk(source_root, followlinks=False):
        current_path = Path(current)
        relative_dir = current_path.relative_to(source_root)
        destination_dir = destination / relative_dir
        destination_dir.mkdir(parents=True, exist_ok=True)
        for name in list(directory_names):
            item = current_path / name
            target = destination_dir / name
            if item.is_symlink():
                directory_names.remove(name)
                link_text = os.readlink(item)
                link = Path(link_text)
                if (
                    link.is_absolute()
                    or PureWindowsPath(link_text).is_absolute()
                    or PureWindowsPath(link_text).drive
                ):
                    raise GhidraPackageError(
                        f"absolute Ghidra symlink is not portable: {item}"
                    )
                try:
                    resolved = (item.parent / link).resolve(strict=True)
                    resolved.relative_to(source_root)
                except (OSError, ValueError) as exc:
                    raise GhidraPackageError(
                        f"broken or escaping Ghidra symlink: {item}"
                    ) from exc
                try:
                    target.symlink_to(link_text, target_is_directory=resolved.is_dir())
                except (OSError, NotImplementedError) as exc:
                    raise GhidraPackageError(
                        f"could not preserve Ghidra symlink: {item}"
                    ) from exc
            else:
                target.mkdir(parents=True, exist_ok=True)
        for name in filenames:
            item = current_path / name
            target = destination_dir / name
            if item.is_symlink():
                link_text = os.readlink(item)
                link = Path(link_text)
                if (
                    link.is_absolute()
                    or PureWindowsPath(link_text).is_absolute()
                    or PureWindowsPath(link_text).drive
                ):
                    raise GhidraPackageError(
                        f"absolute Ghidra symlink is not portable: {item}"
                    )
                try:
                    resolved = (item.parent / link).resolve(strict=True)
                    resolved.relative_to(source_root)
                except (OSError, ValueError) as exc:
                    raise GhidraPackageError(
                        f"broken or escaping Ghidra symlink: {item}"
                    ) from exc
                try:
                    target.symlink_to(link_text, target_is_directory=resolved.is_dir())
                except (OSError, NotImplementedError) as exc:
                    raise GhidraPackageError(
                        f"could not preserve Ghidra symlink: {item}"
                    ) from exc
                continue
            if not item.is_file():
                raise GhidraPackageError(f"special file in Ghidra distribution: {item}")
            shutil.copy2(item, target)


def _source_distribution_digest(source: Path) -> tuple[str, int]:
    if source.is_file():
        return _sha256(source), source.stat().st_size
    entries = _inventory_files(source)
    encoded = json.dumps(
        entries, ensure_ascii=False, sort_keys=True, separators=(",", ":")
    ).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest(), sum(
        int(item.get("bytes", 0))
        for item in entries
        if "bytes" in item and "symlink_target" not in item
    )


def package_runtime(
    distribution: str | os.PathLike[str],
    output: str | os.PathLike[str],
    target: str,
) -> Path:
    """Stage, test, and atomically publish a new native runtime directory."""
    platform_dir, native_name, _system = _validate_target(target)
    requested_source = Path(distribution).expanduser()
    if requested_source.is_symlink():
        raise GhidraPackageError(
            f"Ghidra distribution input must not be a symlink: {requested_source}"
        )
    source = requested_source.resolve(strict=True)
    if not (source.is_dir() or source.is_file()):
        raise GhidraPackageError(
            "Ghidra distribution must be a regular ZIP/TAR file or extracted "
            f"directory: {source}"
        )
    if source.is_file() and not (
        zipfile.is_zipfile(source) or tarfile.is_tarfile(source)
    ):
        raise GhidraPackageError(
            f"Ghidra distribution is not a readable ZIP/TAR archive: {source}"
        )
    requested = Path(output).expanduser()
    if requested.name in {"", ".", ".."}:
        raise GhidraPackageError("output must name a new runtime directory")
    output_path = requested.parent.resolve() / requested.name
    if source.is_dir() and (output_path == source or source in output_path.parents):
        raise GhidraPackageError(
            "runtime output may not be inside the Ghidra source directory"
        )
    if output_path.exists() or output_path.is_symlink():
        raise FileExistsError(f"refusing to overwrite runtime package: {output_path}")
    output_path.parent.mkdir(parents=True, exist_ok=True)
    source_digest, source_bytes = _source_distribution_digest(source)

    with tempfile.TemporaryDirectory(
        prefix="ghidra-runtime-package-", dir=str(output_path.parent)
    ) as temp_name:
        staging = Path(temp_name) / "runtime"
        ghidra_dist = staging / "ghidra_dist"
        ghidra_dist.mkdir(parents=True)
        if source.is_dir():
            if source.name.startswith("ghidra_"):
                _copy_distribution_tree(source, ghidra_dist / source.name)
            else:
                _copy_distribution_tree(source, ghidra_dist)
        else:
            _safe_extract(source, ghidra_dist)
        ghidra_root = _trim_distribution(ghidra_dist, target)

        worker_dir = staging / "worker"
        build_worker(worker_dir)
        worker_executable = worker_dir / (
            WORKER_NAME + (".exe" if target.startswith("windows-") else "")
        )
        if not worker_executable.is_file():
            raise GhidraPackageError(
                f"standalone worker is missing: {worker_executable}"
            )
        if not target.startswith("windows-") and not os.access(
            worker_executable, os.X_OK
        ):
            raise GhidraPackageError(
                f"standalone worker is not executable: {worker_executable}"
            )
        smoke = _run_runtime_smoke(staging, ghidra_root, worker_executable)

        decompiler = (
            ghidra_root
            / "Ghidra"
            / "Features"
            / "Decompiler"
            / "os"
            / platform_dir
            / native_name
        )
        headless_name = (
            "analyzeHeadless.bat"
            if target.startswith("windows-")
            else "analyzeHeadless"
        )
        headless = ghidra_root / "support" / headless_name
        manifest: dict[str, Any] = {
            "schema": 1,
            "created_at_utc": datetime.now(timezone.utc).isoformat(),
            "kind": "offline-ghidra-runtime",
            "target": target,
            "ghidra_root": f"ghidra_dist/{ghidra_root.name}",
            "native_decompiler": decompiler.relative_to(staging).as_posix(),
            "headless_launcher": headless.relative_to(staging).as_posix(),
            "worker_executable": worker_executable.relative_to(staging).as_posix(),
            "host_python_required_at_runtime": False,
            "host_java_required_at_runtime": False,
            "smoke_test": smoke,
            "source_distribution_sha256": source_digest,
            "source_distribution_bytes": source_bytes,
            "source_distribution_format": "directory"
            if source.is_dir()
            else ("zip" if zipfile.is_zipfile(source) else "tar"),
            "native_decompiler_sha256": _sha256(decompiler),
            "files": _inventory_files(staging),
        }
        (staging / "GHIDRA_RUNTIME_MANIFEST.json").write_text(
            json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
        )
        if output_path.exists() or output_path.is_symlink():
            raise FileExistsError(
                f"refusing to overwrite runtime package: {output_path}"
            )
        os.rename(staging, output_path)
    return output_path


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--distribution",
        "--distribution-zip",
        dest="distribution",
        required=True,
        type=Path,
        help="native Ghidra .zip/.tar.gz archive or extracted ghidra_* directory",
    )
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--target", required=True, choices=sorted(TARGETS))
    args = parser.parse_args(argv)
    try:
        destination = package_runtime(args.distribution, args.output, args.target)
    except (OSError, zipfile.BadZipFile, GhidraPackageError, WorkerBuildError) as exc:
        print(f"❌ {exc}", file=sys.stderr)
        return 1
    print(f"✅ offline Ghidra runtime packaged: {destination}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
