#!/usr/bin/env python3
"""Build a self-contained PyGhidra worker for one native OS/architecture.

Build on the target runner with PyInstaller, PyGhidra, JPype1, and jdk4py
installed. The output is an onedir worker containing its own Python runtime and
the jdk4py Java runtime; it does not depend on host Python/JAVA_HOME at run
time. The matching Ghidra distribution is staged separately beside ``worker/``.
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
ENTRY = ROOT / "tools" / "ghidra_facts_pyghidra.py"
WORKER_NAME = "ghidra_facts_pyghidra"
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


class WorkerBuildError(RuntimeError):
    """The standalone Ghidra worker could not be built or verified."""


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for block in iter(lambda: source.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def _version(name: str) -> str:
    try:
        return importlib.metadata.version(name)
    except importlib.metadata.PackageNotFoundError as exc:
        raise WorkerBuildError(f"build dependency is missing: {name}") from exc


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
                raise WorkerBuildError(
                    f"worker contains a missing or escaping symlink: {relative}"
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
                raise WorkerBuildError(
                    f"worker symlink must target a file or directory: {relative}"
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


def _worker_executable(worker_dir: Path) -> Path:
    return worker_dir / (WORKER_NAME + (".exe" if os.name == "nt" else ""))


def _clean_runtime_environment() -> dict[str, str]:
    env = os.environ.copy()
    for key in _HOST_RUNTIME_OVERRIDES:
        env.pop(key, None)
    return env


def build_worker(output: str | os.PathLike[str]) -> Path:
    """Build atomically to a new directory and probe its bundled dependencies."""
    if sys.version_info < (3, 11):
        raise WorkerBuildError("PyGhidra worker build requires CPython 3.11 or newer")
    if not ENTRY.is_file():
        raise WorkerBuildError(f"worker entry script is missing: {ENTRY}")
    for package in ("PyInstaller", "pyghidra", "JPype1", "jdk4py"):
        _version(package)

    requested = Path(output).expanduser()
    if requested.name in {"", ".", ".."}:
        raise WorkerBuildError("output must name a new worker directory")
    output_path = requested.parent.resolve() / requested.name
    if output_path.exists() or output_path.is_symlink():
        raise FileExistsError(f"refusing to overwrite existing worker: {output_path}")
    output_path.parent.mkdir(parents=True, exist_ok=True)

    with tempfile.TemporaryDirectory(
        prefix="ghidra-worker-build-", dir=str(output_path.parent)
    ) as temp_name:
        temp = Path(temp_name)
        command = [
            sys.executable,
            "-m",
            "PyInstaller",
            "--noconfirm",
            "--clean",
            "--onedir",
            "--console",
            "--name",
            WORKER_NAME,
            "--distpath",
            str(temp / "dist"),
            "--workpath",
            str(temp / "work"),
            "--specpath",
            str(temp / "spec"),
            "--collect-all",
            "jdk4py",
            "--collect-all",
            "pyghidra",
            "--collect-all",
            "jpype",
            "--hidden-import",
            "_jpype",
            str(ENTRY),
        ]
        try:
            result = subprocess.run(
                command,
                cwd=ROOT,
                capture_output=True,
                text=True,
                timeout=1800,
                check=False,
            )
        except subprocess.TimeoutExpired as exc:
            raise WorkerBuildError(
                "PyInstaller worker build timed out after 30 minutes"
            ) from exc
        if result.returncode != 0:
            detail = (result.stdout + "\n" + result.stderr).strip()[-8000:]
            raise WorkerBuildError(
                f"PyInstaller worker build failed (rc={result.returncode}):\n{detail}"
            )

        built = temp / "dist" / WORKER_NAME
        executable = _worker_executable(built)
        if not executable.is_file():
            raise WorkerBuildError(f"PyInstaller output is incomplete: {executable}")
        staging = temp / "package" / WORKER_NAME
        staging.parent.mkdir(parents=True)
        shutil.copytree(built, staging, symlinks=True)

        executable = _worker_executable(staging)
        if os.name != "nt":
            executable.chmod(executable.stat().st_mode | 0o111)
        env = _clean_runtime_environment()
        env["GHIDRA_WORKER_SELFTEST"] = "1"
        try:
            probe = subprocess.run(
                [str(executable), "--health"],
                cwd=staging,
                env=env,
                capture_output=True,
                text=True,
                timeout=180,
                check=False,
            )
        except (OSError, subprocess.TimeoutExpired) as exc:
            raise WorkerBuildError(
                f"standalone worker could not start: {type(exc).__name__}"
            ) from exc
        if probe.returncode != 0:
            detail = (probe.stderr or probe.stdout).strip()[-2000:]
            raise WorkerBuildError(
                "standalone worker dependency probe failed: "
                f"{detail or probe.returncode}"
            )
        try:
            receipt = json.loads(probe.stdout)
        except json.JSONDecodeError as exc:
            raise WorkerBuildError(
                "standalone worker returned invalid health JSON"
            ) from exc
        if (
            not isinstance(receipt, dict)
            or receipt.get("ok") is not True
            or not receipt.get("java_home")
        ):
            raise WorkerBuildError(
                "standalone worker did not confirm bundled JRE and bridges"
            )

        manifest: dict[str, Any] = {
            "schema": 1,
            "created_at_utc": datetime.now(timezone.utc).isoformat(),
            "kind": "self-contained-pyghidra-worker",
            "target": {
                "os": platform.system().lower(),
                "architecture": platform.machine().lower(),
                "python_build_version": platform.python_version(),
            },
            "host_python_required_at_runtime": False,
            "host_java_required_at_runtime": False,
            "health_probe": {
                "ok": True,
                "bundled_jre": True,
                "jpype_version": receipt.get("jpype"),
            },
            "packages": {
                name: _version(name)
                for name in ("PyInstaller", "pyghidra", "JPype1", "jdk4py")
            },
            "files": _inventory_files(staging),
        }
        (staging / "WORKER_MANIFEST.json").write_text(
            json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
        )
        if output_path.exists() or output_path.is_symlink():
            raise FileExistsError(
                f"refusing to overwrite existing worker: {output_path}"
            )
        os.rename(staging, output_path)

    print(f"✅ self-contained PyGhidra worker: {output_path}")
    print(f"   target: {manifest['target']['os']}/{manifest['target']['architecture']}")
    print(f"   files: {len(manifest['files'])} · JRE: bundled")
    return output_path


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args(argv)
    try:
        build_worker(args.output)
    except (OSError, WorkerBuildError) as exc:
        print(f"❌ {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
