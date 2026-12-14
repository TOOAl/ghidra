#!/usr/bin/env python3
"""Stage a relocatable CPython distribution for one native target platform.

Use an already-extracted, self-contained CPython installation (for example an
official ``python-build-standalone`` install-only archive). This script never
copies the build host's ``sys.prefix`` and never downloads an interpreter.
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
import tempfile
from datetime import datetime, timezone
from pathlib import Path, PureWindowsPath
from typing import Any

TARGETS = {
    "windows-x86_64": (
        "Windows",
        {"amd64", "x86_64"},
        ("python.exe", "bin/python.exe"),
    ),
    "macos-x86_64": (
        "Darwin",
        {"x86_64", "amd64"},
        ("bin/python3", "bin/python", "bin/python3.11"),
    ),
    "macos-arm64": (
        "Darwin",
        {"arm64", "aarch64"},
        ("bin/python3", "bin/python", "bin/python3.11"),
    ),
    "linux-x86_64": (
        "Linux",
        {"x86_64", "amd64"},
        ("bin/python3", "bin/python", "bin/python3.11"),
    ),
    "linux-arm64": (
        "Linux",
        {"arm64", "aarch64"},
        ("bin/python3", "bin/python", "bin/python3.11"),
    ),
}
_ENV_OVERRIDES = (
    "PYTHONHOME",
    "PYTHONPATH",
    "PYTHONEXECUTABLE",
    "PYTHONUSERBASE",
    "PYTHONSTARTUP",
    "PYTHONNOUSERSITE",
    "VIRTUAL_ENV",
    "CONDA_PREFIX",
)
_PROBE_CODE = (
    "import json, platform, sys, sysconfig; "
    "print(json.dumps({'implementation': platform.python_implementation(), "
    "'version': list(sys.version_info[:3]), 'machine': platform.machine(), "
    "'executable': sys.executable, 'prefix': sys.prefix, "
    "'base_prefix': sys.base_prefix, 'soabi': sysconfig.get_config_var('SOABI')}))"
)


class PythonRuntimePackageError(RuntimeError):
    """The supplied standalone Python tree is not a relocatable target runtime."""


def _normalize_machine(machine: str) -> str:
    return {
        "amd64": "x86_64",
        "x64": "x86_64",
        "aarch64": "arm64",
        "arm64": "arm64",
    }.get(machine.strip().lower(), machine.strip().lower())


def _validate_target(target: str) -> tuple[str, set[str], tuple[str, ...]]:
    if target not in TARGETS:
        raise PythonRuntimePackageError(f"unsupported Python runtime target: {target}")
    system, machines, executable_candidates = TARGETS[target]
    machine = platform.machine().lower()
    if platform.system() != system or machine not in machines:
        raise PythonRuntimePackageError(
            f"must package {target} natively; "
            f"this runner is {platform.system()}/{machine}"
        )
    return system, machines, executable_candidates


def _find_interpreter(root: Path, target: str) -> tuple[Path, Path]:
    candidates = TARGETS[target][2]
    possible_roots = [root]
    nested = root / "python"
    if nested.is_dir() and not nested.is_symlink():
        possible_roots.append(nested)
    for home in possible_roots:
        for relative in candidates:
            candidate = home / Path(relative)
            try:
                if candidate.is_file() and (
                    target.startswith("windows-") or os.access(candidate, os.X_OK)
                ):
                    return home, candidate
            except OSError:
                continue
    expected = ", ".join(candidates)
    raise PythonRuntimePackageError(
        f"standalone Python executable not found under {root}; "
        f"expected one of: {expected}"
    )


def _validate_tree(root: Path) -> Path:
    if root.is_symlink():
        raise PythonRuntimePackageError(
            f"Python runtime source must not be a symlink: {root}"
        )
    try:
        resolved = root.resolve(strict=True)
    except OSError as exc:
        raise PythonRuntimePackageError(
            f"Python runtime source does not exist: {root}"
        ) from exc
    if not resolved.is_dir():
        raise PythonRuntimePackageError(
            f"Python runtime source is not a directory: {root}"
        )

    for current, directory_names, filenames in os.walk(resolved, followlinks=False):
        current_path = Path(current)
        for name in (*directory_names, *filenames):
            item = current_path / name
            if item.is_symlink():
                raw_target = os.readlink(item)
                windows_target = PureWindowsPath(raw_target)
                if (
                    Path(raw_target).is_absolute()
                    or windows_target.is_absolute()
                    or windows_target.drive
                ):
                    raise PythonRuntimePackageError(
                        f"absolute symlink in Python runtime source: {item}"
                    )
                try:
                    item.resolve(strict=True).relative_to(resolved)
                except (OSError, RuntimeError, ValueError) as exc:
                    raise PythonRuntimePackageError(
                        f"Python runtime symlink escapes or is broken: {item}"
                    ) from exc
            elif item.is_dir():
                continue
            elif item.is_file():
                mode = item.stat().st_mode
                if not stat.S_ISREG(mode):
                    raise PythonRuntimePackageError(f"non-regular runtime file: {item}")
            else:
                raise PythonRuntimePackageError(f"unsupported runtime entry: {item}")
    return resolved


def _inventory_files(root: Path) -> list[dict[str, Any]]:
    inventory: list[dict[str, Any]] = []
    resolved_root = root.resolve(strict=True)
    for path in sorted(root.rglob("*")):
        relative = path.relative_to(root).as_posix()
        if path.is_symlink():
            try:
                path.resolve(strict=True).relative_to(resolved_root)
            except (OSError, RuntimeError, ValueError) as exc:
                raise PythonRuntimePackageError(
                    f"staged Python runtime contains an invalid symlink: {relative}"
                ) from exc
            inventory.append({"path": relative, "symlink_target": os.readlink(path)})
        elif path.is_file():
            digest = hashlib.sha256()
            with path.open("rb") as source:
                for block in iter(lambda: source.read(1 << 20), b""):
                    digest.update(block)
            inventory.append(
                {
                    "path": relative,
                    "bytes": path.stat().st_size,
                    "sha256": digest.hexdigest(),
                }
            )
    return inventory


def _probe_runtime(
    executable: Path,
    python_home: Path,
    target: str,
    workspace: Path,
) -> dict[str, Any]:
    workspace.mkdir(parents=True, exist_ok=True)
    empty_path = workspace / "empty-path"
    empty_path.mkdir(exist_ok=True)
    isolated_home = workspace / "home"
    isolated_home.mkdir(exist_ok=True)
    env = os.environ.copy()
    for key in _ENV_OVERRIDES:
        env.pop(key, None)
    env.update(
        {
            "PYTHONHOME": str(python_home),
            "HOME": str(isolated_home),
            "USERPROFILE": str(isolated_home),
            "APPDATA": str(isolated_home / "AppData" / "Roaming"),
            "LOCALAPPDATA": str(isolated_home / "AppData" / "Local"),
            "PATH": str(empty_path),
            "TMPDIR": str(workspace),
            "TEMP": str(workspace),
            "TMP": str(workspace),
        }
    )
    try:
        probe = subprocess.run(
            [str(executable), "-c", _PROBE_CODE],
            cwd=workspace,
            env=env,
            capture_output=True,
            text=True,
            timeout=45,
            check=False,
        )
    except (OSError, subprocess.TimeoutExpired) as exc:
        raise PythonRuntimePackageError(
            f"standalone interpreter failed to start: {type(exc).__name__}"
        ) from exc
    if probe.returncode != 0:
        detail = ((probe.stderr or "") + "\n" + (probe.stdout or "")).strip()[-2000:]
        raise PythonRuntimePackageError(
            f"standalone interpreter probe failed (rc={probe.returncode}): {detail}"
        )
    try:
        receipt = json.loads(probe.stdout.strip().splitlines()[-1])
    except (IndexError, json.JSONDecodeError) as exc:
        raise PythonRuntimePackageError(
            "standalone interpreter returned invalid probe JSON"
        ) from exc

    expected_machine = _normalize_machine(platform.machine())
    actual_machine = _normalize_machine(str(receipt.get("machine", "")))
    root_resolved = python_home.resolve(strict=True)
    try:
        Path(receipt["executable"]).resolve(strict=True).relative_to(root_resolved)
        Path(receipt["prefix"]).resolve(strict=True).relative_to(root_resolved)
        Path(receipt["base_prefix"]).resolve(strict=True).relative_to(root_resolved)
    except (KeyError, OSError, RuntimeError, ValueError) as exc:
        raise PythonRuntimePackageError(
            "standalone interpreter still points outside its staged Python directory"
        ) from exc
    version = receipt.get("version")
    if (
        receipt.get("implementation") != "CPython"
        or not isinstance(version, list)
        or tuple(version[:2]) < (3, 10)
        or actual_machine != expected_machine
    ):
        raise PythonRuntimePackageError(
            "standalone interpreter must be CPython 3.10+ "
            "for the native target architecture"
        )
    return {
        "passed": True,
        "implementation": "CPython",
        "version": ".".join(str(part) for part in version),
        "architecture": actual_machine,
        "soabi": receipt.get("soabi"),
        "sys_prefix_inside_runtime": True,
        "relocated_runtime_probe": True,
        "host_python_and_site_paths_required": False,
        "host_path_search_required": False,
    }


def package_python_runtime(
    python_home: str | os.PathLike[str],
    output: str | os.PathLike[str],
    target: str,
) -> Path:
    """Validate, relocate, and publish a standalone CPython tree."""
    _validate_target(target)
    requested_home = Path(python_home).expanduser()
    source_root = _validate_tree(requested_home)
    source_home, source_executable = _find_interpreter(source_root, target)
    requested_output = Path(output).expanduser()
    if requested_output.name in {"", ".", ".."}:
        raise PythonRuntimePackageError(
            "output must name a new Python runtime directory"
        )
    output_path = requested_output.parent.resolve() / requested_output.name
    if output_path == source_root or source_root in output_path.parents:
        raise PythonRuntimePackageError(
            "Python runtime output must be outside the supplied source directory"
        )
    if output_path.exists() or output_path.is_symlink():
        raise FileExistsError(f"refusing to overwrite Python runtime: {output_path}")
    output_path.parent.mkdir(parents=True, exist_ok=True)

    with tempfile.TemporaryDirectory(
        prefix="python-runtime-package-", dir=str(output_path.parent)
    ) as temp_name:
        staging_parent = Path(temp_name)
        staging = staging_parent / "runtime"
        shutil.copytree(source_home, staging, symlinks=True, copy_function=shutil.copy2)
        relative_executable = source_executable.relative_to(source_home)
        staged_executable = staging / relative_executable
        _inventory_files(staging)
        _probe_runtime(
            staged_executable,
            staging,
            target,
            staging_parent / "probe-before-relocation",
        )

        relocated = staging_parent / "relocated"
        os.rename(staging, relocated)
        relocated_executable = relocated / relative_executable
        probe = _probe_runtime(
            relocated_executable,
            relocated,
            target,
            staging_parent / "probe-after-relocation",
        )
        manifest: dict[str, Any] = {
            "schema": 1,
            "created_at_utc": datetime.now(timezone.utc).isoformat(),
            "kind": "relocatable-standalone-cpython-runtime",
            "target": target,
            "python_executable": relative_executable.as_posix(),
            "host_python_required_at_runtime": False,
            "host_package_install_required_for_interpreter": False,
            "probe": probe,
            "source_directory_name": source_root.name,
            "files": _inventory_files(relocated),
        }
        (relocated / "PYTHON_RUNTIME_MANIFEST.json").write_text(
            json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
        )
        if output_path.exists() or output_path.is_symlink():
            raise FileExistsError(
                f"refusing to overwrite Python runtime: {output_path}"
            )
        os.rename(relocated, output_path)
    return output_path


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--python-home",
        required=True,
        type=Path,
        help="root directory of an extracted self-contained CPython installation",
    )
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--target", required=True, choices=sorted(TARGETS))
    args = parser.parse_args(argv)
    try:
        destination = package_python_runtime(args.python_home, args.output, args.target)
    except (OSError, PythonRuntimePackageError) as exc:
        print(f"❌ {exc}", file=sys.stderr)
        return 1
    print(f"✅ relocatable CPython runtime: {destination}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
