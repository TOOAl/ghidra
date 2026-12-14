"""Resolve the writable root and temporary directory for source and frozen runs.

The frozen distribution is a PyInstaller ``onedir`` tree. Its executable sits
beside the writable state/model/runtime folders, while Python modules are under
PyInstaller's private contents directory. Never use that private directory as
writable application data.
"""
from __future__ import annotations

import os
import secrets
import sys
import tempfile
from pathlib import Path


class PortablePathError(RuntimeError):
    """Raised when a portable runtime cannot keep its writable files on-drive."""


def application_root(source_file: str | os.PathLike[str]) -> Path:
    """Return the shared writable data root or the app/source root.

    Multi-OS drive packages keep one shared state/vault/models tree beside
    ``apps/`` while each OS has its own frozen executable. Their root launcher
    sets ``AI_BRAIN_DATA_ROOT`` so every native app reads and writes the same
    data on the external volume.
    """
    configured_root = os.environ.get("AI_BRAIN_DATA_ROOT", "").strip()
    if configured_root:
        candidate = Path(os.path.expandvars(configured_root)).expanduser()
        try:
            resolved = candidate.resolve(strict=True)
        except OSError as exc:
            raise PortablePathError(
                f"cannot resolve AI_BRAIN_DATA_ROOT: {candidate}"
            ) from exc
        if not resolved.is_dir():
            raise PortablePathError(
                f"AI_BRAIN_DATA_ROOT is not a directory: {resolved}"
            )
        return resolved
    if getattr(sys, "frozen", False):
        executable = Path(sys.executable)
        try:
            executable_dir = executable.resolve(strict=True).parent
        except OSError as exc:
            raise PortablePathError(
                "cannot resolve the frozen application executable"
            ) from exc
        # Directly opening a native app nested at apps/<tag>/AI_Brain still
        # resolves the same shared data root as the top-level drive launcher.
        if (
            executable_dir.name == "AI_Brain"
            and executable_dir.parent.parent.name == "apps"
        ):
            return executable_dir.parent.parent.parent
        return executable_dir
    resolved_source = Path(source_file).resolve()
    for parent in resolved_source.parents:
        if parent.name == "brain_engine":
            return parent.parent
    return resolved_source.parent


def application_package_root(source_file: str | os.PathLike[str]) -> Path:
    """Return the read-only code/assets root, distinct from shared drive data.

    Frozen builds may keep their executable under ``apps/<tag>/AI_Brain`` while
    ``AI_BRAIN_DATA_ROOT`` points to the drive root. Static assets such as the web
    UI remain beside the native app; writable memories/models stay at the shared
    root resolved by :func:`application_root`.
    """
    if getattr(sys, "frozen", False):
        try:
            return Path(sys.executable).resolve(strict=True).parent
        except OSError as exc:
            raise PortablePathError(
                "cannot resolve the frozen application asset directory"
            ) from exc
    resolved_source = Path(source_file).resolve()
    for parent in resolved_source.parents:
        if parent.name == "brain_engine":
            return parent.parent
    return resolved_source.parent


def configure_portable_temp(
    root: str | os.PathLike[str], *, frozen: bool | None = None
) -> Path | None:
    """Keep temporary files on the application drive for frozen deployments.

    Source/development runs retain the host's normal temp policy. In the frozen
    build, CPU runtime profiles and libraries that use ``tempfile`` must live
    under ``<app-root>/runtime/tmp`` rather than under the host's TEMP/TMPDIR.
    Existing symlink paths are rejected so this setting cannot silently point
    back to a host directory.
    """
    if frozen is None:
        frozen = bool(getattr(sys, "frozen", False))
    if not frozen:
        return None

    app_root = Path(root).resolve()
    runtime_dir = app_root / "runtime"
    temp_dir = runtime_dir / "tmp"
    for path in (runtime_dir, temp_dir):
        try:
            path.lstat()
        except FileNotFoundError:
            continue
        except OSError as exc:
            raise PortablePathError(f"cannot inspect portable path: {path}") from exc
        if path.is_symlink():
            raise PortablePathError(f"refusing symlink for portable path: {path}")
        if not path.is_dir():
            raise PortablePathError(f"portable path is not a directory: {path}")

    try:
        temp_dir.mkdir(parents=True, exist_ok=True)
        resolved_temp = temp_dir.resolve(strict=True)
        resolved_temp.relative_to(app_root)
        # Fail early on read-only or full external drives before any service starts.
        probe = temp_dir / f".write-probe-{secrets.token_hex(8)}"
        with probe.open("xb"):
            pass
        probe.unlink()
    except (OSError, ValueError) as exc:
        raise PortablePathError(
            "the portable app drive must be writable; temporary files are kept "
            f"under {temp_dir}"
        ) from exc

    temp_value = str(resolved_temp)
    for variable in ("TMPDIR", "TEMP", "TMP"):
        os.environ[variable] = temp_value
    tempfile.tempdir = temp_value

    # If an explicitly staged CPU runtime has adjacent shared libraries, prefer
    # those for the managed child process without invoking a host-installed tool.
    library_directories = [
        runtime_dir,
        runtime_dir / "lib",
        runtime_dir / "bin",
        app_root / "_internal",
    ]
    library_directories = [str(path) for path in library_directories if path.is_dir()]
    if library_directories:
        if os.name == "nt":
            variable = "PATH"
            system_root = os.environ.get("SystemRoot") or os.environ.get("WINDIR")
            if system_root:
                system32 = str(Path(system_root) / "System32")
                if system32 not in library_directories:
                    library_directories.append(system32)
        elif sys.platform == "darwin":
            variable = "DYLD_LIBRARY_PATH"
        else:
            variable = "LD_LIBRARY_PATH"
        # Do not inherit an unrelated host toolchain or Python installation.
        # OS system libraries remain available through the platform loader.
        os.environ[variable] = os.pathsep.join(library_directories)
    if os.name != "nt":
        os.environ["PATH"] = os.pathsep.join(library_directories)
    return resolved_temp


__all__ = [
    "PortablePathError",
    "application_package_root",
    "application_root",
    "configure_portable_temp",
]
