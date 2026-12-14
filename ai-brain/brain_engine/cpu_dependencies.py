"""Opt-in, isolated CPU dependency bootstrap for portable brain folders.

The memory UI and bundled llama.cpp runtime use Python's standard library. This
helper prepares the optional NumPy/PyTorch workflow in an OS/architecture-specific
venv. It installs only from ``runtime/wheelhouse/cpu`` by default; network package
installation requires an explicit ``--allow-network`` flag. It never downloads a
GGUF model or native llama-server executable.
"""
from __future__ import annotations

import argparse
import os
import platform
import re
import shutil
import subprocess
import sys
import venv
from collections.abc import Callable, Sequence
from pathlib import Path

CPU_TORCH_INDEX = "https://download.pytorch.org/whl/cpu"
PYPI_INDEX = "https://pypi.org/simple"
CPU_PYTHON_MIN = (3, 11)
CPU_PYTHON_MAX_EXCLUSIVE = (3, 16)


def _platform_tag(system: str | None = None, machine: str | None = None) -> str:
    system_name = (platform.system() if system is None else system).strip().lower()
    machine_name = (platform.machine() if machine is None else machine).strip().lower()
    system_tag = re.sub(r"[^a-z0-9_-]", "_", system_name)
    machine_tag = re.sub(r"[^a-z0-9_-]", "_", machine_name)
    if not system_tag or not machine_tag:
        raise ValueError("cannot_identify_os_or_cpu_architecture")
    return f"{system_tag}-{machine_tag}"


def cpu_environment_dir(
    root: Path,
    python_version: tuple[int, int] | None = None,
    system: str | None = None,
    machine: str | None = None,
) -> Path:
    """Return the environment folder for one OS, CPU architecture, and Python."""
    root = Path(root)
    version = python_version or sys.version_info[:2]
    if (
        not isinstance(version, tuple)
        or len(version) != 2
        or any(type(part) is not int or part < 0 for part in version)
    ):
        raise ValueError("invalid_python_version")
    tag = _platform_tag(system, machine)
    return root / "runtime" / "venvs" / f"{tag}-py{version[0]}.{version[1]}"


def cpu_environment_python(
    root: Path,
    system: str | None = None,
    machine: str | None = None,
) -> Path | None:
    """Find the newest existing environment for this OS/architecture."""
    system_name = platform.system() if system is None else system
    tag = _platform_tag(system_name, machine)
    base = Path(root) / "runtime" / "venvs"
    matches = []
    for path in base.glob(f"{tag}-py*"):
        if path.is_symlink() or not path.is_dir():
            continue
        match = re.fullmatch(r".+-py(\d+)\.(\d+)", path.name)
        if match:
            matches.append(((int(match.group(1)), int(match.group(2))), path))
    for _, env_dir in sorted(matches, reverse=True):
        python = env_dir / ("Scripts/python.exe" if system_name == "Windows" else "bin/python")
        if python.is_file() and not python.is_symlink():
            return python
    return None


def _check_python_version(version: tuple[int, ...] = sys.version_info) -> None:
    if version[:2] < CPU_PYTHON_MIN or version[:2] >= CPU_PYTHON_MAX_EXCLUSIVE:
        raise ValueError("optional_CPU_dependencies_require_Python_3_11_through_3_15")


def cpu_pip_command(
    root: Path,
    allow_network: bool = False,
    python_executable: str | None = None,
    system: str | None = None,
) -> list[str]:
    """Build a CPU-pinned pip command; offline wheelhouse is the default."""
    root = Path(root)
    system_name = platform.system() if system is None else system
    if system_name not in {"Windows", "Linux", "Darwin"}:
        raise ValueError(f"unsupported_operating_system:{system_name}")
    requirements = root / "requirements-cpu.txt"
    if not requirements.is_file():
        raise FileNotFoundError("requirements-cpu.txt is missing")

    command = [
        python_executable or sys.executable,
        "-m",
        "pip",
        "install",
        "--disable-pip-version-check",
        "--only-binary=:all:",
        "--no-cache-dir",
        "--requirement",
        str(requirements),
    ]
    if allow_network:
        if system_name in {"Linux", "Windows"}:
            # The pinned +cpu local version cannot be satisfied by a general
            # accelerator-linked torch build. Other packages resolve via PyPI.
            command += ["--index-url", CPU_TORCH_INDEX, "--extra-index-url", PYPI_INDEX]
        else:
            # macOS PyPI builds are CPU-capable (and may include optional MPS).
            # The managed llama.cpp runtime itself still forces CPU execution.
            command += ["--index-url", PYPI_INDEX]
    else:
        wheelhouse = root / "runtime" / "wheelhouse" / "cpu"
        if not wheelhouse.is_dir():
            raise FileNotFoundError("offline CPU wheelhouse is missing: runtime/wheelhouse/cpu")
        command += ["--no-index", "--find-links", str(wheelhouse)]
    return command


def _python_in_environment(env_dir: Path) -> Path:
    return env_dir / ("Scripts/python.exe" if os.name == "nt" else "bin/python")


def _path_entry_exists_or_uninspectable(path: Path) -> bool:
    """Fail closed for dangling symlinks and paths hidden by permissions."""
    try:
        path.lstat()
    except FileNotFoundError:
        return False
    except OSError:
        return True
    return True


def verify_cpu_environment(
    python_executable: Path,
    runner: Callable[..., subprocess.CompletedProcess] = subprocess.run,
) -> bool:
    """Verify NumPy/Torch import and reject a CUDA-linked Torch installation."""
    code = (
        "import numpy, torch; "
        "assert torch.version.cuda is None, 'non_cpu_torch_build'; "
        "assert not torch.cuda.is_available(), 'cuda_device_available'; "
        "assert torch.tensor([1]).device.type == 'cpu', 'cpu_tensor_failed'; "
        "print(numpy.__version__)"
    )
    try:
        result = runner(
            [str(python_executable), "-c", code],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            timeout=30,
            check=False,
        )
    except (OSError, subprocess.TimeoutExpired):
        return False
    return result.returncode == 0


def prepare_cpu_environment(
    root: Path,
    allow_network: bool = False,
    runner: Callable[..., subprocess.CompletedProcess] = subprocess.run,
    environment_builder: venv.EnvBuilder | None = None,
) -> tuple[int, Path]:
    """Create a fresh per-platform venv and install CPU-compatible dependencies."""
    root = Path(root)
    _check_python_version()
    system = platform.system()
    if system not in {"Windows", "Linux", "Darwin"}:
        raise ValueError(f"unsupported_operating_system:{system}")
    env_dir = cpu_environment_dir(root)
    if _path_entry_exists_or_uninspectable(env_dir):
        if env_dir.is_symlink() or not env_dir.is_dir():
            raise FileExistsError("CPU environment path exists and is not a regular directory")
        python = _python_in_environment(env_dir)
        if verify_cpu_environment(python, runner):
            return 0, python
        raise FileExistsError("CPU environment already exists but did not pass verification; it was not changed")

    # Fail before writing a venv when offline wheels are absent.
    command = cpu_pip_command(root, allow_network=allow_network, system=system)
    builder = environment_builder or venv.EnvBuilder(with_pip=True, system_site_packages=False)
    env_dir.parent.mkdir(parents=True, exist_ok=True)
    try:
        builder.create(env_dir)
    except Exception:
        # The destination did not exist before this call, so only this partial
        # environment can be removed; no pre-existing user files are touched.
        shutil.rmtree(env_dir, ignore_errors=True)
        raise
    python = _python_in_environment(env_dir)
    command[0] = str(python)
    try:
        result = runner(command, cwd=str(root), check=False)
        if result.returncode != 0 or not verify_cpu_environment(python, runner):
            raise RuntimeError("CPU dependency installation or CPU-only verification failed")
    except Exception:
        # Only remove the newly-created environment. Existing user state is never
        # deleted or overwritten by this helper.
        shutil.rmtree(env_dir, ignore_errors=True)
        raise
    return 0, python


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Prepare optional CPU dependencies in an isolated per-platform venv."
    )
    parser.add_argument("--root", type=Path, default=Path(__file__).resolve().parents[1])
    parser.add_argument("--install", action="store_true", help="create the isolated environment")
    parser.add_argument("--allow-network", action="store_true",
                        help="allow pip to contact the configured CPU/PyPI package indexes")
    parser.add_argument("--python-path", action="store_true",
                        help="print an existing environment interpreter path, if found")
    args = parser.parse_args(argv)
    if args.python_path:
        if args.install or args.allow_network:
            parser.error("--python-path cannot be combined with installation options")
        python = cpu_environment_python(args.root)
        if python is not None:
            print(python)
        return 0
    if not args.install:
        parser.error("pass --install to prepare the optional CPU dependencies")
    try:
        _, python = prepare_cpu_environment(args.root, allow_network=args.allow_network)
    except (OSError, RuntimeError, ValueError) as exc:
        print(f"CPU dependency preparation refused: {exc}", file=sys.stderr)
        return 2
    print(f"CPU dependencies verified: {python}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
