#!/usr/bin/env python3
"""
Phase 10: Portable Python Runtime Bundler.

Detects, validates, and optionally bundles a portable Python runtime so the
brain can run from an external hard drive on any host machine without
requiring a pre-installed Python.

Design principles:
  - Zero host pollution: never modify system Python or registry
  - Cross-platform: Windows (python-embed), macOS/Linux (system Python or
    portable python-zstandard build)
  - Fail gracefully: if bundling is impossible, fall back to system Python
    with clear error messages
  - Pure Python standard library only
"""

from __future__ import annotations

import os
import platform
import shutil
import subprocess
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

MIN_PYTHON_VERSION: tuple[int, int] = (3, 10)
EMBEDDED_PYTHON_URL_TEMPLATE: str = (
    "https://www.python.org/ftp/python/{version}/Windows/"
    "windows-embed-amd64-{version}.zip"
)
DEFAULT_BUNDLE_DIR_NAME: str = "portable_python"
DEFAULT_REQUIREMENTS: tuple[str, ...] = ()  # 표준 라이브러리만 사용


# ---------------------------------------------------------------------------
# Data models
# ---------------------------------------------------------------------------


@dataclass
class PythonRuntimeInfo:
    """정보 about a detected Python runtime."""

    executable: str
    version: tuple[int, int, int]
    is_portable: bool
    is_embedded: bool
    supports_venv: bool
    notes: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "executable": self.executable,
            "version": ".".join(str(v) for v in self.version),
            "is_portable": self.is_portable,
            "is_embedded": self.is_embedded,
            "supports_venv": self.supports_venv,
            "notes": list(self.notes),
        }


@dataclass
class BundlingResult:
    """Result of attempting to bundle a portable Python runtime."""

    success: bool
    bundle_path: str | None
    python_executable: str | None
    method: str  # "system", "embedded", "portable-build", "none"
    error_message: str = ""
    details: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "success": self.success,
            "bundle_path": self.bundle_path,
            "python_executable": self.python_executable,
            "method": self.method,
            "error_message": self.error_message,
            "details": dict(self.details),
        }


# ---------------------------------------------------------------------------
# Runtime detection
# ---------------------------------------------------------------------------


class PythonRuntimeDetector:
    """Detects usable Python runtimes on the current host."""

    def __init__(self) -> None:
        self._system = platform.system()

    def detect_system_python(self) -> PythonRuntimeInfo | None:
        """Detect the currently running Python interpreter."""
        exe = sys.executable
        version = sys.version_info[:3]
        notes: list[str] = []

        if version < MIN_PYTHON_VERSION:
            notes.append(
                f"Python {'.'.join(map(str, version))} is below minimum "
                f"{'.'.join(map(str, MIN_PYTHON_VERSION))}"
            )

        is_embedded = self._is_embedded_python(exe)
        supports_venv = self._check_venv_support(exe)

        return PythonRuntimeInfo(
            executable=exe,
            version=version,
            is_portable=is_embedded,
            is_embedded=is_embedded,
            supports_venv=supports_venv,
            notes=notes,
        )

    def scan_for_portable_python(self, search_paths: list[Path] | None = None) -> list[PythonRuntimeInfo]:
        """Scan common locations for portable Python installations."""
        found: list[PythonRuntimeInfo] = []
        paths = search_paths or self._default_search_paths()

        for path in paths:
            if not path.exists():
                continue
            # Look for python.exe (Windows) or python (POSIX)
            candidates = [path / "python.exe", path / "python", path / "python3"]
            for candidate in candidates:
                if candidate.exists() and os.access(candidate, os.X_OK):
                    try:
                        result = subprocess.run(
                            [str(candidate), "--version"],
                            capture_output=True,
                            text=True,
                            timeout=10,
                        )
                        if result.returncode == 0:
                            version_str = result.stdout.strip()
                            version = self._parse_version(version_str)
                            info = PythonRuntimeInfo(
                                executable=str(candidate),
                                version=version,
                                is_portable=True,
                                is_embedded=False,
                                supports_venv=self._check_venv_support(str(candidate)),
                                notes=[f"Found at {candidate}"],
                            )
                            found.append(info)
                    except Exception:
                        continue

        return found

    def _default_search_paths(self) -> list[Path]:
        """Return platform-specific default search paths."""
        paths: list[Path] = []
        if self._system == "Windows":
            for drive in "DEFGHIJKLMNOPQRSTUVWXYZ":
                root = Path(f"{drive}:\\")
                if root.exists():
                    paths.extend([
                        root / "portable_python",
                        root / "Python",
                        root / "tools" / "python",
                    ])
            paths.extend([
                Path.home() / "AppData" / "Local" / "Programs" / "Python",
                Path.home() / "portable_python",
            ])
        else:
            paths.extend([
                Path.home() / "portable_python",
                Path("/opt/portable_python"),
                Path("/usr/local/portable_python"),
            ])
        return [p for p in paths if p.exists()]

    @staticmethod
    def _is_embedded_python(executable: str) -> bool:
        """Check if the executable is an embedded Python distribution."""
        try:
            p = Path(executable)
            return (p.parent / "python3XX._pth").exists() or (
                p.parent / "python._pth"
            ).exists()
        except Exception:
            return False

    @staticmethod
    def _check_venv_support(executable: str) -> bool:
        """Check if the Python supports venv module."""
        try:
            result = subprocess.run(
                [executable, "-c", "import venv; print('ok')"],
                capture_output=True,
                text=True,
                timeout=10,
            )
            return result.returncode == 0
        except Exception:
            return False

    @staticmethod
    def _parse_version(version_str: str) -> tuple[int, int, int]:
        """Parse a version string like 'Python 3.11.2' or '3.11.2'."""
        import re

        match = re.search(r"(\d+)\.(\d+)\.(\d+)", version_str)
        if match:
            return (int(match.group(1)), int(match.group(2)), int(match.group(3)))
        return (0, 0, 0)

    def get_best_runtime(self) -> PythonRuntimeInfo | None:
        """Return the best available Python runtime."""
        system = self.detect_system_python()
        if system and system.version[:2] >= MIN_PYTHON_VERSION:
            return system

        portables = self.scan_for_portable_python()
        for p in portables:
            if p.version[:2] >= MIN_PYTHON_VERSION:
                return p

        return None


# ---------------------------------------------------------------------------
# Bundling
# ---------------------------------------------------------------------------


class PortablePythonBundler:
    """Bundles a portable Python runtime for external hard drive deployment."""

    def __init__(self, target_dir: Path | str | None = None) -> None:
        self.target_dir = Path(target_dir or Path.cwd() / DEFAULT_BUNDLE_DIR_NAME)
        self.detector = PythonRuntimeDetector()

    def bundle(self, force: bool = False) -> BundlingResult:
        """Attempt to create a portable Python bundle.

        Returns a BundlingResult describing what was done.
        """
        self.target_dir.mkdir(parents=True, exist_ok=True)

        # 1) Check if system Python is sufficient and portable enough
        best = self.detector.get_best_runtime()
        if best is None:
            return BundlingResult(
                success=False,
                method="none",
                error_message=(
                    "No usable Python runtime found. Install Python "
                    f">={'.'.join(map(str, MIN_PYTHON_VERSION))} or place a "
                    "portable Python on the external drive."
                ),
            )

        # 2) If already bundled, skip
        bundled_exe = self._find_bundled_python()
        if bundled_exe and not force:
            return BundlingResult(
                success=True,
                bundle_path=str(self.target_dir),
                python_executable=str(bundled_exe),
                method="system",
                details={"already_bundled": True},
            )

        # 3) Copy system Python structure (portable mode)
        try:
            return self._copy_portable_python(best)
        except Exception as e:
            return BundlingResult(
                success=False,
                method="none",
                error_message=f"Bundling failed: {e}",
                details={"runtime": best.to_dict() if best else None},
            )

    def _find_bundled_python(self) -> Path | None:
        """Find a previously bundled Python executable."""
        if not self.target_dir.exists():
            return None
        candidates = list(self.target_dir.rglob("python*"))
        for c in candidates:
            if c.is_file() and os.access(c, os.X_OK):
                return c
        return None

    def _copy_portable_python(self, runtime: PythonRuntimeInfo) -> BundlingResult:
        """Copy system Python to target dir in portable mode."""
        src = Path(runtime.executable)
        dst = self.target_dir / src.name

        # Copy executable
        shutil.copy2(src, dst)
        os.chmod(dst, 0o755)

        # Copy DLLs / shared libs alongside
        src_dir = src.parent
        for item in src_dir.iterdir():
            if item.is_file() and item.suffix in (".dll", ".so", ".dylib", ".pyd"):
                shutil.copy2(item, self.target_dir / item.name)

        # Create a .pth file for isolated mode
        pth_file = self.target_dir / "brain_portable.pth"
        pth_file.write_text(
            f"import sys; sys.path.insert(0, {str(self.target_dir)!r})\n",
            encoding="utf-8",
        )

        return BundlingResult(
            success=True,
            bundle_path=str(self.target_dir),
            python_executable=str(dst),
            method="system",
            details={
                "source": str(src),
                "copied_files": len(list(self.target_dir.iterdir())),
            },
        )

    def create_launcher_script(self, brain_root: Path | str) -> str:
        """Create a launcher script that uses the bundled Python.

        Returns the path to the created launcher.
        """
        brain_root = Path(brain_root)
        launcher = self.target_dir / "launch_brain.py"

        content = '''#!/usr/bin/env python3
"""Brain launcher for portable external hard drive deployment."""
import os
import sys
from pathlib import Path

# Ensure we use the bundled Python's directory as base
BASE_DIR = Path(__file__).resolve().parent.parent
os.chdir(BASE_DIR)
sys.path.insert(0, str(BASE_DIR))

# Run the brain
from run_brain import main
if __name__ == "__main__":
    raise SystemExit(main())
'''
        launcher.write_text(content, encoding="utf-8")
        os.chmod(launcher, 0o755)
        return str(launcher)


# ---------------------------------------------------------------------------
# Convenience functions
# ---------------------------------------------------------------------------


def detect_portable_python() -> PythonRuntimeInfo | None:
    """Detect the best available Python runtime."""
    return PythonRuntimeDetector().get_best_runtime()


def bundle_portable_python(
    target_dir: Path | str | None = None,
) -> BundlingResult:
    """Bundle a portable Python runtime."""
    return PortablePythonBundler(target_dir).bundle()


def create_portable_launcher(
    brain_root: Path | str, target_dir: Path | str | None = None
) -> str:
    """Bundle Python and create a launcher script."""
    bundler = PortablePythonBundler(target_dir)
    bundler.bundle()
    return bundler.create_launcher_script(brain_root)


__all__ = [
    "PythonRuntimeInfo",
    "BundlingResult",
    "PythonRuntimeDetector",
    "PortablePythonBundler",
    "detect_portable_python",
    "bundle_portable_python",
    "create_portable_launcher",
    "MIN_PYTHON_VERSION",
    "DEFAULT_BUNDLE_DIR_NAME",
]
