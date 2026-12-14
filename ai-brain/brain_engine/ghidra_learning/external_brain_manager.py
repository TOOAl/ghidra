#!/usr/bin/env python3
"""
Phase 10: External Brain Manager.

Manages installation, updates, and migration of the brain to external hard drives.
Provides a complete deployment workflow:

  1. Scan for external drives
  2. Validate target drive (space, writable, filesystem)
  3. Copy brain code and state to external drive
  4. Bundle portable Python runtime
  5. Create platform-specific auto-start scripts
  6. Verify installation with smoke tests
  7. Support updates from host to external drive

Design principles:
  - Crash-safe: atomic copy, verify before delete source
  - Idempotent: re-running is safe
  - Cross-platform: Windows, macOS, Linux
  - Pure Python standard library
"""

from __future__ import annotations

import hashlib
import json
import os
import platform
import shutil
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from .external_storage import DriveInfo, DriveScanner
from .python_bundler import (
    BundlingResult,
    PortablePythonBundler,
)

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

DEFAULT_EXTERNAL_LABELS: tuple[str, ...] = (
    "brain", "ghidra", "ai", "external", "backup",
)
MIN_FREE_SPACE_GB: float = 5.0
BRAIN_SUBDIR_NAME: str = "ai-brain"
STATE_SUBDIR_NAME: str = "brain_state"


# ---------------------------------------------------------------------------
# Data models
# ---------------------------------------------------------------------------


@dataclass
class DeploymentPlan:
    """Plan for deploying the brain to an external drive."""

    source_dir: Path
    target_dir: Path
    drive_info: DriveInfo
    python_bundle: BundlingResult | None = None
    files_to_copy: list[str] = field(default_factory=list)
    files_to_exclude: tuple[str, ...] = (
        "__pycache__", ".git", ".pytest_cache", ".ruff_cache", ".mypy_cache",
        "node_modules", ".venv", "build", "dist",
    )
    estimated_size_mb: float = 0.0
    auto_start_enabled: bool = False

    def to_dict(self) -> dict[str, Any]:
        return {
            "source_dir": str(self.source_dir),
            "target_dir": str(self.target_dir),
            "drive_info": self.drive_info.to_dict(),
            "python_bundle": (
                self.python_bundle.to_dict() if self.python_bundle else None
            ),
            "files_to_copy": list(self.files_to_copy),
            "estimated_size_mb": self.estimated_size_mb,
            "auto_start_enabled": self.auto_start_enabled,
        }


@dataclass
class DeploymentResult:
    """Result of deploying the brain to an external drive."""

    success: bool
    target_dir: str
    drive_path: str
    python_executable: str | None
    launcher_script: str | None
    auto_start_installed: bool
    files_copied: int
    size_mb: float
    duration_sec: float
    errors: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "success": self.success,
            "target_dir": self.target_dir,
            "drive_path": self.drive_path,
            "python_executable": self.python_executable,
            "launcher_script": self.launcher_script,
            "auto_start_installed": self.auto_start_installed,
            "files_copied": self.files_copied,
            "size_mb": round(self.size_mb, 2),
            "duration_sec": round(self.duration_sec, 2),
            "errors": list(self.errors),
            "warnings": list(self.warnings),
        }


@dataclass
class SyncStatus:
    """Status of sync between host and external brain."""

    host_dir: str
    external_dir: str
    last_sync: float | None
    out_of_sync: bool
    differing_files: list[str]
    external_only_files: list[str]
    host_only_files: list[str]


# ---------------------------------------------------------------------------
# External Brain Manager
# ---------------------------------------------------------------------------


class ExternalBrainManager:
    """Manages brain deployment to external hard drives."""

    def __init__(
        self,
        source_dir: Path | str | None = None,
        auto_detect_drives: bool = True,
    ) -> None:
        self.source_dir = Path(source_dir or Path.cwd()).resolve()
        self.scanner = DriveScanner()
        self._auto_detect = auto_detect_drives

    # ------------------------------------------------------------------
    # Drive discovery
    # ------------------------------------------------------------------

    def find_best_drive(
        self, min_free_gb: float = MIN_FREE_SPACE_GB
    ) -> DriveInfo | None:
        """Find the best external drive for deployment."""
        best = self.scanner.find_best_external_drive()
        if best is None:
            return None
        free_gb = best.free_space / (1024 ** 3)
        if free_gb < min_free_gb:
            return None
        return best

    def list_available_drives(self) -> list[DriveInfo]:
        """List all connected external drives."""
        return self.scanner.scan_external_drives()

    # ------------------------------------------------------------------
    # Deployment planning
    # ------------------------------------------------------------------

    def plan_deployment(
        self,
        target_drive: DriveInfo | None = None,
        min_free_gb: float = MIN_FREE_SPACE_GB,
    ) -> DeploymentPlan:
        """Create a deployment plan for the target drive."""
        if target_drive is None:
            target_drive = self.find_best_drive(min_free_gb)
            if target_drive is None:
                raise RuntimeError(
                    f"No suitable external drive found (need >={min_free_gb}GB free)"
                )

        target_dir = Path(target_drive.path) / BRAIN_SUBDIR_NAME

        # Estimate size
        estimated_size = self._estimate_copy_size()

        # Bundle Python
        python_bundle: BundlingResult | None = None
        try:
            python_bundle = PortablePythonBundler(
                target_dir / "portable_python"
            ).bundle()
        except Exception:
            python_bundle = None

        return DeploymentPlan(
            source_dir=self.source_dir,
            target_dir=target_dir,
            drive_info=target_drive,
            python_bundle=python_bundle,
            estimated_size_mb=estimated_size,
        )

    def _estimate_copy_size(self) -> float:
        """Estimate the size of files to copy (MB)."""
        total = 0
        for root, dirs, files in os.walk(self.source_dir):
            # Skip excluded dirs
            dirs[:] = [
                d for d in dirs
                if d not in ("__pycache__", ".git", "node_modules", ".venv")
            ]
            for f in files:
                p = Path(root) / f
                try:
                    total += p.stat().st_size
                except Exception:
                    continue
        return total / (1024 ** 2)

    # ------------------------------------------------------------------
    # Deployment execution
    # ------------------------------------------------------------------

    def deploy(self, plan: DeploymentPlan) -> DeploymentResult:
        """Execute the deployment plan.

        Copies brain files, bundles Python, creates launchers, and verifies.
        """
        start_time = time.time()
        result = DeploymentResult(
            success=False,
            target_dir=str(plan.target_dir),
            drive_path=str(plan.drive_info.path),
            python_executable=None,
            launcher_script=None,
            auto_start_installed=False,
            files_copied=0,
            size_mb=0.0,
            duration_sec=0.0,
        )

        try:
            # 1) Create target directory
            plan.target_dir.mkdir(parents=True, exist_ok=True)

            # 2) Copy brain files
            copied = self._copy_brain_files(plan)
            result.files_copied = copied

            # 3) Use bundled Python if available
            python_exe: str | None = None
            if plan.python_bundle and plan.python_bundle.success:
                python_exe = plan.python_bundle.python_executable
                result.python_executable = python_exe

            # 4) Create launcher script
            launcher_path = self._create_launcher(plan, python_exe)
            result.launcher_script = launcher_path

            # 5) Host-level auto-start is a separate installation; only do it when
            # the deployment plan explicitly opts in (the portable default is off).
            auto_start = self._install_auto_start(plan) if plan.auto_start_enabled else False
            result.auto_start_installed = auto_start

            # 6) Create state directory
            state_dir = plan.target_dir / STATE_SUBDIR_NAME
            state_dir.mkdir(parents=True, exist_ok=True)

            # 7) Write deployment manifest
            self._write_manifest(plan, result)

            # 8) Smoke test
            smoke_ok = self._smoke_test(plan, python_exe)
            if not smoke_ok:
                result.warnings.append("Smoke test failed - installation may be incomplete")

            result.success = True
            result.size_mb = self._dir_size_mb(plan.target_dir)
            result.duration_sec = time.time() - start_time

        except Exception as e:
            result.errors.append(str(e))
            result.success = False
            result.duration_sec = time.time() - start_time

        return result

    def _copy_brain_files(self, plan: DeploymentPlan) -> int:
        """Copy brain source files to target drive."""
        copied = 0
        target = plan.target_dir

        for item in self.source_dir.iterdir():
            name = item.name
            if name in plan.files_to_exclude:
                continue

            dst = target / name
            if item.is_dir():
                shutil.copytree(item, dst, dirs_exist_ok=True)
                # Count files
                for _ in item.rglob("*"):
                    copied += 1
            else:
                shutil.copy2(item, dst)
                copied += 1

        return copied

    def _create_launcher(
        self, plan: DeploymentPlan, python_exe: str | None
    ) -> str | None:
        """Create platform-specific launcher scripts."""
        launcher_dir = plan.target_dir
        launcher_dir.mkdir(parents=True, exist_ok=True)

        system = platform.system()
        created: list[str] = []

        # Python launcher (always)
        py_launcher = launcher_dir / "launch_brain.py"
        py_exe = python_exe or sys.executable
        content = '''#!/usr/bin/env python3
"""Brain launcher for portable external hard drive deployment."""
import os
import sys
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent
os.chdir(BASE_DIR)
sys.path.insert(0, str(BASE_DIR))

from run_brain import main

if __name__ == "__main__":
    raise SystemExit(main())
'''
        py_launcher.write_text(content, encoding="utf-8")
        os.chmod(py_launcher, 0o755)
        created.append(str(py_launcher))

        # Windows batch launcher
        if system == "Windows":
            bat_launcher = launcher_dir / "start_brain.bat"
            bat_content = f'''@echo off
chcp 65001 >nul
setlocal
cd /d "%~dp0"
set "OLLAMA_MODELS=%~dp0models"
"{py_exe}" "%~dp0launch_brain.py" %*
exit /b %errorlevel%
'''
            bat_launcher.write_text(bat_content, encoding="utf-8")
            created.append(str(bat_launcher))

        # POSIX shell launcher
        else:
            sh_launcher = launcher_dir / "start_brain.sh"
            sh_content = f'''#!/usr/bin/env sh
set -eu
SCRIPT_DIR=$(CDPATH= cd -- "$(dirname -- "$0")" && pwd)
cd "$SCRIPT_DIR"
export OLLAMA_MODELS="$SCRIPT_DIR/models"
exec "{py_exe}" "$SCRIPT_DIR/launch_brain.py" "$@"
'''
            sh_launcher.write_text(sh_content, encoding="utf-8")
            os.chmod(sh_launcher, 0o755)
            created.append(str(sh_launcher))

        return created[0] if created else None

    def _install_auto_start(self, plan: DeploymentPlan) -> bool:
        """Install platform-specific auto-start for the external drive."""
        system = platform.system()
        try:
            if system == "Windows":
                return self._install_windows_autorun(plan)
            elif system == "Darwin":
                return self._install_macos_launchd(plan)
            else:
                return self._install_linux_systemd(plan)
        except Exception:
            return False

    def _install_windows_autorun(self, plan: DeploymentPlan) -> bool:
        """Create autorun.inf for Windows."""
        try:
            autorun_path = Path(plan.drive_info.path) / "autorun.inf"
            launcher = plan.target_dir / "start_brain.bat"
            content = f'''[AutoRun]
open={launcher}
action=Start AI Brain
icon=launch_brain.py
'''
            autorun_path.write_text(content, encoding="utf-8")
            return True
        except Exception:
            return False

    def _install_macos_launchd(self, plan: DeploymentPlan) -> bool:
        """Create launchd plist for macOS."""
        try:
            plist_dir = Path.home() / "Library" / "LaunchAgents"
            plist_dir.mkdir(parents=True, exist_ok=True)
            plist_path = plist_dir / "com.aibrain.external.plist"
            content = f'''<?xml version="1.0" encoding="UTF-8"?>
<!DOCTYPE plist PUBLIC "-//Apple//DTD PLIST 1.0//EN" "http://www.apple.com/DTDs/PropertyList-1.0.dtd">
<plist version="1.0">
<dict>
    <key>Label</key>
    <string>com.aibrain.external</string>
    <key>ProgramArguments</key>
    <array>
        <string>{plan.target_dir / 'start_brain.sh'}</string>
    </array>
    <key>RunAtLoad</key>
    <true/>
</dict>
</plist>
'''
            plist_path.write_text(content, encoding="utf-8")
            return True
        except Exception:
            return False

    def _install_linux_systemd(self, plan: DeploymentPlan) -> bool:
        """Create systemd user service for Linux."""
        try:
            service_dir = Path.home() / ".config" / "systemd" / "user"
            service_dir.mkdir(parents=True, exist_ok=True)
            service_path = service_dir / "aibrain-external.service"
            content = f'''[Unit]
Description=AI Brain External Drive
After=graphical-session.target

[Service]
ExecStart={plan.target_dir / 'start_brain.sh'}
WorkingDirectory={plan.target_dir}
Restart=on-failure

[Install]
WantedBy=default.target
'''
            service_path.write_text(content, encoding="utf-8")
            return True
        except Exception:
            return False

    def _write_manifest(
        self, plan: DeploymentPlan, result: DeploymentResult
    ) -> None:
        """Write deployment manifest to target drive."""
        manifest = {
            "schema": 1,
            "deployed_at": time.time(),
            "source_dir": str(plan.source_dir),
            "target_dir": str(plan.target_dir),
            "drive_info": plan.drive_info.to_dict(),
            "python_bundle": (
                plan.python_bundle.to_dict() if plan.python_bundle else None
            ),
            "result": result.to_dict(),
        }
        manifest_path = plan.target_dir / "deployment_manifest.json"
        manifest_path.write_text(
            json.dumps(manifest, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )

    def _smoke_test(
        self, plan: DeploymentPlan, python_exe: str | None
    ) -> bool:
        """Run a smoke test on the deployed brain."""
        exe = python_exe or sys.executable
        launcher = plan.target_dir / "launch_brain.py"
        if not launcher.exists():
            return False
        try:
            proc = __import__("subprocess").run(
                [exe, str(launcher), "--check-runtime"],
                capture_output=True,
                text=True,
                timeout=30,
                cwd=str(plan.target_dir),
            )
            return proc.returncode == 0
        except Exception:
            return False

    @staticmethod
    def _dir_size_mb(path: Path) -> float:
        """Calculate directory size in MB."""
        total = 0
        try:
            for f in path.rglob("*"):
                if f.is_file():
                    try:
                        total += f.stat().st_size
                    except Exception:
                        continue
        except Exception:
            pass
        return total / (1024 ** 2)

    # ------------------------------------------------------------------
    # Sync between host and external
    # ------------------------------------------------------------------

    def get_sync_status(
        self, external_dir: Path | str | None = None
    ) -> SyncStatus:
        """Compare host brain with external deployment."""
        external = Path(external_dir or self.source_dir / BRAIN_SUBDIR_NAME)

        host_files = self._list_files(self.source_dir)
        ext_files = self._list_files(external) if external.exists() else set()

        differing: list[str] = []
        for f in host_files & ext_files:
            host_hash = self._file_hash(self.source_dir / f)
            ext_hash = self._file_hash(external / f)
            if host_hash != ext_hash:
                differing.append(f)

        last_sync = None
        manifest = external / "deployment_manifest.json"
        if manifest.exists():
            try:
                data = json.loads(manifest.read_text(encoding="utf-8"))
                last_sync = data.get("deployed_at")
            except Exception:
                pass

        return SyncStatus(
            host_dir=str(self.source_dir),
            external_dir=str(external),
            last_sync=last_sync,
            out_of_sync=len(differing) > 0,
            differing_files=differing,
            external_only_files=sorted(ext_files - host_files),
            host_only_files=sorted(host_files - ext_files),
        )

    def sync_to_external(self, external_dir: Path | str) -> dict[str, Any]:
        """Sync changes from host to external deployment."""
        external = Path(external_dir)
        external.mkdir(parents=True, exist_ok=True)

        copied = 0
        updated = 0
        for f in self._list_files(self.source_dir):
            src = self.source_dir / f
            dst = external / f
            dst.parent.mkdir(parents=True, exist_ok=True)

            if not dst.exists():
                shutil.copy2(src, dst)
                copied += 1
            else:
                if self._file_hash(src) != self._file_hash(dst):
                    shutil.copy2(src, dst)
                    updated += 1

        return {"copied": copied, "updated": updated}

    # ------------------------------------------------------------------
    # Helpers
    # ------------------------------------------------------------------

    @staticmethod
    def _list_files(root: Path) -> set[str]:
        """List all files relative to root."""
        files: set[str] = set()
        if not root.exists():
            return files
        for p in root.rglob("*"):
            if p.is_file():
                rel = p.relative_to(root)
                # Skip excluded
                if any(part in rel.parts for part in ("__pycache__", ".git")):
                    continue
                files.add(str(rel))
        return files

    @staticmethod
    def _file_hash(path: Path) -> str:
        """SHA-256 hash of a file."""
        h = hashlib.sha256()
        try:
            with open(path, "rb") as f:
                for chunk in iter(lambda: f.read(8192), b""):
                    h.update(chunk)
        except Exception:
            return ""
        return h.hexdigest()


# ---------------------------------------------------------------------------
# Convenience functions
# ---------------------------------------------------------------------------


def deploy_brain_to_external(
    source_dir: Path | str | None = None,
    min_free_gb: float = MIN_FREE_SPACE_GB,
) -> DeploymentResult:
    """Deploy the brain to the best available external drive."""
    manager = ExternalBrainManager(source_dir=source_dir)
    plan = manager.plan_deployment(min_free_gb=min_free_gb)
    return manager.deploy(plan)


def create_portable_deployment(
    source_dir: Path | str | None = None,
    target_drive: DriveInfo | None = None,
) -> DeploymentResult:
    """Create a portable deployment on a specific drive."""
    manager = ExternalBrainManager(source_dir=source_dir)
    plan = manager.plan_deployment(target_drive=target_drive)
    return manager.deploy(plan)


__all__ = [
    "DeploymentPlan",
    "DeploymentResult",
    "SyncStatus",
    "ExternalBrainManager",
    "deploy_brain_to_external",
    "create_portable_deployment",
    "DEFAULT_EXTERNAL_LABELS",
    "MIN_FREE_SPACE_GB",
    "BRAIN_SUBDIR_NAME",
    "STATE_SUBDIR_NAME",
]
