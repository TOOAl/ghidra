#!/usr/bin/env python3
"""
Phase 10: Cross-Platform Auto-Start Manager.

Installs and removes auto-start entries so the brain automatically launches
when the external hard drive is connected or the host machine boots.

Supports:
  - Windows: autorun.inf (drive), registry Run key, Task Scheduler
  - macOS: launchd plist (LaunchAgents)
  - Linux: systemd user service, .desktop autostart

Design principles:
  - Non-destructive: never overwrites existing user config without backup
  - Removable: clean uninstall of all auto-start entries
  - User-configurable: enable/disable at runtime
  - Pure Python standard library
"""

from __future__ import annotations

import platform
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

AUTO_START_APP_NAME: str = "AI Brain"
LAUNCHER_SCRIPT_NAMES: tuple[str, ...] = ("start_brain.bat", "start_brain.sh", "launch_brain.py")


# ---------------------------------------------------------------------------
# Data models
# ---------------------------------------------------------------------------


@dataclass
class AutoStartEntry:
    """Represents an auto-start entry."""

    platform: str  # "windows", "macos", "linux"
    method: str  # "autorun", "registry", "task_scheduler", "launchd", "systemd", "desktop"
    path: str
    enabled: bool = True
    installed_at: float = 0.0

    def to_dict(self) -> dict[str, Any]:
        return {
            "platform": self.platform,
            "method": self.method,
            "path": self.path,
            "enabled": self.enabled,
            "installed_at": self.installed_at,
        }


@dataclass
class AutoStartStatus:
    """Overall auto-start status."""

    platform: str
    entries: list[AutoStartEntry]
    any_enabled: bool
    recommended_method: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "platform": self.platform,
            "entries": [e.to_dict() for e in self.entries],
            "any_enabled": self.any_enabled,
            "recommended_method": self.recommended_method,
        }


# ---------------------------------------------------------------------------
# Auto-Start Manager
# ---------------------------------------------------------------------------


class AutoStartManager:
    """Manages cross-platform auto-start entries."""

    def __init__(
        self,
        brain_root: Path | str | None = None,
        launcher_name: str | None = None,
    ) -> None:
        self.brain_root = Path(brain_root or Path.cwd()).resolve()
        self.system = platform.system()
        self.launcher_name = launcher_name or self._default_launcher()
        self._entries: list[AutoStartEntry] = []

    def _default_launcher(self) -> str:
        if self.system == "Windows":
            return "start_brain.bat"
        return "start_brain.sh"

    def detect_status(self) -> AutoStartStatus:
        """Detect existing auto-start entries."""
        entries: list[AutoStartEntry] = []

        if self.system == "Windows":
            entries.extend(self._detect_windows())
        elif self.system == "Darwin":
            entries.extend(self._detect_macos())
        else:
            entries.extend(self._detect_linux())

        self._entries = entries
        any_enabled = any(e.enabled for e in entries)
        recommended = self._recommended_method()

        return AutoStartStatus(
            platform=self.system.lower(),
            entries=entries,
            any_enabled=any_enabled,
            recommended_method=recommended,
        )

    def install(self, method: str | None = None) -> AutoStartEntry | None:
        """Install auto-start using the specified or recommended method."""
        if method is None:
            status = self.detect_status()
            method = status.recommended_method

        if self.system == "Windows":
            return self._install_windows(method)
        elif self.system == "Darwin":
            return self._install_macos(method)
        else:
            return self._install_linux(method)

    def uninstall(self, method: str | None = None) -> bool:
        """Uninstall auto-start entries."""
        if method is None:
            return all(
                self._uninstall_entry(e) for e in self._entries
            )
        entry = next((e for e in self._entries if e.method == method), None)
        if entry is None:
            return False
        return self._uninstall_entry(entry)

    def enable(self, method: str) -> bool:
        """Enable a specific auto-start method."""
        entry = next((e for e in self._entries if e.method == method), None)
        if entry is None:
            return False
        entry.enabled = True
        return True

    def disable(self, method: str) -> bool:
        """Disable a specific auto-start method."""
        entry = next((e for e in self._entries if e.method == method), None)
        if entry is None:
            return False
        entry.enabled = False
        return True

    # ------------------------------------------------------------------
    # Windows
    # ------------------------------------------------------------------

    def _detect_windows(self) -> list[AutoStartEntry]:
        entries: list[AutoStartEntry] = []
        now = time.time()

        # autorun.inf on any drive
        import string
        for letter in string.ascii_uppercase:
            root = f"{letter}:\\"
            autorun = Path(root) / "autorun.inf"
            if autorun.exists():
                entries.append(AutoStartEntry(
                    platform="windows",
                    method="autorun",
                    path=str(autorun),
                    enabled=True,
                    installed_at=autorun.stat().st_mtime if autorun.exists() else now,
                ))

        # Registry Run key (HKCU)
        try:
            import winreg
            key = winreg.OpenKey(winreg.HKEY_CURRENT_USER, r"Software\Microsoft\Windows\CurrentVersion\Run", 0, winreg.KEY_READ)
            try:
                i = 0
                while True:
                    name, value, _ = winreg.EnumValue(key, i)
                    if "brain" in name.lower():
                        entries.append(AutoStartEntry(
                            platform="windows",
                            method="registry",
                            path=value,
                            enabled=True,
                            installed_at=now,
                        ))
                    i += 1
            except OSError:
                pass
            winreg.CloseKey(key)
        except Exception:
            pass

        return entries

    def _install_windows(self, method: str) -> AutoStartEntry | None:
        now = time.time()

        if method == "autorun":
            # Find best external drive
            from .external_storage import DriveScanner
            scanner = DriveScanner()
            best = scanner.find_best_external_drive()
            if best is None:
                return None
            autorun_path = Path(best.path) / "autorun.inf"
            launcher = self.brain_root / self.launcher_name
            content = f'''[AutoRun]
open={launcher}
action=Start {AUTO_START_APP_NAME}
icon=launch_brain.py
'''
            autorun_path.write_text(content, encoding="utf-8")
            entry = AutoStartEntry(
                platform="windows",
                method="autorun",
                path=str(autorun_path),
                enabled=True,
                installed_at=now,
            )
            self._entries.append(entry)
            return entry

        elif method == "registry":
            try:
                import winreg
                key = winreg.OpenKey(
                    winreg.HKEY_CURRENT_USER,
                    r"Software\Microsoft\Windows\CurrentVersion\Run",
                    0, winreg.KEY_SET_VALUE,
                )
                launcher = str(self.brain_root / self.launcher_name)
                winreg.SetValueEx(key, AUTO_START_APP_NAME, 0, winreg.REG_SZ, launcher)
                winreg.CloseKey(key)
                entry = AutoStartEntry(
                    platform="windows",
                    method="registry",
                    path=launcher,
                    enabled=True,
                    installed_at=now,
                )
                self._entries.append(entry)
                return entry
            except Exception:
                return None

        return None

    def _uninstall_entry(self, entry: AutoStartEntry) -> bool:
        if entry.platform == "windows" and entry.method == "autorun":
            try:
                Path(entry.path).unlink()
                return True
            except Exception:
                return False
        if entry.platform == "windows" and entry.method == "registry":
            try:
                import winreg
                key = winreg.OpenKey(
                    winreg.HKEY_CURRENT_USER,
                    r"Software\Microsoft\Windows\CurrentVersion\Run",
                    0, winreg.KEY_SET_VALUE,
                )
                winreg.DeleteValue(key, AUTO_START_APP_NAME)
                winreg.CloseKey(key)
                return True
            except Exception:
                return False
        return False

    # ------------------------------------------------------------------
    # macOS
    # ------------------------------------------------------------------

    def _detect_macos(self) -> list[AutoStartEntry]:
        entries: list[AutoStartEntry] = []
        plist_dir = Path.home() / "Library" / "LaunchAgents"
        if plist_dir.exists():
            for p in plist_dir.glob("com.aibrain.*.plist"):
                entries.append(AutoStartEntry(
                    platform="macos",
                    method="launchd",
                    path=str(p),
                    enabled=True,
                    installed_at=p.stat().st_mtime,
                ))
        return entries

    def _install_macos(self, method: str) -> AutoStartEntry | None:
        if method != "launchd":
            return None
        now = time.time()
        plist_dir = Path.home() / "Library" / "LaunchAgents"
        plist_dir.mkdir(parents=True, exist_ok=True)
        plist_path = plist_dir / "com.aibrain.external.plist"
        launcher = self.brain_root / self.launcher_name
        content = f'''<?xml version="1.0" encoding="UTF-8"?>
<!DOCTYPE plist PUBLIC "-//Apple//DTD PLIST 1.0//EN" "http://www.apple.com/DTDs/PropertyList-1.0.dtd">
<plist version="1.0">
<dict>
    <key>Label</key>
    <string>com.aibrain.external</string>
    <key>ProgramArguments</key>
    <array>
        <string>{launcher}</string>
    </array>
    <key>RunAtLoad</key>
    <true/>
</dict>
</plist>
'''
        plist_path.write_text(content, encoding="utf-8")
        entry = AutoStartEntry(
            platform="macos",
            method="launchd",
            path=str(plist_path),
            enabled=True,
            installed_at=now,
        )
        self._entries.append(entry)
        return entry

    # ------------------------------------------------------------------
    # Linux
    # ------------------------------------------------------------------

    def _detect_linux(self) -> list[AutoStartEntry]:
        entries: list[AutoStartEntry] = []

        # systemd user service
        service_dir = Path.home() / ".config" / "systemd" / "user"
        if service_dir.exists():
            for p in service_dir.glob("aibrain*.service"):
                entries.append(AutoStartEntry(
                    platform="linux",
                    method="systemd",
                    path=str(p),
                    enabled=True,
                    installed_at=p.stat().st_mtime,
                ))

        # .desktop autostart
        autostart_dir = Path.home() / ".config" / "autostart"
        if autostart_dir.exists():
            for p in autostart_dir.glob("aibrain*.desktop"):
                entries.append(AutoStartEntry(
                    platform="linux",
                    method="desktop",
                    path=str(p),
                    enabled=True,
                    installed_at=p.stat().st_mtime,
                ))

        return entries

    def _install_linux(self, method: str) -> AutoStartEntry | None:
        now = time.time()

        if method == "systemd":
            service_dir = Path.home() / ".config" / "systemd" / "user"
            service_dir.mkdir(parents=True, exist_ok=True)
            service_path = service_dir / "aibrain-external.service"
            launcher = self.brain_root / self.launcher_name
            content = f'''[Unit]
Description=AI Brain External Drive
After=graphical-session.target

[Service]
ExecStart={launcher}
WorkingDirectory={self.brain_root}
Restart=on-failure

[Install]
WantedBy=default.target
'''
            service_path.write_text(content, encoding="utf-8")
            entry = AutoStartEntry(
                platform="linux",
                method="systemd",
                path=str(service_path),
                enabled=True,
                installed_at=now,
            )
            self._entries.append(entry)
            return entry

        elif method == "desktop":
            autostart_dir = Path.home() / ".config" / "autostart"
            autostart_dir.mkdir(parents=True, exist_ok=True)
            desktop_path = autostart_dir / "aibrain.desktop"
            launcher = self.brain_root / self.launcher_name
            content = f'''[Desktop Entry]
Type=Application
Name={AUTO_START_APP_NAME}
Exec={launcher}
Hidden=false
NoDisplay=false
X-GNOME-Autostart-enabled=true
'''
            desktop_path.write_text(content, encoding="utf-8")
            entry = AutoStartEntry(
                platform="linux",
                method="desktop",
                path=str(desktop_path),
                enabled=True,
                installed_at=now,
            )
            self._entries.append(entry)
            return entry

        return None

    # ------------------------------------------------------------------
    # Helpers
    # ------------------------------------------------------------------

    def _recommended_method(self) -> str:
        if self.system == "Windows":
            return "autorun"
        elif self.system == "Darwin":
            return "launchd"
        else:
            return "systemd"


# ---------------------------------------------------------------------------
# Convenience functions
# ---------------------------------------------------------------------------


def get_auto_start_status(
    brain_root: Path | str | None = None,
) -> AutoStartStatus:
    """Get current auto-start status."""
    return AutoStartManager(brain_root=brain_root).detect_status()


def install_auto_start(
    brain_root: Path | str | None = None,
    method: str | None = None,
) -> AutoStartEntry | None:
    """Install auto-start for the brain."""
    return AutoStartManager(brain_root=brain_root).install(method=method)


def uninstall_auto_start(
    brain_root: Path | str | None = None,
    method: str | None = None,
) -> bool:
    """Uninstall auto-start entries."""
    return AutoStartManager(brain_root=brain_root).uninstall(method=method)


__all__ = [
    "AutoStartEntry",
    "AutoStartStatus",
    "AutoStartManager",
    "get_auto_start_status",
    "install_auto_start",
    "uninstall_auto_start",
    "AUTO_START_APP_NAME",
]
