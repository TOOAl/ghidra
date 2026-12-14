"""Phase 5: External storage integration and persistence module.

Provides external hard drive scanning, mount detection, and knowledge
persistence (save/load). Uses only Python standard library. Designed with
plugin-style architecture for extensibility.

Design principles:
  - Abstract base classes (ABC) for interface separation (extensibility)
  - Configuration-driven behavior (minimize hardcoding)
  - Plugin-style: new storage backends can be added easily
"""

from __future__ import annotations

import hashlib
import json
import os
import platform
import time
from abc import ABC, abstractmethod
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

DEFAULT_MOUNT_POINTS: list[str] = [
    "/media",   # Linux
    "/mnt",     # Linux
    "/Volumes", # macOS
]

DEFAULT_EXTERNAL_LABELS: tuple[str, ...] = (
    "brain", "ghidra", "ai", "external", "backup",
)

DEFAULT_KNOWLEDGE_DIR_NAME: str = "brain_knowledge"
DEFAULT_STATE_DIR_NAME: str = "brain_state"


# ---------------------------------------------------------------------------
# Data models
# ---------------------------------------------------------------------------


@dataclass
class DriveInfo:
    """Information about a detected drive."""

    path: str
    label: str | None = None
    filesystem: str | None = None
    total_space: int = 0
    free_space: int = 0
    is_external: bool = False
    is_writable: bool = False
    mount_time: float = 0.0

    def to_dict(self) -> dict[str, Any]:
        return {
            "path": self.path,
            "label": self.label,
            "filesystem": self.filesystem,
            "total_space": self.total_space,
            "free_space": self.free_space,
            "is_external": self.is_external,
            "is_writable": self.is_writable,
            "mount_time": self.mount_time,
        }


@dataclass
class KnowledgeEntry:
    """A knowledge entry persisted to external storage."""

    key: str
    value: Any
    category: str
    version: str = "1.0"
    timestamp: float = field(default_factory=time.time)
    checksum: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {
            "key": self.key,
            "value": self.value,
            "category": self.category,
            "version": self.version,
            "timestamp": self.timestamp,
            "checksum": self.checksum,
        }

    @staticmethod
    def from_dict(d: dict[str, Any]) -> KnowledgeEntry:
        return KnowledgeEntry(
            key=d.get("key", ""),
            value=d.get("value"),
            category=d.get("category", "general"),
            version=d.get("version", "1.0"),
            timestamp=d.get("timestamp", time.time()),
            checksum=d.get("checksum", ""),
        )


# ---------------------------------------------------------------------------
# Abstract base classes (extensibility)
# ---------------------------------------------------------------------------


class StorageBackend(ABC):
    """Abstract base class for storage backends.

    To add new storage types (cloud, network drive, etc.), subclass this
    and implement the abstract methods.
    """

    @abstractmethod
    def save(self, key: str, data: Any, category: str = "general") -> bool:
        """Save data."""
        raise NotImplementedError

    @abstractmethod
    def load(self, key: str, category: str = "general") -> Any | None:
        """Load data."""
        raise NotImplementedError

    @abstractmethod
    def exists(self, key: str, category: str = "general") -> bool:
        """Check if key exists."""
        raise NotImplementedError

    @abstractmethod
    def list_keys(self, category: str = "general") -> list[str]:
        """List all keys in a category."""
        raise NotImplementedError

    @abstractmethod
    def delete(self, key: str, category: str = "general") -> bool:
        """Delete data."""
        raise NotImplementedError


# ---------------------------------------------------------------------------
# File system storage backend (default implementation)
# ---------------------------------------------------------------------------


class FileSystemBackend(StorageBackend):
    """Local file system based storage backend.

    Persists knowledge to an external hard drive as JSON files.
    """

    def __init__(self, base_dir: Path | str) -> None:
        self.base_dir = Path(base_dir)
        self.base_dir.mkdir(parents=True, exist_ok=True)

    def _category_dir(self, category: str) -> Path:
        d = self.base_dir / category
        d.mkdir(parents=True, exist_ok=True)
        return d

    def _safe_key(self, key: str) -> str:
        """Convert key to a safe file name."""
        return hashlib.sha256(key.encode("utf-8")).hexdigest()[:16] + ".json"

    def save(self, key: str, data: Any, category: str = "general") -> bool:
        try:
            serialized = json.dumps(data, ensure_ascii=False, sort_keys=True)
            entry = KnowledgeEntry(
                key=key,
                value=data,
                category=category,
                checksum=hashlib.sha256(serialized.encode("utf-8")).hexdigest(),
            )
            path = self._category_dir(category) / self._safe_key(key)
            path.write_text(
                json.dumps(entry.to_dict(), ensure_ascii=False, indent=2),
                encoding="utf-8",
            )
            return True
        except Exception:
            return False

    def load(self, key: str, category: str = "general") -> Any | None:
        try:
            path = self._category_dir(category) / self._safe_key(key)
            if not path.exists():
                return None
            raw = json.loads(path.read_text(encoding="utf-8"))
            entry = KnowledgeEntry.from_dict(raw)
            expected = hashlib.sha256(
                json.dumps(entry.value, ensure_ascii=False, sort_keys=True).encode("utf-8")
            ).hexdigest()
            if entry.checksum and entry.checksum != expected:
                return None
            return entry.value
        except Exception:
            return None

    def exists(self, key: str, category: str = "general") -> bool:
        return (self._category_dir(category) / self._safe_key(key)).exists()

    def list_keys(self, category: str = "general") -> list[str]:
        cat_dir = self._category_dir(category)
        keys: list[str] = []
        for p in cat_dir.glob("*.json"):
            try:
                entry = KnowledgeEntry.from_dict(
                    json.loads(p.read_text(encoding="utf-8"))
                )
                keys.append(entry.key)
            except Exception:
                continue
        return keys

    def delete(self, key: str, category: str = "general") -> bool:
        try:
            path = self._category_dir(category) / self._safe_key(key)
            if path.exists():
                path.unlink()
                return True
            return False
        except Exception:
            return False


# ---------------------------------------------------------------------------
# Drive scanner
# ---------------------------------------------------------------------------


class DriveScanner:
    """Scans connected drives and identifies external drives.

    Handles different mount points per OS. New scan strategies can be
    added in a plugin style.
    """

    def __init__(self, mount_points: list[str] | None = None) -> None:
        self.mount_points = mount_points or list(DEFAULT_MOUNT_POINTS)
        self._system = platform.system()

    def scan_drives(self) -> list[DriveInfo]:
        """Return information about all connected drives."""
        drives: list[DriveInfo] = []
        if self._system == "Windows":
            drives.extend(self._scan_windows())
        elif self._system == "Darwin":
            drives.extend(self._scan_macos())
        else:
            drives.extend(self._scan_linux())
        return drives

    def scan_external_drives(self) -> list[DriveInfo]:
        """Return only external writable drives."""
        all_drives = self.scan_drives()
        return [d for d in all_drives if d.is_external and d.is_writable]

    def find_best_external_drive(
        self, preferred_labels: tuple[str, ...] = DEFAULT_EXTERNAL_LABELS
    ) -> DriveInfo | None:
        """Return the best external drive based on label match and free space."""
        externals = self.scan_external_drives()
        if not externals:
            return None

        def score(d: DriveInfo) -> tuple[int, int]:
            label_score = 0
            if d.label:
                for i, pref in enumerate(preferred_labels):
                    if pref.lower() in d.label.lower():
                        label_score = len(preferred_labels) - i
                        break
            return (label_score, d.free_space)

        return max(externals, key=score)

    # ------------------------------------------------------------------
    # OS-specific implementations (internal)
    # ------------------------------------------------------------------

    def _scan_windows(self) -> list[DriveInfo]:
        import ctypes
        import string

        drives: list[DriveInfo] = []
        for letter in string.ascii_uppercase:
            root = f"{letter}:\\"
            if os.path.exists(root):
                try:
                    free = ctypes.c_ulonglong(0)
                    total = ctypes.c_ulonglong(0)
                    ctypes.windll.kernel32.GetDiskFreeSpaceExW(
                        ctypes.c_wchar_p(root), None, ctypes.byref(total),
                        ctypes.byref(free),
                    )
                    label = ctypes.create_unicode_buffer(255)
                    ctypes.windll.kernel32.GetVolumeInformationW(
                        ctypes.c_wchar_p(root), label, 255, None, None, None, None, 0,
                    )
                    drives.append(
                        DriveInfo(
                            path=root,
                            label=label.value or None,
                            filesystem="NTFS/FAT",
                            total_space=total.value,
                            free_space=free.value,
                            is_external=letter not in ("C",),
                            is_writable=os.access(root, os.W_OK),
                            mount_time=time.time(),
                        )
                    )
                except Exception:
                    continue
        return drives

    def _scan_macos(self) -> list[DriveInfo]:
        drives: list[DriveInfo] = []
        for mp in self.mount_points:
            mp_path = Path(mp)
            if not mp_path.exists():
                continue
            for entry in mp_path.iterdir():
                if entry.is_dir():
                    try:
                        stat = os.statvfs(entry)
                        drives.append(
                            DriveInfo(
                                path=str(entry),
                                label=entry.name,
                                filesystem="APFS/HFS",
                                total_space=stat.f_blocks * stat.f_frsize,
                                free_space=stat.f_bavail * stat.f_frsize,
                                is_external=True,
                                is_writable=os.access(entry, os.W_OK),
                                mount_time=time.time(),
                            )
                        )
                    except Exception:
                        continue
        return drives

    def _scan_linux(self) -> list[DriveInfo]:
        drives: list[DriveInfo] = []
        try:
            with open("/proc/mounts", encoding="utf-8") as f:
                mounts = f.readlines()
        except Exception:
            mounts = []

        seen: set[str] = set()
        for line in mounts:
            parts = line.split()
            if len(parts) < 3:
                continue
            device, mountpoint, fstype = parts[0], parts[1], parts[2]
            if mountpoint in seen:
                continue
            seen.add(mountpoint)
            if mountpoint == "/":
                continue
            try:
                stat = os.statvfs(mountpoint)
                is_external = not mountpoint.startswith(("/boot", "/efi"))
                drives.append(
                    DriveInfo(
                        path=mountpoint,
                        label=device,
                        filesystem=fstype,
                        total_space=stat.f_blocks * stat.f_frsize,
                        free_space=stat.f_bavail * stat.f_frsize,
                        is_external=is_external,
                        is_writable=os.access(mountpoint, os.W_OK),
                        mount_time=time.time(),
                    )
                )
            except Exception:
                continue

        for mp in self.mount_points:
            mp_path = Path(mp)
            if mp_path.exists() and str(mp_path) not in seen:
                for entry in mp_path.iterdir():
                    if entry.is_dir() and str(entry) not in seen:
                        try:
                            stat = os.statvfs(entry)
                            drives.append(
                                DriveInfo(
                                    path=str(entry),
                                    label=entry.name,
                                    filesystem="unknown",
                                    total_space=stat.f_blocks * stat.f_frsize,
                                    free_space=stat.f_bavail * stat.f_frsize,
                                    is_external=True,
                                    is_writable=os.access(entry, os.W_OK),
                                    mount_time=time.time(),
                                )
                            )
                        except Exception:
                            continue
        return drives


# ---------------------------------------------------------------------------
# Mount monitor (polling-based, extensible)
# ---------------------------------------------------------------------------


class MountMonitor:
    """Detects drive connect/disconnect events.

    Polling-based implementation; can be replaced with watchdog etc.
    """

    def __init__(self, scanner: DriveScanner, poll_interval: float = 5.0) -> None:
        self.scanner = scanner
        self.poll_interval = max(1.0, poll_interval)
        self._known_paths: set[str] = set()
        self._callbacks: list[Callable] = []
        self._running = False

    def register_callback(self, callback: Callable) -> None:
        """Register a callback to invoke on drive state change."""
        self._callbacks.append(callback)

    def start(self) -> None:
        """Start monitoring (blocking)."""
        self._running = True
        self._known_paths = {d.path for d in self.scanner.scan_drives()}
        while self._running:
            time.sleep(self.poll_interval)
            current = {d.path for d in self.scanner.scan_drives()}
            added = current - self._known_paths
            removed = self._known_paths - current
            if added or removed:
                for cb in self._callbacks:
                    try:
                        cb(added, removed)
                    except Exception:
                        pass
            self._known_paths = current

    def stop(self) -> None:
        """Stop monitoring."""
        self._running = False

    def scan_drives(self) -> list[DriveInfo]:
        return self.scanner.scan_drives()


# ---------------------------------------------------------------------------
# Knowledge persistence manager
# ---------------------------------------------------------------------------


class KnowledgePersistenceManager:
    """Persists brain knowledge to external storage.

    Saves learned models, patterns, meta parameters to an external drive
    and restores them on restart.
    """

    def __init__(
        self,
        backend: StorageBackend | None = None,
        base_dir: Path | str | None = None,
    ) -> None:
        if backend is not None:
            self.backend = backend
        elif base_dir is not None:
            self.backend = FileSystemBackend(base_dir)
        else:
            self.backend = FileSystemBackend(Path.cwd() / DEFAULT_KNOWLEDGE_DIR_NAME)

    def save_knowledge(self, key: str, data: Any, category: str = "general") -> bool:
        return self.backend.save(key, data, category)

    def load_knowledge(self, key: str, category: str = "general") -> Any | None:
        return self.backend.load(key, category)

    def save_model_weights(self, model_name: str, weights: dict[str, Any]) -> bool:
        return self.backend.save(f"model:{model_name}", weights, category="models")

    def load_model_weights(self, model_name: str) -> dict[str, Any] | None:
        return self.backend.load(f"model:{model_name}", category="models")

    def save_meta_params(self, learner_name: str, params: dict[str, float]) -> bool:
        return self.backend.save(
            f"meta:{learner_name}", params, category="meta_params"
        )

    def load_meta_params(self, learner_name: str) -> dict[str, float] | None:
        return self.backend.load(f"meta:{learner_name}", category="meta_params")

    def save_analysis_result(self, file_hash: str, result: dict[str, Any]) -> bool:
        return self.backend.save(
            f"analysis:{file_hash}", result, category="analysis"
        )

    def load_analysis_result(self, file_hash: str) -> dict[str, Any] | None:
        return self.backend.load(f"analysis:{file_hash}", category="analysis")

    def list_categories(self) -> list[str]:
        if isinstance(self.backend, FileSystemBackend):
            return [d.name for d in self.backend.base_dir.iterdir() if d.is_dir()]
        return []

    def get_stats(self) -> dict[str, Any]:
        stats: dict[str, Any] = {
            "backend": type(self.backend).__name__,
            "categories": {},
        }
        for cat in self.list_categories():
            stats["categories"][cat] = len(self.backend.list_keys(cat))
        return stats


# ---------------------------------------------------------------------------
# Convenience functions
# ---------------------------------------------------------------------------


def create_external_storage_manager(
    base_dir: Path | str | None = None,
    auto_detect_external: bool = True,
) -> tuple[KnowledgePersistenceManager, DriveScanner | None]:
    """Create a knowledge persistence manager and drive scanner.

    Args:
        base_dir: Knowledge base directory (None uses default path)
        auto_detect_external: Auto-detect external drive and set path

    Returns:
        (KnowledgePersistenceManager, DriveScanner | None)
    """
    scanner = DriveScanner() if auto_detect_external else None
    external_dir = None

    if auto_detect_external and scanner is not None:
        best = scanner.find_best_external_drive()
        if best is not None:
            external_dir = Path(best.path) / DEFAULT_KNOWLEDGE_DIR_NAME

    if external_dir is not None:
        try:
            external_dir.mkdir(parents=True, exist_ok=True)
            base_dir = external_dir
        except Exception:
            pass

    manager = KnowledgePersistenceManager(base_dir=base_dir)
    return manager, scanner


def scan_for_external_drives() -> list[DriveInfo]:
    """Scan connected external drives (convenience function)."""
    return DriveScanner().scan_external_drives()


__all__ = [
    "DriveInfo",
    "KnowledgeEntry",
    "StorageBackend",
    "FileSystemBackend",
    "DriveScanner",
    "MountMonitor",
    "KnowledgePersistenceManager",
    "create_external_storage_manager",
    "scan_for_external_drives",
    "DEFAULT_KNOWLEDGE_DIR_NAME",
    "DEFAULT_STATE_DIR_NAME",
]
