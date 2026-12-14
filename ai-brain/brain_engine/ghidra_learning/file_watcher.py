#!/usr/bin/env python3
"""
Phase 14: File Watcher - Real-Time File Monitoring.

Monitors directories for new files and triggers analysis when files appear.
Uses polling (standard library only) for cross-platform compatibility on
external hard drives.

Design principles:
  - Polling-based: works on all filesystems without inotify dependencies
  - Non-blocking: runs in background thread
  - Configurable: poll interval, file patterns, cooldown period
  - Pure Python standard library
"""

from __future__ import annotations

import fnmatch
import threading
import time
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

DEFAULT_POLL_INTERVAL_SEC: float = 2.0
DEFAULT_COOLDOWN_SEC: float = 1.0
DEFAULT_FILE_PATTERNS: tuple[str, ...] = (
    "*.exe", "*.dll", "*.sys", "*.bin",
    "*.elf", "*.so", "*.o",
    "*.py", "*.c", "*.cpp",
)


# ---------------------------------------------------------------------------
# Data models
# ---------------------------------------------------------------------------


@dataclass
class FileEvent:
    """A file system event detected by the watcher."""

    event_id: str
    event_type: str  # "created", "modified", "deleted"
    file_path: str
    file_hash: str | None = None
    file_size: int = 0
    timestamp: float = field(default_factory=time.time)

    def to_dict(self) -> dict[str, Any]:
        return {
            "event_id": self.event_id,
            "event_type": self.event_type,
            "file_path": self.file_path,
            "file_hash": self.file_hash,
            "file_size": self.file_size,
            "timestamp": self.timestamp,
        }


@dataclass
class WatcherConfig:
    """Configuration for the file watcher."""

    watch_dir: str
    poll_interval_sec: float = DEFAULT_POLL_INTERVAL_SEC
    cooldown_sec: float = DEFAULT_COOLDOWN_SEC
    file_patterns: tuple[str, ...] = DEFAULT_FILE_PATTERNS
    recursive: bool = False
    auto_analyze: bool = False

    def to_dict(self) -> dict[str, Any]:
        return {
            "watch_dir": self.watch_dir,
            "poll_interval_sec": self.poll_interval_sec,
            "cooldown_sec": self.cooldown_sec,
            "file_patterns": list(self.file_patterns),
            "recursive": self.recursive,
            "auto_analyze": self.auto_analyze,
        }


@dataclass
class WatcherStats:
    """Watcher statistics."""

    events_detected: int = 0
    files_analyzed: int = 0
    errors: int = 0
    last_event_time: float | None = None
    is_running: bool = False

    def to_dict(self) -> dict[str, Any]:
        return {
            "events_detected": self.events_detected,
            "files_analyzed": self.files_analyzed,
            "errors": self.errors,
            "last_event_time": self.last_event_time,
            "is_running": self.is_running,
        }


# ---------------------------------------------------------------------------
# File Watcher
# ---------------------------------------------------------------------------


class FileWatcher:
    """Watches a directory for new files and triggers callbacks."""

    def __init__(
        self,
        config: WatcherConfig,
        on_file_event: Callable[[FileEvent], None] | None = None,
        on_file_ready: Callable[[str], None] | None = None,
    ) -> None:
        self.config = config
        self.on_file_event = on_file_event
        self.on_file_ready = on_file_ready

        self._lock = threading.RLock()
        self._running = False
        self._thread: threading.Thread | None = None
        self._stop_event = threading.Event()

        # Track seen files: path -> (mtime, size, hash)
        self._seen_files: dict[str, tuple[float, int, str]] = {}

        self._stats = WatcherStats()
        self._counter = [0]

    def _next_id(self) -> str:
        self._counter[0] += 1
        return f"event_{self._counter[0]:06d}"

    def _matches_pattern(self, file_path: str) -> bool:
        """Check if a file matches any of the configured patterns."""
        name = Path(file_path).name
        for pattern in self.config.file_patterns:
            if fnmatch.fnmatch(name, pattern):
                return True
        return False

    def _compute_file_hash(self, file_path: str) -> str:
        """Compute SHA-256 hash of a file."""
        h = __import__("hashlib").sha256()
        try:
            with open(file_path, "rb") as f:
                for chunk in iter(lambda: f.read(8192), b""):
                    h.update(chunk)
        except Exception:
            return ""
        return h.hexdigest()

    def _scan_directory(self) -> list[FileEvent]:
        """Scan the watch directory and detect changes."""
        events: list[FileEvent] = []
        watch_path = Path(self.config.watch_dir)

        if not watch_path.exists():
            return events

        current_files: dict[str, tuple[float, int]] = {}

        # Collect current files
        iterator = watch_path.rglob("*") if self.config.recursive else watch_path.iterdir()
        for path in iterator:
            try:
                if not path.is_file():
                    continue
                if not self._matches_pattern(str(path)):
                    continue
                stat = path.stat()
                current_files[str(path)] = (stat.st_mtime, stat.st_size)
            except Exception:
                continue

        # Compare with seen files
        with self._lock:
            for file_path, (mtime, size) in current_files.items():
                if file_path not in self._seen_files:
                    # New file
                    file_hash = self._compute_file_hash(file_path)
                    event = FileEvent(
                        event_id=self._next_id(),
                        event_type="created",
                        file_path=file_path,
                        file_hash=file_hash,
                        file_size=size,
                    )
                    events.append(event)
                    self._seen_files[file_path] = (mtime, size, file_hash)
                else:
                    # Check if modified
                    old_mtime, old_size, old_hash = self._seen_files[file_path]
                    if mtime != old_mtime or size != old_size:
                        file_hash = self._compute_file_hash(file_path)
                        event = FileEvent(
                            event_id=self._next_id(),
                            event_type="modified",
                            file_path=file_path,
                            file_hash=file_hash,
                            file_size=size,
                        )
                        events.append(event)
                        self._seen_files[file_path] = (mtime, size, file_hash)

            # Detect deleted files
            for file_path in list(self._seen_files.keys()):
                if file_path not in current_files:
                    event = FileEvent(
                        event_id=self._next_id(),
                        event_type="deleted",
                        file_path=file_path,
                        file_hash=self._seen_files[file_path][2],
                        file_size=0,
                    )
                    events.append(event)
                    del self._seen_files[file_path]

        return events

    def _run_loop(self) -> None:
        """Main watcher loop (runs in background thread)."""
        last_scan = 0.0

        while not self._stop_event.is_set():
            now = time.time()

            if now - last_scan >= self.config.poll_interval_sec:
                try:
                    events = self._scan_directory()
                    for event in events:
                        with self._lock:
                            self._stats.events_detected += 1
                            self._stats.last_event_time = event.timestamp

                        if self.on_file_event:
                            try:
                                self.on_file_event(event)
                            except Exception:
                                with self._lock:
                                    self._stats.errors += 1

                        if (
                            event.event_type in ("created", "modified")
                            and self.config.auto_analyze
                            and self.on_file_ready
                        ):
                            try:
                                self.on_file_ready(event.file_path)
                                with self._lock:
                                    self._stats.files_analyzed += 1
                            except Exception:
                                with self._lock:
                                    self._stats.errors += 1

                except Exception:
                    with self._lock:
                        self._stats.errors += 1

                last_scan = now

            self._stop_event.wait(0.5)

    # ------------------------------------------------------------------
    # Lifecycle
    # ------------------------------------------------------------------

    def start(self) -> None:
        """Start watching (background thread)."""
        with self._lock:
            if self._running:
                return
            self._running = True
            self._stop_event.clear()
            self._stats.is_running = True
            # Initialize seen files with current state
            self._seen_files = {}
            self._thread = threading.Thread(target=self._run_loop, daemon=True)
            self._thread.start()

    def stop(self) -> None:
        """Stop watching."""
        with self._lock:
            self._running = False
            self._stop_event.set()
            self._stats.is_running = False
            thread = self._thread
            self._thread = None
        if thread is not None:
            thread.join(timeout=5.0)

    def get_stats(self) -> WatcherStats:
        """Return watcher statistics."""
        with self._lock:
            return WatcherStats(
                events_detected=self._stats.events_detected,
                files_analyzed=self._stats.files_analyzed,
                errors=self._stats.errors,
                last_event_time=self._stats.last_event_time,
                is_running=self._running,
            )

    def get_seen_files(self) -> dict[str, dict[str, Any]]:
        """Return currently tracked files."""
        with self._lock:
            return {
                path: {
                    "mtime": data[0],
                    "size": data[1],
                    "hash": data[2],
                }
                for path, data in self._seen_files.items()
            }


# ---------------------------------------------------------------------------
# Convenience functions
# ---------------------------------------------------------------------------


def create_file_watcher(
    watch_dir: Path | str,
    poll_interval_sec: float = DEFAULT_POLL_INTERVAL_SEC,
    file_patterns: tuple[str, ...] | None = None,
    auto_analyze: bool = False,
) -> FileWatcher:
    """Create a file watcher."""
    config = WatcherConfig(
        watch_dir=str(watch_dir),
        poll_interval_sec=poll_interval_sec,
        file_patterns=file_patterns or DEFAULT_FILE_PATTERNS,
        auto_analyze=auto_analyze,
    )
    return FileWatcher(config=config)


__all__ = [
    "FileEvent",
    "WatcherConfig",
    "WatcherStats",
    "FileWatcher",
    "create_file_watcher",
    "DEFAULT_POLL_INTERVAL_SEC",
    "DEFAULT_COOLDOWN_SEC",
    "DEFAULT_FILE_PATTERNS",
]
