"""
Phase 14: File Watcher tests.

Tests real-time file monitoring functionality.
"""

import tempfile
import time
from pathlib import Path

from brain_engine.ghidra_learning.file_watcher import (
    FileEvent,
    FileWatcher,
    WatcherConfig,
    WatcherStats,
    create_file_watcher,
)

# ---------------------------------------------------------------------------
# Data model tests
# ---------------------------------------------------------------------------


def test_file_event_to_dict() -> None:
    """FileEvent serializes correctly."""
    e = FileEvent(
        event_id="event_001",
        event_type="created",
        file_path="/test.exe",
        file_hash="abc123",
        file_size=1024,
    )
    d = e.to_dict()
    assert d["event_id"] == "event_001"
    assert d["event_type"] == "created"
    assert d["file_path"] == "/test.exe"
    assert d["file_hash"] == "abc123"
    assert d["file_size"] == 1024


def test_watcher_config_to_dict() -> None:
    """WatcherConfig serializes correctly."""
    c = WatcherConfig(
        watch_dir="/watch",
        poll_interval_sec=5.0,
        file_patterns=("*.exe", "*.dll"),
        recursive=True,
        auto_analyze=True,
    )
    d = c.to_dict()
    assert d["watch_dir"] == "/watch"
    assert d["poll_interval_sec"] == 5.0
    assert d["file_patterns"] == ["*.exe", "*.dll"]
    assert d["recursive"] is True
    assert d["auto_analyze"] is True


def test_watcher_stats_to_dict() -> None:
    """WatcherStats serializes correctly."""
    s = WatcherStats(events_detected=5, files_analyzed=3, is_running=True)
    d = s.to_dict()
    assert d["events_detected"] == 5
    assert d["files_analyzed"] == 3
    assert d["is_running"] is True


# ---------------------------------------------------------------------------
# FileWatcher tests
# ---------------------------------------------------------------------------


def test_watcher_creation() -> None:
    """FileWatcher is created with config."""
    with tempfile.TemporaryDirectory() as td:
        config = WatcherConfig(watch_dir=td)
        watcher = FileWatcher(config=config)
        assert watcher is not None
        assert watcher.config.watch_dir == td


def test_watcher_start_stop() -> None:
    """Watcher start and stop work."""
    with tempfile.TemporaryDirectory() as td:
        watcher = create_file_watcher(watch_dir=td, poll_interval_sec=0.5)
        watcher.start()
        assert watcher._running is True
        watcher.stop()
        assert watcher._running is False


def test_watcher_detects_new_file() -> None:
    """Watcher detects a new file in the watch directory."""
    with tempfile.TemporaryDirectory() as td:
        events = []
        watcher = create_file_watcher(
            watch_dir=td, poll_interval_sec=0.3
        )
        watcher.on_file_event = lambda e: events.append(e)

        watcher.start()
        # Create a file
        test_file = Path(td) / "test.exe"
        test_file.write_bytes(b"MZ\x90\x00" * 100)

        # Wait for detection
        time.sleep(1.5)
        watcher.stop()

        # Should have detected the file
        assert len(events) >= 1, f"Expected at least 1 event, got {len(events)}"
        assert events[0].event_type == "created"
        assert events[0].file_path == str(test_file)


def test_watcher_get_stats() -> None:
    """get_stats returns WatcherStats."""
    with tempfile.TemporaryDirectory() as td:
        watcher = create_file_watcher(watch_dir=td)
        stats = watcher.get_stats()
        assert isinstance(stats, WatcherStats)
        assert stats.is_running is False


def test_watcher_matches_pattern() -> None:
    """_matches_pattern works correctly."""
    with tempfile.TemporaryDirectory() as td:
        watcher = create_file_watcher(
            watch_dir=td, file_patterns=("*.exe", "*.dll")
        )
        assert watcher._matches_pattern("/test.exe") is True
        assert watcher._matches_pattern("/test.dll") is True
        assert watcher._matches_pattern("/test.txt") is False


def test_create_file_watcher_factory() -> None:
    """Factory function works."""
    with tempfile.TemporaryDirectory() as td:
        w = create_file_watcher(watch_dir=td)
        assert isinstance(w, FileWatcher)
