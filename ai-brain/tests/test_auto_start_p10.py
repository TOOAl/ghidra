"""
Phase 10: Auto-Start Manager tests.

Tests cross-platform auto-start installation and detection.
"""

import tempfile
from pathlib import Path
from unittest.mock import patch

from brain_engine.ghidra_learning.auto_start import (
    AutoStartEntry,
    AutoStartManager,
    AutoStartStatus,
    get_auto_start_status,
    install_auto_start,
    uninstall_auto_start,
)


# ---------------------------------------------------------------------------
# AutoStartManager tests
# ---------------------------------------------------------------------------


def test_manager_creation() -> None:
    """AutoStartManager is created with brain root."""
    with tempfile.TemporaryDirectory() as td:
        mgr = AutoStartManager(brain_root=Path(td))
        assert mgr.brain_root == Path(td).resolve()


def test_detect_status() -> None:
    """detect_status returns valid status."""
    with tempfile.TemporaryDirectory() as td:
        mgr = AutoStartManager(brain_root=Path(td))
        status = mgr.detect_status()
        assert isinstance(status, AutoStartStatus)
        assert isinstance(status.entries, list)
        assert isinstance(status.any_enabled, bool)
        assert isinstance(status.recommended_method, str)


def test_auto_start_entry_to_dict() -> None:
    """AutoStartEntry serializes correctly."""
    entry = AutoStartEntry(
        platform="windows",
        method="autorun",
        path="E:/autorun.inf",
        enabled=True,
        installed_at=1234567890.0,
    )
    d = entry.to_dict()
    assert d["platform"] == "windows"
    assert d["method"] == "autorun"
    assert d["enabled"] is True


def test_auto_start_status_to_dict() -> None:
    """AutoStartStatus serializes correctly."""
    status = AutoStartStatus(
        platform="linux",
        entries=[],
        any_enabled=False,
        recommended_method="systemd",
    )
    d = status.to_dict()
    assert d["platform"] == "linux"
    assert d["any_enabled"] is False


def test_install_and_uninstall_noop() -> None:
    """install/uninstall on unsupported method returns gracefully."""
    with tempfile.TemporaryDirectory() as td:
        mgr = AutoStartManager(brain_root=Path(td))
        # Install with unknown method should not crash
        result = mgr.install(method="nonexistent")
        assert result is None


def test_get_auto_start_status_function() -> None:
    """get_auto_start_status convenience function works."""
    with tempfile.TemporaryDirectory() as td:
        status = get_auto_start_status(brain_root=Path(td))
        assert isinstance(status, AutoStartStatus)


def test_install_auto_start_function() -> None:
    """install_auto_start convenience function works."""
    with tempfile.TemporaryDirectory() as td:
        result = install_auto_start(brain_root=Path(td), method="nonexistent")
        assert result is None


def test_uninstall_auto_start_function() -> None:
    """uninstall_auto_start convenience function works."""
    with tempfile.TemporaryDirectory() as td:
        result = uninstall_auto_start(brain_root=Path(td), method="nonexistent")
        assert result is False  # No entries to uninstall


def test_recommended_method_by_platform() -> None:
    """recommended_method returns platform-appropriate method."""
    with tempfile.TemporaryDirectory() as td:
        mgr = AutoStartManager(brain_root=Path(td))
        method = mgr._recommended_method()
        assert method in ("autorun", "launchd", "systemd")
