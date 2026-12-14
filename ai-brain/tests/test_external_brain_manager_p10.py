"""
Phase 10: External Brain Manager tests.

Tests deployment of the brain to external hard drives, including planning,
copying, launcher creation, and sync status.
"""

import tempfile
from pathlib import Path
from unittest.mock import patch

from brain_engine.ghidra_learning.external_brain_manager import (
    MIN_FREE_SPACE_GB,
    DeploymentPlan,
    DeploymentResult,
    ExternalBrainManager,
    SyncStatus,
    deploy_brain_to_external,
)

# ---------------------------------------------------------------------------
# ExternalBrainManager tests
# ---------------------------------------------------------------------------


def test_manager_creation() -> None:
    """ExternalBrainManager is created with source dir."""
    with tempfile.TemporaryDirectory() as td:
        mgr = ExternalBrainManager(source_dir=Path(td))
        assert mgr.source_dir == Path(td).resolve()


def test_list_available_drives() -> None:
    """list_available_drives returns a list (may be empty)."""
    mgr = ExternalBrainManager()
    drives = mgr.list_available_drives()
    assert isinstance(drives, list)


def test_find_best_drive_none_when_no_drives() -> None:
    """find_best_drive returns None when no suitable drive exists."""
    mgr = ExternalBrainManager()
    drive = mgr.find_best_drive(min_free_gb=999999)
    assert drive is None


def test_plan_deployment_raises_when_no_drive() -> None:
    """plan_deployment raises when no drive is available."""
    mgr = ExternalBrainManager()
    try:
        mgr.plan_deployment()
        assert False, "Should have raised RuntimeError"
    except RuntimeError:
        pass


def test_plan_deployment_with_mock_drive() -> None:
    """plan_deployment creates a valid plan with a mock drive."""
    with tempfile.TemporaryDirectory() as td:
        mgr = ExternalBrainManager(source_dir=Path(td))

        from brain_engine.ghidra_learning.external_storage import DriveInfo

        mock_drive = DriveInfo(
            path=td,
            label="test_drive",
            filesystem="exFAT",
            total_space=100 * 1024**3,
            free_space=50 * 1024**3,
            is_external=True,
            is_writable=True,
            mount_time=0.0,
        )

        plan = mgr.plan_deployment(target_drive=mock_drive)
        assert isinstance(plan, DeploymentPlan)
        assert plan.target_dir == Path(td) / "ai-brain"
        assert plan.drive_info.path == td


def test_deploy_to_nonexistent_drive() -> None:
    """deploy handles missing drive gracefully."""
    with tempfile.TemporaryDirectory() as td:
        mgr = ExternalBrainManager(source_dir=Path(td))

        from brain_engine.ghidra_learning.external_storage import DriveInfo

        mock_drive = DriveInfo(
            path="/nonexistent/drive",
            label="test",
            filesystem="exFAT",
            total_space=100 * 1024**3,
            free_space=50 * 1024**3,
            is_external=True,
            is_writable=True,
            mount_time=0.0,
        )

        plan = mgr.plan_deployment(target_drive=mock_drive)
        result = mgr.deploy(plan)
        assert isinstance(result, DeploymentResult)
        # May fail because /nonexistent/drive doesn't exist, which is expected


def test_deploy_success_on_temp_dir() -> None:
    """deploy succeeds when target is a valid temp directory."""
    with tempfile.TemporaryDirectory() as td:
        source = Path(td) / "source"
        source.mkdir()
        # Create a minimal run_brain.py so smoke test has something
        (source / "run_brain.py").write_text(
            'def main():\n    return 0\n\nif __name__ == "__main__":\n    import sys\n    sys.exit(main())\n',
            encoding="utf-8",
        )

        mgr = ExternalBrainManager(source_dir=source)

        from brain_engine.ghidra_learning.external_storage import DriveInfo

        mock_drive = DriveInfo(
            path=str(Path(td)),
            label="test",
            filesystem="exFAT",
            total_space=100 * 1024**3,
            free_space=50 * 1024**3,
            is_external=True,
            is_writable=True,
            mount_time=0.0,
        )

        plan = mgr.plan_deployment(target_drive=mock_drive)
        with patch.object(mgr, "_install_auto_start") as install_auto_start:
            result = mgr.deploy(plan)
        assert result.success is True
        assert result.files_copied > 0
        assert result.launcher_script is not None
        assert result.auto_start_installed is False
        install_auto_start.assert_not_called()


def test_sync_status() -> None:
    """get_sync_status returns valid status."""
    with tempfile.TemporaryDirectory() as td:
        mgr = ExternalBrainManager(source_dir=Path(td))
        status = mgr.get_sync_status()
        assert isinstance(status, SyncStatus)
        assert status.host_dir == str(Path(td).resolve())


def test_deploy_brain_to_external_function() -> None:
    """deploy_brain_to_external convenience function works."""
    with tempfile.TemporaryDirectory() as td:
        result = deploy_brain_to_external(source_dir=Path(td), min_free_gb=0.001)
        assert isinstance(result, DeploymentResult)


# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------


def test_min_free_space_gb() -> None:
    """MIN_FREE_SPACE_GB is a positive number."""
    assert MIN_FREE_SPACE_GB > 0
