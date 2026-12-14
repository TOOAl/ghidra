"""
Phase 14-1: Coding Workshop Adapter tests.

Tests the loose coupling adapter between coding workshop and brain evolution loop.
"""

import tempfile
from pathlib import Path
from unittest.mock import MagicMock

from brain_engine.self_learning.coding_workshop_adapter import (
    CodeWorkshopResult,
    CodingWorkshopAdapter,
    WorkshopIntegrationStats,
    create_coding_workshop_adapter,
)

# ---------------------------------------------------------------------------
# Data model tests
# ---------------------------------------------------------------------------


def test_code_workshop_result_to_dict() -> None:
    """CodeWorkshopResult serializes correctly."""
    r = CodeWorkshopResult(
        change_type="refactor",
        file_path="/test.py",
        description="Optimize loop",
        old_code="x = 1",
        new_code="x = 2",
        performance_improvement=0.1,
        confidence=0.9,
    )
    d = r.to_dict()
    assert d["change_type"] == "refactor"
    assert d["file_path"] == "/test.py"
    assert d["performance_improvement"] == 0.1


def test_code_workshop_result_to_patch() -> None:
    """to_patch converts result to SelfCoder Patch."""
    r = CodeWorkshopResult(
        change_type="refactor",
        file_path="/test.py",
        description="Test patch",
        old_code="x = 1",
        new_code="x = 2",
        performance_improvement=0.1,
        confidence=0.9,
    )
    patch = r.to_patch()
    assert patch.patch_id is not None
    assert patch.description == "Test patch"
    assert patch.target_file == "/test.py"
    assert patch.original_code == "x = 1"
    assert patch.new_code == "x = 2"


def test_workshop_integration_stats_to_dict() -> None:
    """WorkshopIntegrationStats serializes correctly."""
    s = WorkshopIntegrationStats(
        total_changes=5,
        total_patches_generated=3,
        total_applied=2,
        avg_performance_improvement=0.15,
    )
    d = s.to_dict()
    assert d["total_changes"] == 5
    assert d["total_applied"] == 2


# ---------------------------------------------------------------------------
# CodingWorkshopAdapter tests
# ---------------------------------------------------------------------------


def test_adapter_creation() -> None:
    """CodingWorkshopAdapter is created with state dir."""
    with tempfile.TemporaryDirectory() as td:
        adapter = create_coding_workshop_adapter(state_dir=Path(td))
        assert adapter is not None


def test_record_change() -> None:
    """record_change creates a result and updates stats."""
    with tempfile.TemporaryDirectory() as td:
        adapter = create_coding_workshop_adapter(state_dir=Path(td))
        result = adapter.record_change(
            change_type="refactor",
            file_path="/test.py",
            description="Optimize",
            old_code="x = 1",
            new_code="x = 2",
            performance_improvement=0.1,
            confidence=0.9,
        )
        assert result.change_type == "refactor"
        assert result.file_path == "/test.py"
        assert result.performance_improvement == 0.1

        stats = adapter.get_stats()
        assert stats.total_changes == 1


def test_record_change_clamping() -> None:
    """performance_improvement and confidence are clamped to [0, 1]."""
    with tempfile.TemporaryDirectory() as td:
        adapter = create_coding_workshop_adapter(state_dir=Path(td))
        result = adapter.record_change(
            change_type="fix",
            file_path="/test.py",
            description="Fix",
            old_code="a",
            new_code="b",
            performance_improvement=2.0,
            confidence=-0.5,
        )
        assert result.performance_improvement == 1.0
        assert result.confidence == 0.0


def test_get_recent_results() -> None:
    """get_recent_results returns limited results."""
    with tempfile.TemporaryDirectory() as td:
        adapter = create_coding_workshop_adapter(state_dir=Path(td))
        for i in range(5):
            adapter.record_change(
                change_type="refactor",
                file_path=f"/test{i}.py",
                description=f"Change {i}",
                old_code="a",
                new_code="b",
                performance_improvement=0.1,
                confidence=0.8,
            )
        recent = adapter.get_recent_results(count=3)
        assert len(recent) == 3


def test_get_change_type_stats() -> None:
    """get_change_type_stats returns per-type counts."""
    with tempfile.TemporaryDirectory() as td:
        adapter = create_coding_workshop_adapter(state_dir=Path(td))
        adapter.record_change(
            change_type="refactor", file_path="/a.py", description="a",
            old_code="x", new_code="y", performance_improvement=0.1,
            confidence=0.8,
        )
        adapter.record_change(
            change_type="optimize", file_path="/b.py", description="b",
            old_code="x", new_code="y", performance_improvement=0.1,
            confidence=0.8,
        )
        adapter.record_change(
            change_type="refactor", file_path="/c.py", description="c",
            old_code="x", new_code="y", performance_improvement=0.1,
            confidence=0.8,
        )
        stats = adapter.get_change_type_stats()
        assert stats["refactor"] == 2
        assert stats["optimize"] == 1


def test_connect_and_disconnect() -> None:
    """connect_to_brain and disconnect_from_brain work."""
    with tempfile.TemporaryDirectory() as td:
        adapter = create_coding_workshop_adapter(state_dir=Path(td))
        assert adapter.get_stats().is_connected_to_self_coder is False

        mock_coder = MagicMock()
        adapter.connect_to_brain(self_coder=mock_coder, auto_feed=True)
        assert adapter.get_stats().is_connected_to_self_coder is True
        assert adapter.auto_feed is True

        adapter.disconnect_from_brain()
        assert adapter.get_stats().is_connected_to_self_coder is False
        assert adapter.auto_feed is False


def test_feed_to_self_coder_without_connection() -> None:
    """feed_to_self_coder returns None when not connected."""
    with tempfile.TemporaryDirectory() as td:
        adapter = create_coding_workshop_adapter(state_dir=Path(td))
        result = adapter.feed_to_self_coder()
        assert result is None


def test_auto_feed_on_record() -> None:
    """auto_feed=True triggers feedback on record_change."""
    with tempfile.TemporaryDirectory() as td:
        adapter = create_coding_workshop_adapter(state_dir=Path(td))
        mock_coder = MagicMock()
        # Make _patches behave like a real dict
        mock_coder._patches = {}
        adapter.connect_to_brain(self_coder=mock_coder, auto_feed=True)

        adapter.record_change(
            change_type="refactor",
            file_path="/test.py",
            description="Test",
            old_code="a",
            new_code="b",
            performance_improvement=0.1,
            confidence=0.8,
        )

        # SelfCoder patches dict should have been updated
        assert len(mock_coder._patches) == 1


def test_create_adapter_factory() -> None:
    """Factory function works."""
    with tempfile.TemporaryDirectory() as td:
        a = create_coding_workshop_adapter(state_dir=Path(td))
        assert isinstance(a, CodingWorkshopAdapter)
