"""
Phase 14-2: Workshop Integration Hub tests.

Tests the loose coupling hub that integrates language workshop and
coding workshop adapters with the brain evolution loop.
"""

import tempfile
from pathlib import Path

from brain_engine.self_learning.workshop_integration_hub import (
    HubStats,
    UnifiedWorkshopMetrics,
    WorkshopIntegrationHub,
    create_workshop_integration_hub,
)

# ---------------------------------------------------------------------------
# Data model tests
# ---------------------------------------------------------------------------


def test_unified_workshop_metrics_to_dict() -> None:
    """UnifiedWorkshopMetrics serializes correctly."""
    m = UnifiedWorkshopMetrics(
        language_learning_score=0.8,
        code_workshop_score=0.7,
        combined_score=0.75,
        language_sessions=10,
        code_changes=5,
        brain_evolution_cycles=3,
        goals_achieved=2,
        total_goals=4,
    )
    d = m.to_dict()
    assert d["language_learning_score"] == 0.8
    assert d["code_workshop_score"] == 0.7
    assert d["combined_score"] == 0.75


def test_hub_stats_to_dict() -> None:
    """HubStats serializes correctly."""
    s = HubStats(
        total_cycles_triggered=5,
        total_feedbacks_sent=10,
        total_feedbacks_received=8,
    )
    d = s.to_dict()
    assert d["total_cycles_triggered"] == 5
    assert d["total_feedbacks_sent"] == 10


# ---------------------------------------------------------------------------
# WorkshopIntegrationHub tests
# ---------------------------------------------------------------------------


def test_hub_creation() -> None:
    """WorkshopIntegrationHub is created with state dir."""
    with tempfile.TemporaryDirectory() as td:
        hub = create_workshop_integration_hub(state_dir=Path(td))
        assert hub is not None


def test_record_language_session() -> None:
    """record_language_session records and updates stats."""
    with tempfile.TemporaryDirectory() as td:
        hub = create_workshop_integration_hub(state_dir=Path(td))
        result = hub.record_language_session(
            task_type="korean_morph",
            performance=0.8,
            confidence=0.85,
            samples_count=50,
            latency_ms=30.0,
        )
        assert result.task_type == "korean_morph"
        assert result.performance == 0.8

        stats = hub.get_hub_stats()
        assert stats.total_feedbacks_sent == 1


def test_record_code_change() -> None:
    """record_code_change records and updates stats."""
    with tempfile.TemporaryDirectory() as td:
        hub = create_workshop_integration_hub(state_dir=Path(td))
        result = hub.record_code_change(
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

        stats = hub.get_hub_stats()
        assert stats.total_feedbacks_sent == 1


def test_get_unified_metrics() -> None:
    """get_unified_metrics returns combined metrics."""
    with tempfile.TemporaryDirectory() as td:
        hub = create_workshop_integration_hub(state_dir=Path(td))
        hub.record_language_session(
            task_type="test", performance=0.8, confidence=0.8,
            samples_count=10, latency_ms=10.0,
        )
        hub.record_code_change(
            change_type="refactor", file_path="/a.py", description="a",
            old_code="x", new_code="y", performance_improvement=0.1,
            confidence=0.8,
        )
        metrics = hub.get_unified_metrics()
        assert isinstance(metrics, UnifiedWorkshopMetrics)
        assert metrics.language_sessions == 1
        assert metrics.code_changes == 1


def test_get_language_recent() -> None:
    """get_language_recent returns recent language results."""
    with tempfile.TemporaryDirectory() as td:
        hub = create_workshop_integration_hub(state_dir=Path(td))
        hub.record_language_session(
            task_type="test", performance=0.8, confidence=0.8,
            samples_count=10, latency_ms=10.0,
        )
        recent = hub.get_language_recent(count=5)
        assert len(recent) == 1


def test_get_code_recent() -> None:
    """get_code_recent returns recent code results."""
    with tempfile.TemporaryDirectory() as td:
        hub = create_workshop_integration_hub(state_dir=Path(td))
        hub.record_code_change(
            change_type="refactor", file_path="/a.py", description="a",
            old_code="x", new_code="y", performance_improvement=0.1,
            confidence=0.8,
        )
        recent = hub.get_code_recent(count=5)
        assert len(recent) == 1


def test_trigger_evolution() -> None:
    """trigger_evolution runs a cycle."""
    with tempfile.TemporaryDirectory() as td:
        hub = create_workshop_integration_hub(state_dir=Path(td))
        result = hub.trigger_evolution(triggered_by="manual")
        assert result is not None
        assert hasattr(result, "cycle_id")

        stats = hub.get_hub_stats()
        assert stats.total_cycles_triggered == 1


def test_feed_all_to_brain() -> None:
    """feed_all_to_brain sends feedback from both workshops."""
    with tempfile.TemporaryDirectory() as td:
        hub = create_workshop_integration_hub(state_dir=Path(td))
        # Record some data first
        hub.record_language_session(
            task_type="test", performance=0.8, confidence=0.8,
            samples_count=10, latency_ms=10.0,
        )
        result = hub.feed_all_to_brain()
        assert isinstance(result, dict)
        assert "language_feedback" in result
        assert "code_feedback" in result


def test_get_evolution_status() -> None:
    """get_evolution_status returns evolution status."""
    with tempfile.TemporaryDirectory() as td:
        hub = create_workshop_integration_hub(state_dir=Path(td))
        status = hub.get_evolution_status()
        assert hasattr(status, "current_version")
        assert hasattr(status, "total_cycles")


def test_get_goal_progress() -> None:
    """get_goal_progress returns goal progress dict."""
    with tempfile.TemporaryDirectory() as td:
        hub = create_workshop_integration_hub(state_dir=Path(td))
        progress = hub.get_goal_progress()
        assert isinstance(progress, dict)
        assert "total_goals" in progress


def test_connect_and_disconnect_all() -> None:
    """disconnect_all disconnects both adapters."""
    with tempfile.TemporaryDirectory() as td:
        hub = create_workshop_integration_hub(state_dir=Path(td))
        lang_stats = hub.language_adapter.get_stats()
        code_stats = hub.coding_adapter.get_stats()
        assert lang_stats.is_connected_to_meta_learner is True
        assert code_stats.is_connected_to_self_coder is True

        hub.disconnect_all()
        lang_stats = hub.language_adapter.get_stats()
        code_stats = hub.coding_adapter.get_stats()
        assert lang_stats.is_connected_to_meta_learner is False
        assert code_stats.is_connected_to_self_coder is False


def test_create_hub_factory() -> None:
    """Factory function works."""
    with tempfile.TemporaryDirectory() as td:
        h = create_workshop_integration_hub(state_dir=Path(td))
        assert isinstance(h, WorkshopIntegrationHub)
