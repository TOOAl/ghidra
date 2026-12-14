"""
Phase 14-1: Language Workshop Adapter tests.

Tests the loose coupling adapter between language workshop and brain evolution loop.
"""

import os
import tempfile
from pathlib import Path
from unittest.mock import MagicMock

from brain_engine.cpu_dependencies import cpu_environment_dir
from brain_engine.language_workshop import LanguageWorkshop
from brain_engine.self_learning.language_workshop_adapter import (
    LanguageLearningResult,
    LanguageWorkshopAdapter,
    WorkshopIntegrationStats,
    create_language_workshop_adapter,
)

# ---------------------------------------------------------------------------
# Data model tests
# ---------------------------------------------------------------------------


def test_language_learning_result_to_dict() -> None:
    """LanguageLearningResult serializes correctly."""
    r = LanguageLearningResult(
        task_type="korean_morph",
        performance=0.85,
        confidence=0.9,
        samples_count=100,
        latency_ms=45.0,
    )
    d = r.to_dict()
    assert d["task_type"] == "korean_morph"
    assert d["performance"] == 0.85
    assert d["confidence"] == 0.9
    assert d["samples_count"] == 100


def test_workshop_integration_stats_to_dict() -> None:
    """WorkshopIntegrationStats serializes correctly."""
    s = WorkshopIntegrationStats(
        total_sessions=10,
        total_experiences_recorded=8,
        avg_performance=0.75,
    )
    d = s.to_dict()
    assert d["total_sessions"] == 10
    assert d["avg_performance"] == 0.75


# ---------------------------------------------------------------------------
# LanguageWorkshopAdapter tests
# ---------------------------------------------------------------------------


def test_adapter_creation() -> None:
    """LanguageWorkshopAdapter is created with state dir."""
    with tempfile.TemporaryDirectory() as td:
        adapter = create_language_workshop_adapter(state_dir=Path(td))
        assert adapter is not None


def test_record_session() -> None:
    """record_session creates a result and updates stats."""
    with tempfile.TemporaryDirectory() as td:
        adapter = create_language_workshop_adapter(state_dir=Path(td))
        result = adapter.record_session(
            task_type="korean_morph",
            performance=0.8,
            confidence=0.85,
            samples_count=50,
            latency_ms=30.0,
        )
        assert result.task_type == "korean_morph"
        assert result.performance == 0.8
        assert result.confidence == 0.85
        assert result.samples_count == 50

        stats = adapter.get_stats()
        assert stats.total_sessions == 1
        assert stats.avg_performance == 0.8


def test_record_session_clamping() -> None:
    """performance and confidence are clamped to [0, 1]."""
    with tempfile.TemporaryDirectory() as td:
        adapter = create_language_workshop_adapter(state_dir=Path(td))
        result = adapter.record_session(
            task_type="test",
            performance=1.5,
            confidence=-0.5,
            samples_count=10,
            latency_ms=10.0,
        )
        assert result.performance == 1.0
        assert result.confidence == 0.0


def test_get_recent_results() -> None:
    """get_recent_results returns limited results."""
    with tempfile.TemporaryDirectory() as td:
        adapter = create_language_workshop_adapter(state_dir=Path(td))
        for _i in range(5):
            adapter.record_session(
                task_type="test",
                performance=0.5,
                confidence=0.5,
                samples_count=10,
                latency_ms=10.0,
            )
        recent = adapter.get_recent_results(count=3)
        assert len(recent) == 3


def test_get_task_type_performance() -> None:
    """get_task_type_performance returns per-type averages."""
    with tempfile.TemporaryDirectory() as td:
        adapter = create_language_workshop_adapter(state_dir=Path(td))
        adapter.record_session(
            task_type="korean_morph", performance=0.8, confidence=0.8,
            samples_count=10, latency_ms=10.0,
        )
        adapter.record_session(
            task_type="korean_morph", performance=0.6, confidence=0.6,
            samples_count=10, latency_ms=10.0,
        )
        adapter.record_session(
            task_type="vocabulary", performance=0.9, confidence=0.9,
            samples_count=10, latency_ms=10.0,
        )
        perf = adapter.get_task_type_performance()
        assert abs(perf["korean_morph"] - 0.7) < 0.001
        assert perf["vocabulary"] == 0.9


def test_connect_and_disconnect() -> None:
    """connect_to_brain and disconnect_from_brain work."""
    with tempfile.TemporaryDirectory() as td:
        adapter = create_language_workshop_adapter(state_dir=Path(td))
        assert adapter.get_stats().is_connected_to_meta_learner is False

        mock_meta = MagicMock()
        mock_feedback = MagicMock()
        adapter.connect_to_brain(
            meta_learner=mock_meta,
            feedback_collector=mock_feedback,
            auto_feed=True,
        )
        assert adapter.get_stats().is_connected_to_meta_learner is True
        assert adapter.auto_feed is True

        adapter.disconnect_from_brain()
        assert adapter.get_stats().is_connected_to_meta_learner is False
        assert adapter.auto_feed is False


def test_feed_to_meta_learner_without_connection() -> None:
    """feed_to_meta_learner returns None when not connected."""
    with tempfile.TemporaryDirectory() as td:
        adapter = create_language_workshop_adapter(state_dir=Path(td))
        result = adapter.feed_to_meta_learner()
        assert result is None


def test_auto_feed_on_record() -> None:
    """auto_feed=True triggers feedback on record_session."""
    with tempfile.TemporaryDirectory() as td:
        adapter = create_language_workshop_adapter(state_dir=Path(td))
        mock_meta = MagicMock()
        mock_meta.get_meta_params.return_value = {"lr": 0.1}
        mock_meta.adapt_few_shot.return_value = {
            "adapted": True,
            "adapted_params": {"lr": 0.15},
            "avg_performance": 0.8,
            "message": "adapted",
        }
        mock_feedback = MagicMock()
        adapter.connect_to_brain(
            meta_learner=mock_meta,
            feedback_collector=mock_feedback,
            auto_feed=True,
        )

        adapter.record_session(
            task_type="test",
            performance=0.8,
            confidence=0.8,
            samples_count=10,
            latency_ms=10.0,
        )

        # Meta learner should have been called
        assert mock_meta.adapt_few_shot.called
        # Feedback collector should have been called
        assert mock_feedback.record_measurement.called


def test_create_adapter_factory() -> None:
    """Factory function works."""
    with tempfile.TemporaryDirectory() as td:
        a = create_language_workshop_adapter(state_dir=Path(td))
        assert isinstance(a, LanguageWorkshopAdapter)


def test_language_workshop_prefers_bundled_windows_python(monkeypatch, tmp_path) -> None:
    """A bundled Windows interpreter takes priority over a host venv."""
    root = tmp_path / "AI_Brain"
    bundled = root / "runtime" / "python" / "python.exe"
    sibling_venv = tmp_path / ".venv" / "Scripts" / "python.exe"
    bundled.parent.mkdir(parents=True)
    sibling_venv.parent.mkdir(parents=True)
    bundled.write_bytes(b"bundled")
    sibling_venv.write_bytes(b"venv")
    monkeypatch.setattr("brain_engine.language_workshop.sys.platform", "win32")

    assert LanguageWorkshop(root)._python() == bundled


def test_language_workshop_finds_windows_venv_python(monkeypatch, tmp_path) -> None:
    """The Windows Scripts/python.exe layout is recognized when no bundle exists."""
    root = tmp_path / "AI_Brain"
    candidate = tmp_path / ".venv" / "Scripts" / "python.exe"
    candidate.parent.mkdir(parents=True)
    candidate.write_bytes(b"venv")
    monkeypatch.setattr("brain_engine.language_workshop.sys.platform", "win32")

    assert LanguageWorkshop(root)._python() == candidate


def test_language_workshop_prefers_bundled_posix_python(monkeypatch, tmp_path) -> None:
    """A bundled POSIX interpreter takes priority over a sibling venv."""
    root = tmp_path / "AI_Brain"
    bundled = root / "runtime" / "python" / "bin" / "python3"
    sibling_venv = tmp_path / ".venv" / "bin" / "python"
    bundled.parent.mkdir(parents=True)
    sibling_venv.parent.mkdir(parents=True)
    bundled.write_bytes(b"bundled")
    sibling_venv.write_bytes(b"venv")
    monkeypatch.setattr("brain_engine.language_workshop.sys.platform", "linux")

    assert LanguageWorkshop(root)._python() == bundled


def test_language_workshop_prefers_prepared_cpu_environment(tmp_path) -> None:
    """A prepared CPU venv supplies the NumPy interpreter for workshop jobs."""
    root = tmp_path / "AI_Brain"
    env_dir = cpu_environment_dir(root)
    candidate = env_dir / ("Scripts/python.exe" if os.name == "nt" else "bin/python")
    candidate.parent.mkdir(parents=True)
    candidate.write_bytes(b"prepared CPU environment")

    assert LanguageWorkshop(root)._python() == candidate
