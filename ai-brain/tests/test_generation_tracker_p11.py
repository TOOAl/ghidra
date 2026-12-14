"""
Phase 11: Generation Tracker tests.

Tests version tracking, generation recording, rollback, and evolution
summary for the brain's generational history.
"""

import tempfile
from pathlib import Path

from brain_engine.self_learning.generation_tracker import (
    EvolutionSummary,
    GenerationRecord,
    GenerationTracker,
    bump_major,
    bump_minor,
    bump_patch,
    create_generation_tracker,
    format_version,
    parse_version,
)


# ---------------------------------------------------------------------------
# Version utility tests
# ---------------------------------------------------------------------------


def test_parse_version() -> None:
    """parse_version handles various version strings."""
    assert parse_version("1.0.0") == (1, 0, 0)
    assert parse_version("2.10.5") == (2, 10, 5)
    assert parse_version("0.0.1") == (0, 0, 1)


def test_format_version() -> None:
    """format_version creates correct strings."""
    assert format_version(1, 0, 0) == "1.0.0"
    assert format_version(2, 10, 5) == "2.10.5"


def test_bump_patch() -> None:
    """bump_patch increments patch version."""
    assert bump_patch("1.0.0") == "1.0.1"
    assert bump_patch("1.0.9") == "1.0.10"


def test_bump_minor() -> None:
    """bump_minor increments minor version."""
    assert bump_minor("1.0.0") == "1.1.0"
    assert bump_minor("1.9.5") == "1.10.0"


def test_bump_major() -> None:
    """bump_major increments major version."""
    assert bump_major("1.0.0") == "2.0.0"
    assert bump_major("1.9.5") == "2.0.0"


# ---------------------------------------------------------------------------
# GenerationTracker tests
# ---------------------------------------------------------------------------


def test_tracker_creation() -> None:
    """GenerationTracker is created with initial version."""
    with tempfile.TemporaryDirectory() as td:
        tracker = create_generation_tracker(state_dir=Path(td))
        assert tracker.current_version() == "1.0.0"


def test_record_generation() -> None:
    """Recording a generation bumps version and stores record."""
    with tempfile.TemporaryDirectory() as td:
        tracker = create_generation_tracker(state_dir=Path(td))

        record = tracker.record_generation(
            description="First improvement",
            changes_applied=["patch_meta_learner"],
            performance_before={"confidence": 0.5},
            performance_after={"confidence": 0.7},
        )

        assert record.version == "1.0.1"
        assert record.description == "First improvement"
        assert record.parent_version == "1.0.0"
        assert tracker.current_version() == "1.0.1"


def test_record_generation_major_bump() -> None:
    """Major version bump works."""
    with tempfile.TemporaryDirectory() as td:
        tracker = create_generation_tracker(state_dir=Path(td))

        tracker.record_generation(
            description="Big change",
            version_bump="major",
        )
        assert tracker.current_version() == "2.0.0"


def test_get_generation() -> None:
    """Get a specific generation by version."""
    with tempfile.TemporaryDirectory() as td:
        tracker = create_generation_tracker(state_dir=Path(td))
        tracker.record_generation(description="Gen 1")
        tracker.record_generation(description="Gen 2")

        gen = tracker.get_generation("1.0.2")
        assert gen is not None
        assert gen.description == "Gen 2"


def test_rollback_to_previous() -> None:
    """Rollback creates a new generation pointing to previous version."""
    with tempfile.TemporaryDirectory() as td:
        tracker = create_generation_tracker(state_dir=Path(td))
        tracker.record_generation(description="Gen 1")
        tracker.record_generation(description="Gen 2")

        rollback = tracker.rollback_to_previous(reason="Performance regression")
        assert rollback is not None
        assert rollback.rollback_performed is True
        assert rollback.rollback_reason == "Performance regression"


def test_persistence_across_instances() -> None:
    """Generation history persists across tracker instances."""
    with tempfile.TemporaryDirectory() as td:
        state_dir = Path(td)
        tracker1 = create_generation_tracker(state_dir=state_dir)
        tracker1.record_generation(description="Persistent gen")

        tracker2 = create_generation_tracker(state_dir=state_dir)
        assert tracker2.current_version() == "1.0.1"
        gen = tracker2.get_generation("1.0.1")
        assert gen is not None
        assert gen.description == "Persistent gen"


def test_evolution_summary() -> None:
    """Evolution summary aggregates statistics."""
    with tempfile.TemporaryDirectory() as td:
        tracker = create_generation_tracker(state_dir=Path(td))
        tracker.record_generation(description="Good gen")
        tracker.record_generation(description="Bad gen", rollback_performed=True)

        summary = tracker.get_evolution_summary()
        assert isinstance(summary, EvolutionSummary)
        assert summary.total_generations == 2
        assert summary.successful_generations == 1
        assert summary.rollback_count == 1
        assert summary.current_version == "1.0.2"


def test_get_stats() -> None:
    """get_stats returns summary as dict."""
    with tempfile.TemporaryDirectory() as td:
        tracker = create_generation_tracker(state_dir=Path(td))
        tracker.record_generation(description="Test gen")
        stats = tracker.get_stats()
        assert "current_version" in stats
        assert "total_generations" in stats
