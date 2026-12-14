"""
Phase 11: Evolution Pipeline tests.

Tests the closed-loop evolution pipeline that measures before/after
performance, applies patches safely, evaluates changes, and records
generations.
"""

import tempfile
from pathlib import Path
from unittest.mock import MagicMock, patch

from brain_engine.self_learning.evolution_pipeline import (
    EvolutionCycleResult,
    EvolutionPipeline,
    create_evolution_pipeline,
)
from brain_engine.self_learning.generation_tracker import create_generation_tracker
from brain_engine.self_learning.performance_feedback import (
    PerformanceFeedbackCollector,
)


# ---------------------------------------------------------------------------
# EvolutionPipeline tests
# ---------------------------------------------------------------------------


def test_pipeline_creation() -> None:
    """EvolutionPipeline is created with state dir."""
    with tempfile.TemporaryDirectory() as td:
        pipeline = create_evolution_pipeline(state_dir=Path(td))
        assert pipeline is not None
        assert pipeline.generation_tracker.current_version() == "1.0.0"


def test_run_cycle_no_patch() -> None:
    """Cycle completes even when no patch is generated."""
    with tempfile.TemporaryDirectory() as td:
        pipeline = create_evolution_pipeline(state_dir=Path(td))

        # Mock self_coder to return None (no patch)
        with patch.object(
            pipeline.self_coder, "generate_patch", return_value=None
        ):
            result = pipeline.run_cycle(triggered_by="manual")
            assert isinstance(result, EvolutionCycleResult)
            assert result.patch_generated is False
            assert result.patch_applied is False


def test_run_cycle_full_flow() -> None:
    """Full cycle: baseline -> patch -> apply -> measure -> evaluate -> record."""
    with tempfile.TemporaryDirectory() as td:
        pipeline = create_evolution_pipeline(state_dir=Path(td))

        # Mock monitor to return baseline stats
        with patch.object(
            pipeline.monitor, "get_stats", return_value={
                "avg_confidence": 0.5,
                "avg_latency_ms": 100.0,
                "avg_error_rate": 0.1,
                "total_inferences": 10.0,
            }
        ):
            # Mock self_coder to return a patch
            from brain_engine.self_learning.self_coder import (
                CodeLocation, Patch,
            )
            fake_patch = Patch(
                patch_id="test_patch",
                description="Test improvement",
                target_file="test.py",
                original_code="x = 1",
                new_code="x = 2",
                location=CodeLocation(file_path="test.py", line_start=1, line_end=1),
            )
            with patch.object(
                pipeline.self_coder, "generate_patch", return_value=fake_patch
            ):
                # Mock safety_manager to say patch applied successfully
                with patch.object(
                    pipeline.safety_manager, "apply_patch_safely", return_value={
                        "status": "applied",
                        "applied": True,
                        "sandbox_valid": True,
                        "risk_assessment": {},
                    }
                ):
                    # Mock feedback collector to return positive evaluation
                    from brain_engine.self_learning.performance_feedback import (
                        ChangeEvaluation,
                        PerformanceSnapshot,
                        PerformanceDelta,
                    )
                    fake_eval = ChangeEvaluation(
                        change_id="test_change",
                        timestamp=0.0,
                        before_snapshot=PerformanceSnapshot(
                            timestamp=0.0, confidence=0.5, latency_ms=100.0,
                            error_rate=0.1, throughput=10.0, sample_count=5
                        ),
                        after_snapshot=PerformanceSnapshot(
                            timestamp=0.0, confidence=0.8, latency_ms=50.0,
                            error_rate=0.02, throughput=50.0, sample_count=5
                        ),
                        deltas=[
                            PerformanceDelta(
                                metric="confidence", before=0.5, after=0.8,
                                absolute_change=0.3, relative_change_percent=60.0,
                                improved=True,
                            )
                        ],
                        overall_improved=True,
                        confidence_score=0.9,
                        recommendation="keep",
                        samples_before=5,
                        samples_after=5,
                    )
                    with patch.object(
                        pipeline.feedback_collector, "evaluate_change",
                        return_value=fake_eval
                    ):
                        result = pipeline.run_cycle(triggered_by="manual")
                        assert result.patch_generated is True
                        assert result.patch_applied is True
                        assert result.post_measurement_taken is True
                        assert result.evaluation is not None
                        assert result.change_kept is True
                        assert result.performance_improved is True
                        assert result.generation_recorded is True


def test_pipeline_stats() -> None:
    """Pipeline stats are returned correctly."""
    with tempfile.TemporaryDirectory() as td:
        pipeline = create_evolution_pipeline(state_dir=Path(td))
        stats = pipeline.get_stats()
        assert hasattr(stats, "total_cycles")
        assert stats.total_cycles == 0
        assert hasattr(stats, "current_version")


def test_get_cycle_history() -> None:
    """Cycle history is returned."""
    with tempfile.TemporaryDirectory() as td:
        pipeline = create_evolution_pipeline(state_dir=Path(td))
        history = pipeline.get_cycle_history(count=5)
        assert isinstance(history, list)


def test_should_stop_evolution() -> None:
    """should_stop_evolution works."""
    with tempfile.TemporaryDirectory() as td:
        pipeline = create_evolution_pipeline(state_dir=Path(td))
        assert pipeline.should_stop_evolution() is False


def test_create_evolution_pipeline_factory() -> None:
    """Factory function works."""
    with tempfile.TemporaryDirectory() as td:
        p = create_evolution_pipeline(state_dir=Path(td))
        assert isinstance(p, EvolutionPipeline)
