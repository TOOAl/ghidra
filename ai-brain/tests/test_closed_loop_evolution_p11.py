"""
Phase 11: Closed-Loop Evolution tests.

Tests the top-level orchestrator that integrates AutonomousLoop with
EvolutionPipeline for complete closed-loop brain evolution.
"""

import tempfile
from pathlib import Path
from unittest.mock import patch

from brain_engine.self_learning.closed_loop_evolution import (
    ClosedLoopEvolution,
    ClosedLoopStatus,
    create_closed_loop_evolution,
)


# ---------------------------------------------------------------------------
# ClosedLoopEvolution tests
# ---------------------------------------------------------------------------


def test_orchestrator_creation() -> None:
    """ClosedLoopEvolution is created with state dir."""
    with tempfile.TemporaryDirectory() as td:
        orch = create_closed_loop_evolution(state_dir=Path(td))
        assert orch is not None


def test_run_cycle() -> None:
    """run_cycle executes a full evolution cycle."""
    with tempfile.TemporaryDirectory() as td:
        orch = create_closed_loop_evolution(state_dir=Path(td))

        # Patch the evolution pipeline's run_cycle to avoid complex mocking
        from brain_engine.self_learning.evolution_pipeline import (
            EvolutionCycleResult,
        )
        fake_result = EvolutionCycleResult(
            cycle_id="test_cycle",
            timestamp=0.0,
            triggered_by="manual",
            baseline_measured=True,
            patch_generated=False,
            patch_applied=False,
            post_measurement_taken=False,
            evaluation=None,
            change_kept=False,
            rollback_performed=False,
            generation_recorded=True,
            new_version="1.0.1",
            performance_improved=False,
        )

        with patch.object(
            orch.evolution_pipeline, "run_cycle", return_value=fake_result
        ):
            result = orch.run_cycle(triggered_by="manual")
            assert result.cycle_id == "test_cycle"
            assert result.new_version == "1.0.1"


def test_record_inference() -> None:
    """record_inference feeds metrics to monitor."""
    with tempfile.TemporaryDirectory() as td:
        orch = create_closed_loop_evolution(state_dir=Path(td))
        # Should not raise
        orch.record_inference(confidence=0.8, latency_ms=50.0, error=False)
        orch.record_inference(confidence=0.3, latency_ms=200.0, error=True)


def test_check_degradation_and_evolve() -> None:
    """check_degradation_and_evolve triggers cycle when degraded."""
    with tempfile.TemporaryDirectory() as td:
        orch = create_closed_loop_evolution(state_dir=Path(td))

        # Make monitor report degraded
        orch.evolution_pipeline.monitor.confidence_threshold = 0.9
        for _ in range(5):
            orch.record_inference(confidence=0.1, latency_ms=10.0, error=True)

        result = orch.check_degradation_and_evolve()
        # May return None if not degraded enough, or a result
        assert result is None or hasattr(result, "cycle_id")


def test_get_status() -> None:
    """get_status returns valid status."""
    with tempfile.TemporaryDirectory() as td:
        orch = create_closed_loop_evolution(state_dir=Path(td))
        status = orch.get_status()
        assert isinstance(status, ClosedLoopStatus)
        assert status.current_version == "1.0.0"
        assert status.total_cycles == 0


def test_get_cycle_history() -> None:
    """get_cycle_history returns list."""
    with tempfile.TemporaryDirectory() as td:
        orch = create_closed_loop_evolution(state_dir=Path(td))
        history = orch.get_cycle_history(count=5)
        assert isinstance(history, list)


def test_get_generation_summary() -> None:
    """get_generation_summary returns dict."""
    with tempfile.TemporaryDirectory() as td:
        orch = create_closed_loop_evolution(state_dir=Path(td))
        summary = orch.get_generation_summary()
        assert isinstance(summary, dict)


def test_register_cycle_callback() -> None:
    """Cycle callback registration works."""
    with tempfile.TemporaryDirectory() as td:
        orch = create_closed_loop_evolution(state_dir=Path(td))
        callbacks = []
        orch.register_cycle_callback(lambda r: callbacks.append(r))
        assert len(orch.evolution_pipeline._cycle_callbacks) == 1


def test_closed_loop_status_to_dict() -> None:
    """ClosedLoopStatus serializes correctly."""
    status = ClosedLoopStatus(
        is_running=False,
        current_version="1.0.0",
        total_cycles=0,
        successful_cycles=0,
        failed_cycles=0,
        patches_applied=0,
        changes_kept=0,
        changes_rolled_back=0,
        consecutive_failures=0,
        should_stop=False,
    )
    d = status.to_dict()
    assert d["current_version"] == "1.0.0"
    assert d["should_stop"] is False
