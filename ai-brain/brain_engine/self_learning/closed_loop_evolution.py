#!/usr/bin/env python3
"""
Phase 11: Closed-Loop Evolution Orchestrator.

Integrates the existing AutonomousLoop with the new EvolutionPipeline to
create a truly closed self-improvement loop:

  PerformanceMonitor → SelfEvaluator → MetaLearner → SelfCoder → SafetyManager
    → PerformanceFeedback (before/after) → GenerationTracker → MetaLearner (feedback)

This is the top-level orchestrator that runs the complete autonomous
self-improvement cycle with measurement, decision, rollback, and recording.

Design principles:
  - Wraps existing AutonomousLoop for backward compatibility
  - Adds closed-loop measurement on top of existing cycle
  - Automatic stopping on consecutive failures
  - Thread-safe
  - Pure Python standard library
"""

from __future__ import annotations

import threading
import time
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from .autonomous_loop import (
    create_autonomous_loop,
)
from .evolution_pipeline import (
    EvolutionCycleResult,
    create_evolution_pipeline,
)
from .generation_tracker import create_generation_tracker

# ---------------------------------------------------------------------------
# Constants
# ------------

DEFAULT_MAX_CONSECUTIVE_FAILURES: int = 5
DEFAULT_CYCLE_INTERVAL_SEC: float = 60.0


# ---------------------------------------------------------------------------
# Data models
# ---------------------------------------------------------------------------


@dataclass
class ClosedLoopStatus:
    """Status of the closed-loop evolution system."""

    is_running: bool
    current_version: str
    total_cycles: int
    successful_cycles: int
    failed_cycles: int
    patches_applied: int
    changes_kept: int
    changes_rolled_back: int
    consecutive_failures: int
    should_stop: bool
    last_cycle: EvolutionCycleResult | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "is_running": self.is_running,
            "current_version": self.current_version,
            "total_cycles": self.total_cycles,
            "successful_cycles": self.successful_cycles,
            "failed_cycles": self.failed_cycles,
            "patches_applied": self.patches_applied,
            "changes_kept": self.changes_kept,
            "changes_rolled_back": self.changes_rolled_back,
            "consecutive_failures": self.consecutive_failures,
            "should_stop": self.should_stop,
            "last_cycle": (
                self.last_cycle.to_dict() if self.last_cycle else None
            ),
        }


# ---------------------------------------------------------------------------
# Closed-Loop Evolution Orchestrator
# ---------------------------------------------------------------------------


class ClosedLoopEvolution:
    """Orchestrates closed-loop brain evolution.

    Combines the existing AutonomousLoop (scheduling, auto-trigger, monitoring)
    with the EvolutionPipeline (measurement, patch, evaluation, rollback,
    generation tracking) to create a complete closed self-improvement system.
    """

    def __init__(
        self,
        state_dir: Path | str,
        project_root: Path | str | None = None,
        cycle_interval_sec: float = DEFAULT_CYCLE_INTERVAL_SEC,
        max_consecutive_failures: int = DEFAULT_MAX_CONSECUTIVE_FAILURES,
        auto_start: bool = False,
    ) -> None:
        self.state_dir = Path(state_dir)
        self.state_dir.mkdir(parents=True, exist_ok=True)
        self.project_root = Path(project_root or Path.cwd())

        self.evolution_pipeline = create_evolution_pipeline(
            state_dir=self.state_dir,
            project_root=self.project_root,
        )
        self.autonomous_loop = create_autonomous_loop(
            state_dir=self.state_dir,
            project_root=self.project_root,
        )
        self.generation_tracker = create_generation_tracker(
            state_dir=self.state_dir / "generations"
        )

        self.max_consecutive_failures = max(1, max_consecutive_failures)
        self.cycle_interval_sec = max(5.0, cycle_interval_sec)

        self._lock = threading.RLock()
        self._running = False
        self._thread: threading.Thread | None = None
        self._stop_event = threading.Event()
        self._last_cycle: EvolutionCycleResult | None = None
        _ = auto_start  # Accepted for API compatibility; use start() explicitly

    # ------------------------------------------------------------------
    # Lifecycle
    # ------------------------------------------------------------------

    def start(self) -> None:
        """Start the closed-loop evolution (background thread)."""
        with self._lock:
            if self._running:
                return
            self._running = True
            self._stop_event.clear()
            self._thread = threading.Thread(target=self._run_loop, daemon=True)
            self._thread.start()

    def stop(self) -> None:
        """Stop the closed-loop evolution."""
        with self._lock:
            self._running = False
            self._stop_event.set()
            thread = self._thread
            self._thread = None
        if thread is not None:
            thread.join(timeout=5.0)

    def _run_loop(self) -> None:
        """Main background loop."""
        last_cycle = 0.0

        while not self._stop_event.is_set():
            now = time.time()

            if self.evolution_pipeline.should_stop_evolution():
                # Too many consecutive failures, stop evolution
                break

            if (now - last_cycle) >= self.cycle_interval_sec:
                self.run_cycle(triggered_by="scheduled")
                last_cycle = now

            self._stop_event.wait(1.0)

    # ------------------------------------------------------------------
    # Cycle execution
    # ------------------------------------------------------------------

    def run_cycle(self, triggered_by: str = "manual") -> EvolutionCycleResult:
        """Run a single closed-loop evolution cycle."""
        result = self.evolution_pipeline.run_cycle(triggered_by=triggered_by)

        with self._lock:
            self._last_cycle = result

        return result

    def run_cycle_with_target(
        self,
        target_file: str,
        improvement_hint: str,
        triggered_by: str = "manual",
    ) -> EvolutionCycleResult:
        """Run a cycle targeting a specific file."""
        return self.evolution_pipeline.run_cycle(
            triggered_by=triggered_by,
            target_file=target_file,
            improvement_hint=improvement_hint,
        )

    # ------------------------------------------------------------------
    # Integration with existing performance monitoring
    # ------------------------------------------------------------------

    def record_inference(
        self,
        confidence: float,
        latency_ms: float,
        error: bool = False,
    ) -> None:
        """Record an inference result for monitoring and auto-trigger."""
        self.evolution_pipeline.monitor.record_inference(
            confidence, latency_ms, error
        )
        # Also feed to autonomous loop's monitor
        self.autonomous_loop.record_inference(confidence, latency_ms, error)

    def check_degradation_and_evolve(self) -> EvolutionCycleResult | None:
        """If performance is degraded, trigger an evolution cycle."""
        if self.evolution_pipeline.monitor.is_degraded():
            return self.run_cycle(triggered_by="degradation")
        return None

    # ------------------------------------------------------------------
    # Queries
    # ------------------------------------------------------------------

    def get_status(self) -> ClosedLoopStatus:
        """Return current closed-loop status."""
        evo_stats = self.evolution_pipeline.get_stats()
        last_cycle = self.evolution_pipeline.get_cycle_history(count=1)
        last = last_cycle[0] if last_cycle else None

        return ClosedLoopStatus(
            is_running=self._running,
            current_version=evo_stats.current_version,
            total_cycles=evo_stats.total_cycles,
            successful_cycles=evo_stats.successful_cycles,
            failed_cycles=evo_stats.failed_cycles,
            patches_applied=evo_stats.patches_applied,
            changes_kept=evo_stats.changes_kept,
            changes_rolled_back=evo_stats.changes_rolled_back,
            consecutive_failures=evo_stats.consecutive_failures,
            should_stop=self.evolution_pipeline.should_stop_evolution(),
            last_cycle=last,
        )

    def get_cycle_history(self, count: int = 10) -> list[EvolutionCycleResult]:
        """Return recent evolution cycle results."""
        return self.evolution_pipeline.get_cycle_history(count=count)

    def get_generation_summary(self) -> dict[str, Any]:
        """Return generation tracker summary."""
        return self.evolution_pipeline.get_generation_summary()

    def register_cycle_callback(
        self, callback: Callable[[EvolutionCycleResult], None]
    ) -> None:
        """Register a callback invoked after each evolution cycle."""
        self.evolution_pipeline.register_cycle_callback(callback)

    def force_evolution_stop(self) -> None:
        """Force stop evolution due to external condition."""
        self._stop_event.set()
        self.evolution_pipeline._consecutive_failures = (
            self.evolution_pipeline.max_consecutive_failures
        )


# ---------------------------------------------------------------------------
# Convenience function
# ---------------------------------------------------------------------------


def create_closed_loop_evolution(
    state_dir: Path | str,
    project_root: Path | str | None = None,
) -> ClosedLoopEvolution:
    """Create a closed-loop evolution orchestrator."""
    return ClosedLoopEvolution(
        state_dir=state_dir,
        project_root=project_root,
    )


__all__ = [
    "ClosedLoopStatus",
    "ClosedLoopEvolution",
    "create_closed_loop_evolution",
    "DEFAULT_MAX_CONSECUTIVE_FAILURES",
    "DEFAULT_CYCLE_INTERVAL_SEC",
]
