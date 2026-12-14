#!/usr/bin/env python3
"""
Phase 11: Evolution Pipeline.

The closed-loop evolution pipeline that integrates all self-improvement
modules into a complete cycle:

  1. Monitor performance (performance_monitor)
  2. Detect degradation (self_evaluator)
  3. Generate improvement patch (self_coder + safety_manager risk assess)
  4. Measure baseline performance (performance_feedback)
  5. Apply patch safely (safety_manager.apply_patch_safely)
  6. Measure post-deployment performance
  7. Evaluate change (performance_feedback.evaluate_change)
  8. Keep or rollback based on evaluation
  9. Record generation (generation_tracker)
  10. Feed results back to meta_learner for next cycle

This makes the brain's self-improvement a true closed loop with measurement,
decision, and feedback.

Design principles:
  - Evidence-based: every change is measured before/after
  - Fail-safe: rollback on negative evaluation
  - Auditable: every decision recorded in generation history
  - Configurable: thresholds and policies adjustable
  - Pure Python standard library
"""

from __future__ import annotations

import threading
import time
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from .generation_tracker import (
    create_generation_tracker,
)
from .meta_learner import create_meta_learner
from .performance_feedback import (
    ChangeEvaluation,
    create_feedback_collector,
)
from .performance_monitor import create_performance_monitor
from .safety_manager import (
    create_safety_manager,
)
from .self_coder import Patch, create_self_coder
from .self_evaluator import create_self_evaluator

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

DEFAULT_MIN_SAMPLES_BEFORE: int = 10
DEFAULT_MIN_SAMPLES_AFTER: int = 10
DEFAULT_MIN_IMPROVEMENT_CONFIDENCE: float = 0.6
DEFAULT_MAX_CONSECUTIVE_FAILURES: int = 3


# ---------------------------------------------------------------------------
# Data models
# ---------------------------------------------------------------------------


@dataclass
class EvolutionCycleResult:
    """Result of a single evolution cycle."""

    cycle_id: str
    timestamp: float
    triggered_by: str  # "manual", "scheduled", "degradation"
    baseline_measured: bool
    patch_generated: bool
    patch_applied: bool
    post_measurement_taken: bool
    evaluation: ChangeEvaluation | None
    change_kept: bool
    rollback_performed: bool
    generation_recorded: bool
    new_version: str | None
    performance_improved: bool
    errors: list[str] = field(default_factory=list)
    duration_ms: float = 0.0

    def to_dict(self) -> dict[str, Any]:
        return {
            "cycle_id": self.cycle_id,
            "timestamp": self.timestamp,
            "triggered_by": self.triggered_by,
            "baseline_measured": self.baseline_measured,
            "patch_generated": self.patch_generated,
            "patch_applied": self.patch_applied,
            "post_measurement_taken": self.post_measurement_taken,
            "evaluation": self.evaluation.to_dict() if self.evaluation else None,
            "change_kept": self.change_kept,
            "rollback_performed": self.rollback_performed,
            "generation_recorded": self.generation_recorded,
            "new_version": self.new_version,
            "performance_improved": self.performance_improved,
            "errors": list(self.errors),
            "duration_ms": round(self.duration_ms, 2),
        }


@dataclass
class EvolutionStats:
    """Statistics for the evolution pipeline."""

    total_cycles: int = 0
    successful_cycles: int = 0
    failed_cycles: int = 0
    patches_applied: int = 0
    changes_kept: int = 0
    changes_rolled_back: int = 0
    consecutive_failures: int = 0
    current_version: str = "1.0.0"

    def to_dict(self) -> dict[str, Any]:
        return {
            "total_cycles": self.total_cycles,
            "successful_cycles": self.successful_cycles,
            "failed_cycles": self.failed_cycles,
            "patches_applied": self.patches_applied,
            "changes_kept": self.changes_kept,
            "changes_rolled_back": self.changes_rolled_back,
            "consecutive_failures": self.consecutive_failures,
            "current_version": self.current_version,
        }


# ---------------------------------------------------------------------------
# Evolution Pipeline
# ---------------------------------------------------------------------------


class EvolutionPipeline:
    """Closed-loop evolution pipeline for autonomous brain improvement."""

    def __init__(
        self,
        state_dir: Path | str,
        project_root: Path | str | None = None,
        min_samples_before: int = DEFAULT_MIN_SAMPLES_BEFORE,
        min_samples_after: int = DEFAULT_MIN_SAMPLES_AFTER,
        min_improvement_confidence: float = DEFAULT_MIN_IMPROVEMENT_CONFIDENCE,
        max_consecutive_failures: int = DEFAULT_MAX_CONSECUTIVE_FAILURES,
    ) -> None:
        self.state_dir = Path(state_dir)
        self.state_dir.mkdir(parents=True, exist_ok=True)
        self.project_root = Path(project_root or Path.cwd())

        # Core components
        self.monitor = create_performance_monitor()
        self.evaluator = create_self_evaluator(state_dir=self.state_dir)
        self.meta_learner = create_meta_learner(state_dir=self.state_dir)
        self.self_coder = create_self_coder(project_root=self.project_root)
        self.safety_manager = create_safety_manager(
            self_coder=self.self_coder,
            state_dir=self.state_dir / "safety",
        )
        self.feedback_collector = create_feedback_collector(
            min_samples=min_samples_before
        )
        self.generation_tracker = create_generation_tracker(
            state_dir=self.state_dir / "generations"
        )

        # Configuration
        self.min_samples_before = max(1, min_samples_before)
        self.min_samples_after = max(1, min_samples_after)
        self.min_improvement_confidence = max(0.0, min(1.0, min_improvement_confidence))
        self.max_consecutive_failures = max(1, max_consecutive_failures)

        # State
        self._lock = threading.RLock()
        self._counter = [0]
        self._cycle_history: list[EvolutionCycleResult] = []
        self._stats = EvolutionStats()
        self._consecutive_failures = 0
        self._cycle_callbacks: list[Callable[[EvolutionCycleResult], None]] = []

        # Baseline performance for current cycle
        self._current_baseline: dict[str, float] | None = None

    def _next_cycle_id(self) -> str:
        self._counter[0] += 1
        return f"evolution_{self._counter[0]:06d}"

    # ------------------------------------------------------------------
    # Main evolution cycle
    # ------------------------------------------------------------------

    def run_cycle(
        self,
        triggered_by: str = "manual",
        target_file: str | None = None,
        improvement_hint: str = "",
    ) -> EvolutionCycleResult:
        """Run a single closed-loop evolution cycle.

        Steps:
          1. Measure baseline performance
          2. Generate improvement patch
          3. Apply patch safely (with risk assessment)
          4. Measure post-deployment performance
          5. Evaluate change (keep or rollback)
          6. Record generation
          7. Feed back to meta-learner

        Returns:
            EvolutionCycleResult with full cycle details.
        """
        start_time = time.time()
        cycle_id = self._next_cycle_id()
        result = EvolutionCycleResult(
            cycle_id=cycle_id,
            timestamp=start_time,
            triggered_by=triggered_by,
            baseline_measured=False,
            patch_generated=False,
            patch_applied=False,
            post_measurement_taken=False,
            evaluation=None,
            change_kept=False,
            rollback_performed=False,
            generation_recorded=False,
            new_version=None,
            performance_improved=False,
        )

        with self._lock:
            self._stats.total_cycles += 1

        try:
            # ------------------------------------------------------------------
            # Step 1: Measure baseline performance
            # ------------------------------------------------------------------
            baseline = self._measure_baseline()
            result.baseline_measured = baseline is not None
            if baseline:
                self._current_baseline = baseline
                self.feedback_collector.set_baseline(
                    confidence=baseline.get("confidence", 0.5),
                    latency_ms=baseline.get("latency_ms", 100.0),
                    error_rate=baseline.get("error_rate", 0.0),
                    throughput=baseline.get("throughput", 1.0),
                    context={"triggered_by": triggered_by, "cycle_id": cycle_id},
                )

            # ------------------------------------------------------------------
            # Step 2: Generate improvement patch
            # ------------------------------------------------------------------
            patch = self._generate_patch(target_file, improvement_hint)
            result.patch_generated = patch is not None

            if patch is None:
                # No patch generated - record generation anyway
                self._record_generation(result, "No improvement patch generated")
                self._finalize_cycle(result, start_time, success=True)
                return result

            # ------------------------------------------------------------------
            # Step 3: Apply patch safely
            # ------------------------------------------------------------------
            safety_result = self.safety_manager.apply_patch_safely(
                patch,
                auto_approve_low_risk=True,
            )
            result.patch_applied = safety_result.get("applied", False)

            if not result.patch_applied:
                # Patch was not applied (rejected or pending approval)
                result.errors.append(
                    f"Patch not applied: {safety_result.get('status', 'unknown')}"
                )
                self._record_generation(result, "Patch not applied")
                self._finalize_cycle(result, start_time, success=False)
                return result

            # ------------------------------------------------------------------
            # Step 4: Measure post-deployment performance
            # ------------------------------------------------------------------
            post_perf = self._measure_post_deployment()
            result.post_measurement_taken = post_perf is not None

            if post_perf:
                self.feedback_collector.record_measurement(
                    confidence=post_perf.get("confidence", 0.5),
                    latency_ms=post_perf.get("latency_ms", 100.0),
                    error_rate=post_perf.get("error_rate", 0.0),
                    throughput=post_perf.get("throughput", 1.0),
                    context={"cycle_id": cycle_id, "post_deployment": True},
                )

            # ------------------------------------------------------------------
            # Step 5: Evaluate change
            # ------------------------------------------------------------------
            evaluation = self.feedback_collector.evaluate_change()
            result.evaluation = evaluation

            if evaluation:
                result.change_kept = evaluation.recommendation == "keep"
                result.rollback_performed = (
                    evaluation.recommendation == "rollback"
                )
                result.performance_improved = evaluation.overall_improved

                # Perform rollback if recommended
                if result.rollback_performed:
                    rollback_ok = self.safety_manager.self_coder.rollback_to_patch(
                        patch.patch_id
                    )
                    if not rollback_ok:
                        result.errors.append("Rollback attempted but failed")

            # ------------------------------------------------------------------
            # Step 6: Record generation
            # ------------------------------------------------------------------
            self._record_generation(result, patch.description or "Auto-generated patch")
            result.generation_recorded = True
            result.new_version = self.generation_tracker.current_version()

            # ------------------------------------------------------------------
            # Step 7: Feed back to meta-learner
            # ------------------------------------------------------------------
            self._feed_back_to_meta_learner(evaluation)

            # ------------------------------------------------------------------
            # Update stats
            # ------------------------------------------------------------------
            self._update_stats(result, success=True)

        except Exception as e:
            result.errors.append(str(e))
            self._update_stats(result, success=False)

        finally:
            result.duration_ms = (time.time() - start_time) * 1000.0
            self._cycle_history.append(result)
            self._stats.current_version = self.generation_tracker.current_version()

            for cb in self._cycle_callbacks:
                try:
                    cb(result)
                except Exception:
                    pass

        return result

    # ------------------------------------------------------------------
    # Step implementations
    # ------------------------------------------------------------------

    def _measure_baseline(self) -> dict[str, float] | None:
        """Measure current performance baseline."""
        try:
            stats = self.monitor.get_stats()
            return {
                "confidence": stats.get("avg_confidence", 0.5),
                "latency_ms": stats.get("avg_latency_ms", 100.0),
                "error_rate": stats.get("avg_error_rate", 0.0),
                "throughput": stats.get("total_inferences", 1.0),
            }
        except Exception:
            return None

    def _measure_post_deployment(self) -> dict[str, float] | None:
        """Measure performance after patch deployment."""
        try:
            stats = self.monitor.get_stats()
            return {
                "confidence": stats.get("avg_confidence", 0.5),
                "latency_ms": stats.get("avg_latency_ms", 100.0),
                "error_rate": stats.get("avg_error_rate", 0.0),
                "throughput": stats.get("total_inferences", 1.0),
            }
        except Exception:
            return None

    def _generate_patch(
        self,
        target_file: str | None,
        improvement_hint: str,
    ) -> Patch | None:
        """Generate an improvement patch using self_coder."""
        try:
            if target_file is None:
                # Auto-detect improvement targets
                targets = self.self_coder.find_improvement_targets(
                    improvement_hint or "adapt"
                )
                if not targets:
                    return None
                target_file = str(targets[0].location.file_path)

            patch = self.self_coder.generate_patch(
                target_file,
                improvement_hint or "adapt",
            )
            return patch
        except Exception:
            return None

    def _record_generation(
        self,
        result: EvolutionCycleResult,
        description: str,
    ) -> None:
        """Record a generation in the tracker."""
        try:
            perf_before = {}
            perf_after = {}
            if result.evaluation:
                perf_before = {
                    "confidence": result.evaluation.before_snapshot.confidence,
                    "latency_ms": result.evaluation.before_snapshot.latency_ms,
                    "error_rate": result.evaluation.before_snapshot.error_rate,
                    "throughput": result.evaluation.before_snapshot.throughput,
                }
                perf_after = {
                    "confidence": result.evaluation.after_snapshot.confidence,
                    "latency_ms": result.evaluation.after_snapshot.latency_ms,
                    "error_rate": result.evaluation.after_snapshot.error_rate,
                    "throughput": result.evaluation.after_snapshot.throughput,
                }

            self.generation_tracker.record_generation(
                description=description,
                changes_applied=[result.cycle_id],
                performance_before=perf_before,
                performance_after=perf_after,
                rollback_performed=result.rollback_performed,
                rollback_reason=(
                    "Performance regression detected"
                    if result.rollback_performed
                    else None
                ),
                metrics={
                    "performance_improved": 1.0 if result.performance_improved else 0.0,
                    "change_kept": 1.0 if result.change_kept else 0.0,
                },
                version_bump="patch",
            )
        except Exception:
            pass

    def _feed_back_to_meta_learner(
        self, evaluation: ChangeEvaluation | None
    ) -> None:
        """Feed evaluation results back to the meta-learner."""
        if evaluation is None:
            return

        try:
            context = {
                "overall_score": (
                    evaluation.after_snapshot.confidence
                    * (1.0 - evaluation.after_snapshot.error_rate)
                ),
                "degraded": not evaluation.overall_improved,
                "degradation_streak": 0,
                "suggested_meta_lr": 0.1,
                "suggested_confidence_threshold": 0.5,
                "suggested_adaptation_rate": 0.2,
            }
            self.meta_learner.adapt_from_evaluation(context)
        except Exception:
            pass

    def _update_stats(
        self, result: EvolutionCycleResult, success: bool
    ) -> None:
        """Update pipeline statistics."""
        with self._lock:
            if success:
                self._stats.successful_cycles += 1
                self._consecutive_failures = 0
            else:
                self._stats.failed_cycles += 1
                self._consecutive_failures += 1

            self._stats.consecutive_failures = self._consecutive_failures
            if result.patch_applied:
                self._stats.patches_applied += 1
            if result.change_kept:
                self._stats.changes_kept += 1
            if result.rollback_performed:
                self._stats.changes_rolled_back += 1

    def _finalize_cycle(
        self,
        result: EvolutionCycleResult,
        start_time: float,
        success: bool,
    ) -> None:
        """Finalize a cycle that didn't complete all steps."""
        result.duration_ms = (time.time() - start_time) * 1000.0
        self._update_stats(result, success=success)
        self._cycle_history.append(result)
        self._stats.current_version = self.generation_tracker.current_version()

        for cb in self._cycle_callbacks:
            try:
                cb(result)
            except Exception:
                pass

    # ------------------------------------------------------------------
    # Queries and callbacks
    # ------------------------------------------------------------------

    def get_cycle_history(self, count: int = 10) -> list[EvolutionCycleResult]:
        """Return recent evolution cycle results."""
        with self._lock:
            return self._cycle_history[-count:]

    def get_stats(self) -> EvolutionStats:
        """Return evolution pipeline statistics."""
        with self._lock:
            return EvolutionStats(
                total_cycles=self._stats.total_cycles,
                successful_cycles=self._stats.successful_cycles,
                failed_cycles=self._stats.failed_cycles,
                patches_applied=self._stats.patches_applied,
                changes_kept=self._stats.changes_kept,
                changes_rolled_back=self._stats.changes_rolled_back,
                consecutive_failures=self._stats.consecutive_failures,
                current_version=self.generation_tracker.current_version(),
            )

    def get_generation_summary(self) -> dict[str, Any]:
        """Return generation tracker summary."""
        return self.generation_tracker.get_evolution_summary().to_dict()

    def register_cycle_callback(
        self, callback: Callable[[EvolutionCycleResult], None]
    ) -> None:
        """Register a callback invoked after each evolution cycle."""
        self._cycle_callbacks.append(callback)

    def get_consecutive_failures(self) -> int:
        """Return the current consecutive failure count."""
        return self._consecutive_failures

    def should_stop_evolution(self) -> bool:
        """Return True if evolution should stop due to too many failures."""
        return self._consecutive_failures >= self.max_consecutive_failures


# ---------------------------------------------------------------------------
# Convenience function
# ---------------------------------------------------------------------------


def create_evolution_pipeline(
    state_dir: Path | str,
    project_root: Path | str | None = None,
) -> EvolutionPipeline:
    """Create an evolution pipeline."""
    return EvolutionPipeline(
        state_dir=state_dir,
        project_root=project_root,
    )


__all__ = [
    "EvolutionCycleResult",
    "EvolutionStats",
    "EvolutionPipeline",
    "create_evolution_pipeline",
    "DEFAULT_MIN_SAMPLES_BEFORE",
    "DEFAULT_MIN_SAMPLES_AFTER",
    "DEFAULT_MIN_IMPROVEMENT_CONFIDENCE",
    "DEFAULT_MAX_CONSECUTIVE_FAILURES",
]
