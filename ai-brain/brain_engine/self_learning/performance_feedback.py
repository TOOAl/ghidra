#!/usr/bin/env python3
"""
Phase 11: Performance Feedback Collector.

Measures brain performance before and after changes to enable closed-loop
evolution. Collects real metrics (confidence, latency, error rate) and
computes deltas to determine whether a change was beneficial.

Design principles:
  - Before/after measurement: captures baseline before applying changes
  - Statistical significance: requires minimum sample size for decisions
  - Multiple metric dimensions: confidence, latency, error rate, throughput
  - Pure Python standard library
"""

from __future__ import annotations

import threading
import time
from dataclasses import dataclass, field
from typing import Any

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

DEFAULT_MIN_SAMPLES: int = 10
DEFAULT_CONFIDENCE_WEIGHT: float = 0.4
DEFAULT_LATENCY_WEIGHT: float = 0.3
DEFAULT_ERROR_RATE_WEIGHT: float = 0.3
DEFAULT_SIGNIFICANCE_THRESHOLD: float = 0.05


# ---------------------------------------------------------------------------
# Data models
# ---------------------------------------------------------------------------


@dataclass
class PerformanceSnapshot:
    """A single performance measurement."""

    timestamp: float
    confidence: float
    latency_ms: float
    error_rate: float
    throughput: float  # inferences per second
    sample_count: int
    context: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "timestamp": self.timestamp,
            "confidence": self.confidence,
            "latency_ms": self.latency_ms,
            "error_rate": self.error_rate,
            "throughput": self.throughput,
            "sample_count": self.sample_count,
            "context": dict(self.context),
        }


@dataclass
class PerformanceDelta:
    """Comparison between before and after performance."""

    metric: str
    before: float
    after: float
    absolute_change: float
    relative_change_percent: float
    improved: bool  # True if the change is in the desired direction

    def to_dict(self) -> dict[str, Any]:
        return {
            "metric": self.metric,
            "before": self.before,
            "after": self.after,
            "absolute_change": self.absolute_change,
            "relative_change_percent": self.relative_change_percent,
            "improved": self.improved,
        }


@dataclass
class ChangeEvaluation:
    """Evaluation of whether a change was beneficial."""

    change_id: str
    timestamp: float
    before_snapshot: PerformanceSnapshot
    after_snapshot: PerformanceSnapshot
    deltas: list[PerformanceDelta]
    overall_improved: bool
    confidence_score: float  # 0.0 to 1.0, how confident we are
    recommendation: str  # "keep", "rollback", "inconclusive"
    samples_before: int
    samples_after: int

    def to_dict(self) -> dict[str, Any]:
        return {
            "change_id": self.change_id,
            "timestamp": self.timestamp,
            "before_snapshot": self.before_snapshot.to_dict(),
            "after_snapshot": self.after_snapshot.to_dict(),
            "deltas": [d.to_dict() for d in self.deltas],
            "overall_improved": self.overall_improved,
            "confidence_score": self.confidence_score,
            "recommendation": self.recommendation,
            "samples_before": self.samples_before,
            "samples_after": self.samples_after,
        }


# ---------------------------------------------------------------------------
# Performance Feedback Collector
# ---------------------------------------------------------------------------


class PerformanceFeedbackCollector:
    """Collects and analyzes performance feedback for closed-loop evolution."""

    def __init__(
        self,
        min_samples: int = DEFAULT_MIN_SAMPLES,
        confidence_weight: float = DEFAULT_CONFIDENCE_WEIGHT,
        latency_weight: float = DEFAULT_LATENCY_WEIGHT,
        error_rate_weight: float = DEFAULT_ERROR_RATE_WEIGHT,
        significance_threshold: float = DEFAULT_SIGNIFICANCE_THRESHOLD,
    ) -> None:
        self.min_samples = max(1, min_samples)
        self.confidence_weight = max(0.0, min(1.0, confidence_weight))
        self.latency_weight = max(0.0, min(1.0, latency_weight))
        self.error_rate_weight = max(0.0, min(1.0, error_rate_weight))
        self.significance_threshold = max(0.0, min(1.0, significance_threshold))

        self._lock = threading.RLock()
        self._snapshots: list[PerformanceSnapshot] = []
        self._evaluations: list[ChangeEvaluation] = []
        self._counter = [0]
        self._current_baseline: PerformanceSnapshot | None = None

    def _next_id(self) -> str:
        self._counter[0] += 1
        return f"change_{self._counter[0]:06d}"

    # ------------------------------------------------------------------
    # Baseline and measurement
    # ------------------------------------------------------------------

    def set_baseline(
        self,
        confidence: float,
        latency_ms: float,
        error_rate: float,
        throughput: float,
        context: dict[str, Any] | None = None,
    ) -> PerformanceSnapshot:
        """Set the performance baseline before a change."""
        snapshot = PerformanceSnapshot(
            timestamp=time.time(),
            confidence=max(0.0, min(1.0, confidence)),
            latency_ms=max(0.0, latency_ms),
            error_rate=max(0.0, min(1.0, error_rate)),
            throughput=max(0.0, throughput),
            sample_count=1,
            context=context or {},
        )
        with self._lock:
            self._current_baseline = snapshot
            self._snapshots.append(snapshot)
        return snapshot

    def record_measurement(
        self,
        confidence: float,
        latency_ms: float,
        error_rate: float,
        throughput: float,
        context: dict[str, Any] | None = None,
    ) -> PerformanceSnapshot:
        """Record a performance measurement."""
        snapshot = PerformanceSnapshot(
            timestamp=time.time(),
            confidence=max(0.0, min(1.0, confidence)),
            latency_ms=max(0.0, latency_ms),
            error_rate=max(0.0, min(1.0, error_rate)),
            throughput=max(0.0, throughput),
            sample_count=1,
            context=context or {},
        )
        with self._lock:
            self._snapshots.append(snapshot)
        return snapshot

    def record_batch(
        self,
        measurements: list[dict[str, float]],
        context: dict[str, Any] | None = None,
    ) -> list[PerformanceSnapshot]:
        """Record multiple measurements at once."""
        snapshots = []
        for m in measurements:
            snap = self.record_measurement(
                confidence=m.get("confidence", 0.5),
                latency_ms=m.get("latency_ms", 100.0),
                error_rate=m.get("error_rate", 0.0),
                throughput=m.get("throughput", 1.0),
                context=context,
            )
            snapshots.append(snap)
        return snapshots

    # ------------------------------------------------------------------
    # Change evaluation
    # ------------------------------------------------------------------

    def evaluate_change(
        self,
        before_context: dict[str, Any] | None = None,
        after_context: dict[str, Any] | None = None,
    ) -> ChangeEvaluation | None:
        """Evaluate whether the most recent change improved performance.

        Compares measurements before and after the baseline was set.
        Returns None if insufficient data.
        """
        with self._lock:
            if self._current_baseline is None:
                return None

            # Get snapshots before and after baseline
            baseline_idx = None
            for i, s in enumerate(self._snapshots):
                if s is self._current_baseline:
                    baseline_idx = i
                    break

            if baseline_idx is None:
                return None

            before_snaps = self._snapshots[:baseline_idx]
            after_snaps = self._snapshots[baseline_idx + 1 :]

            if len(before_snaps) < self.min_samples or len(after_snaps) < self.min_samples:
                return None

            # Compute averages
            before_avg = self._average_snapshots(before_snaps)
            after_avg = self._average_snapshots(after_snaps)

            # Compute deltas
            deltas = self._compute_deltas(before_avg, after_avg)

            # Determine overall improvement
            improved_count = sum(1 for d in deltas if d.improved)
            total_count = len(deltas)
            overall_improved = improved_count > total_count / 2

            # Confidence score based on sample sizes and effect magnitude
            confidence_score = self._compute_confidence(
                before_snaps, after_snaps, deltas
            )

            # Recommendation
            if overall_improved and confidence_score > 0.6:
                recommendation = "keep"
            elif not overall_improved and confidence_score > 0.6:
                recommendation = "rollback"
            else:
                recommendation = "inconclusive"

            change_id = self._next_id()
            evaluation = ChangeEvaluation(
                change_id=change_id,
                timestamp=time.time(),
                before_snapshot=before_avg,
                after_snapshot=after_avg,
                deltas=deltas,
                overall_improved=overall_improved,
                confidence_score=confidence_score,
                recommendation=recommendation,
                samples_before=len(before_snaps),
                samples_after=len(after_snaps),
            )

            self._evaluations.append(evaluation)
            return evaluation

    # ------------------------------------------------------------------
    # Helpers
    # ------------------------------------------------------------------

    def _average_snapshots(
        self, snapshots: list[PerformanceSnapshot]
    ) -> PerformanceSnapshot:
        """Compute average of multiple snapshots."""
        n = len(snapshots)
        return PerformanceSnapshot(
            timestamp=snapshots[-1].timestamp,
            confidence=sum(s.confidence for s in snapshots) / n,
            latency_ms=sum(s.latency_ms for s in snapshots) / n,
            error_rate=sum(s.error_rate for s in snapshots) / n,
            throughput=sum(s.throughput for s in snapshots) / n,
            sample_count=sum(s.sample_count for s in snapshots),
            context={},
        )

    def _compute_deltas(
        self, before: PerformanceSnapshot, after: PerformanceSnapshot
    ) -> list[PerformanceDelta]:
        """Compute performance deltas between before and after."""
        deltas = []

        # Confidence: higher is better
        conf_change = after.confidence - before.confidence
        deltas.append(
            PerformanceDelta(
                metric="confidence",
                before=before.confidence,
                after=after.confidence,
                absolute_change=conf_change,
                relative_change_percent=(
                    (conf_change / before.confidence * 100) if before.confidence > 0 else 0.0
                ),
                improved=conf_change > 0,
            )
        )

        # Latency: lower is better
        lat_change = after.latency_ms - before.latency_ms
        deltas.append(
            PerformanceDelta(
                metric="latency_ms",
                before=before.latency_ms,
                after=after.latency_ms,
                absolute_change=lat_change,
                relative_change_percent=(
                    (lat_change / before.latency_ms * 100) if before.latency_ms > 0 else 0.0
                ),
                improved=lat_change < 0,
            )
        )

        # Error rate: lower is better
        err_change = after.error_rate - before.error_rate
        deltas.append(
            PerformanceDelta(
                metric="error_rate",
                before=before.error_rate,
                after=after.error_rate,
                absolute_change=err_change,
                relative_change_percent=(
                    (err_change / before.error_rate * 100) if before.error_rate > 0 else 0.0
                ),
                improved=err_change < 0,
            )
        )

        # Throughput: higher is better
        thr_change = after.throughput - before.throughput
        deltas.append(
            PerformanceDelta(
                metric="throughput",
                before=before.throughput,
                after=after.throughput,
                absolute_change=thr_change,
                relative_change_percent=(
                    (thr_change / before.throughput * 100) if before.throughput > 0 else 0.0
                ),
                improved=thr_change > 0,
            )
        )

        return deltas

    def _compute_confidence(
        self,
        before: list[PerformanceSnapshot],
        after: list[PerformanceSnapshot],
        deltas: list[PerformanceDelta],
    ) -> float:
        """Compute confidence score (0.0 to 1.0) for the evaluation."""
        # Sample size factor
        n_before = len(before)
        n_after = len(after)
        sample_factor = min(1.0, (n_before + n_after) / (2 * self.min_samples * 2))

        # Effect magnitude factor: consider ALL deltas, not just improved ones.
        # This ensures we are confident about both improvements and degradations.
        total_magnitude = 0.0
        for d in deltas:
            total_magnitude += abs(d.relative_change_percent) / 100.0
        effect_factor = min(1.0, total_magnitude / len(deltas) if deltas else 0.0)

        # Combined confidence
        return round(sample_factor * 0.5 + effect_factor * 0.5, 4)

    # ------------------------------------------------------------------
    # Queries
    # ------------------------------------------------------------------

    def get_recent_evaluations(self, count: int = 10) -> list[ChangeEvaluation]:
        """Return recent change evaluations."""
        with self._lock:
            return self._evaluations[-count:]

    def get_stats(self) -> dict[str, Any]:
        """Return collector statistics."""
        with self._lock:
            total = len(self._evaluations)
            kept = sum(1 for e in self._evaluations if e.recommendation == "keep")
            rolled_back = sum(1 for e in self._evaluations if e.recommendation == "rollback")
            inconclusive = sum(1 for e in self._evaluations if e.recommendation == "inconclusive")
            return {
                "total_evaluations": total,
                "kept": kept,
                "rolled_back": rolled_back,
                "inconclusive": inconclusive,
                "snapshots_recorded": len(self._snapshots),
                "min_samples": self.min_samples,
            }


# ---------------------------------------------------------------------------
# Convenience function
# ---------------------------------------------------------------------------


def create_feedback_collector(
    min_samples: int = DEFAULT_MIN_SAMPLES,
) -> PerformanceFeedbackCollector:
    """Create a performance feedback collector."""
    return PerformanceFeedbackCollector(min_samples=min_samples)


__all__ = [
    "PerformanceSnapshot",
    "PerformanceDelta",
    "ChangeEvaluation",
    "PerformanceFeedbackCollector",
    "create_feedback_collector",
    "DEFAULT_MIN_SAMPLES",
    "DEFAULT_CONFIDENCE_WEIGHT",
    "DEFAULT_LATENCY_WEIGHT",
    "DEFAULT_ERROR_RATE_WEIGHT",
    "DEFAULT_SIGNIFICANCE_THRESHOLD",
]
