"""Phase 8: Performance Monitor.

Collects real-time performance metrics and provides threshold-based alerts.
Determines trigger conditions for the autonomous loop.
"""

from __future__ import annotations

import time
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

DEFAULT_CONFIDENCE_THRESHOLD: float = 0.6
DEFAULT_ERROR_RATE_THRESHOLD: float = 0.2
DEFAULT_LATENCY_THRESHOLD_MS: float = 500.0
DEFAULT_WINDOW_SIZE: int = 100


# ---------------------------------------------------------------------------
# Data models
# ---------------------------------------------------------------------------


@dataclass
class PerformanceMetrics:
    """Performance metrics snapshot."""

    timestamp: float = field(default_factory=time.time)
    confidence: float = 0.0
    latency_ms: float = 0.0
    error_rate: float = 0.0
    inference_count: int = 0
    error_count: int = 0
    memory_usage_mb: float = 0.0

    def to_dict(self) -> dict[str, Any]:
        return {
            "timestamp": self.timestamp,
            "confidence": self.confidence,
            "latency_ms": self.latency_ms,
            "error_rate": self.error_rate,
            "inference_count": self.inference_count,
            "error_count": self.error_count,
            "memory_usage_mb": self.memory_usage_mb,
        }


@dataclass
class Alert:
    """Performance alert."""

    alert_id: str
    severity: str  # "info", "warning", "critical"
    message: str
    timestamp: float = field(default_factory=time.time)
    metric_name: str = ""
    current_value: float = 0.0
    threshold: float = 0.0

    def to_dict(self) -> dict[str, Any]:
        return {
            "alert_id": self.alert_id,
            "severity": self.severity,
            "message": self.message,
            "timestamp": self.timestamp,
            "metric_name": self.metric_name,
            "current_value": self.current_value,
            "threshold": self.threshold,
        }


# ---------------------------------------------------------------------------
# Performance monitor
# ---------------------------------------------------------------------------


class PerformanceMonitor:
    """Real-time performance monitor.

    Tracks inference confidence, latency, and error rate.
    Raises alerts when thresholds are exceeded.
    """

    def __init__(
        self,
        confidence_threshold: float = DEFAULT_CONFIDENCE_THRESHOLD,
        error_rate_threshold: float = DEFAULT_ERROR_RATE_THRESHOLD,
        latency_threshold_ms: float = DEFAULT_LATENCY_THRESHOLD_MS,
        window_size: int = DEFAULT_WINDOW_SIZE,
    ) -> None:
        self.confidence_threshold = max(0.0, min(1.0, confidence_threshold))
        self.error_rate_threshold = max(0.0, min(1.0, error_rate_threshold))
        self.latency_threshold_ms = max(0.0, latency_threshold_ms)
        self.window_size = max(1, window_size)

        self._metrics_history: list[PerformanceMetrics] = []
        self._alerts: list[Alert] = []
        self._alert_callbacks: list[Callable] = []
        self._counter = [0]

    def _next_id(self) -> str:
        self._counter[0] += 1
        return f"alert_{self._counter[0]:06d}"

    def record_inference(
        self,
        confidence: float,
        latency_ms: float,
        error: bool = False,
    ) -> None:
        """Record a single inference result."""
        metrics = PerformanceMetrics(
            confidence=max(0.0, min(1.0, confidence)),
            latency_ms=max(0.0, latency_ms),
            error_rate=1.0 if error else 0.0,
            inference_count=1,
            error_count=1 if error else 0,
        )
        self._metrics_history.append(metrics)
        if len(self._metrics_history) > self.window_size:
            self._metrics_history = self._metrics_history[-self.window_size:]

        self._check_thresholds(metrics)

    def _check_thresholds(self, metrics: PerformanceMetrics) -> None:
        """Check thresholds and raise alerts."""
        if metrics.confidence < self.confidence_threshold:
            self._raise_alert(
                severity="warning",
                message=(
                    f"Confidence below threshold: {metrics.confidence:.3f} < "
                    f"{self.confidence_threshold:.3f}"
                ),
                metric_name="confidence",
                current_value=metrics.confidence,
                threshold=self.confidence_threshold,
            )

        if metrics.latency_ms > self.latency_threshold_ms:
            self._raise_alert(
                severity="warning",
                message=(
                    f"Latency above threshold: {metrics.latency_ms:.1f}ms > "
                    f"{self.latency_threshold_ms:.1f}ms"
                ),
                metric_name="latency_ms",
                current_value=metrics.latency_ms,
                threshold=self.latency_threshold_ms,
            )

        if metrics.error_rate > self.error_rate_threshold:
            self._raise_alert(
                severity="critical",
                message=(
                    f"Error rate above threshold: {metrics.error_rate:.3f} > "
                    f"{self.error_rate_threshold:.3f}"
                ),
                metric_name="error_rate",
                current_value=metrics.error_rate,
                threshold=self.error_rate_threshold,
            )

    def _raise_alert(
        self,
        severity: str,
        message: str,
        metric_name: str,
        current_value: float,
        threshold: float,
    ) -> None:
        alert = Alert(
            alert_id=self._next_id(),
            severity=severity,
            message=message,
            metric_name=metric_name,
            current_value=current_value,
            threshold=threshold,
        )
        self._alerts.append(alert)
        for cb in self._alert_callbacks:
            try:
                cb(alert)
            except Exception:
                pass

    def get_recent_metrics(self, count: int = 10) -> list[PerformanceMetrics]:
        """Return recent metrics."""
        return self._metrics_history[-count:]

    def get_average_metrics(self) -> PerformanceMetrics:
        """Return average metrics."""
        if not self._metrics_history:
            return PerformanceMetrics()
        n = len(self._metrics_history)
        return PerformanceMetrics(
            confidence=sum(m.confidence for m in self._metrics_history) / n,
            latency_ms=sum(m.latency_ms for m in self._metrics_history) / n,
            error_rate=sum(m.error_rate for m in self._metrics_history) / n,
            inference_count=sum(m.inference_count for m in self._metrics_history),
            error_count=sum(m.error_count for m in self._metrics_history),
            memory_usage_mb=sum(m.memory_usage_mb for m in self._metrics_history) / n,
        )

    def get_recent_alerts(self, count: int = 10) -> list[Alert]:
        """Return recent alerts."""
        return self._alerts[-count:]

    def is_degraded(self) -> bool:
        """Determine if performance is degraded."""
        if not self._metrics_history:
            return False
        avg = self.get_average_metrics()
        return (
            avg.confidence < self.confidence_threshold
            or avg.error_rate > self.error_rate_threshold
        )

    def register_alert_callback(self, callback: Callable) -> None:
        """Register a callback to invoke on alert."""
        self._alert_callbacks.append(callback)

    def get_stats(self) -> dict[str, Any]:
        """Return monitor statistics."""
        avg = self.get_average_metrics()
        return {
            "total_inferences": avg.inference_count,
            "total_errors": avg.error_count,
            "avg_confidence": avg.confidence,
            "avg_latency_ms": avg.latency_ms,
            "avg_error_rate": avg.error_rate,
            "alert_count": len(self._alerts),
            "is_degraded": self.is_degraded(),
        }


# ---------------------------------------------------------------------------
# Convenience function
# ---------------------------------------------------------------------------


def create_performance_monitor(
    confidence_threshold: float = DEFAULT_CONFIDENCE_THRESHOLD,
    error_rate_threshold: float = DEFAULT_ERROR_RATE_THRESHOLD,
    latency_threshold_ms: float = DEFAULT_LATENCY_THRESHOLD_MS,
) -> PerformanceMonitor:
    """Create a performance monitor instance."""
    return PerformanceMonitor(
        confidence_threshold=confidence_threshold,
        error_rate_threshold=error_rate_threshold,
        latency_threshold_ms=latency_threshold_ms,
    )


__all__ = [
    "PerformanceMetrics",
    "Alert",
    "PerformanceMonitor",
    "create_performance_monitor",
    "DEFAULT_CONFIDENCE_THRESHOLD",
    "DEFAULT_ERROR_RATE_THRESHOLD",
    "DEFAULT_LATENCY_THRESHOLD_MS",
    "DEFAULT_WINDOW_SIZE",
]
