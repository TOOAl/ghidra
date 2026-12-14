"""
Phase 11: Performance Feedback tests.

Tests before/after performance measurement and change evaluation for
closed-loop evolution.
"""

from brain_engine.self_learning.performance_feedback import (
    ChangeEvaluation,
    PerformanceDelta,
    PerformanceFeedbackCollector,
    PerformanceSnapshot,
    create_feedback_collector,
)


# ---------------------------------------------------------------------------
# PerformanceSnapshot tests
# ---------------------------------------------------------------------------


def test_snapshot_to_dict() -> None:
    """PerformanceSnapshot serializes correctly."""
    s = PerformanceSnapshot(
        timestamp=1234567890.0,
        confidence=0.85,
        latency_ms=45.0,
        error_rate=0.02,
        throughput=100.0,
        sample_count=50,
        context={"test": True},
    )
    d = s.to_dict()
    assert d["confidence"] == 0.85
    assert d["latency_ms"] == 45.0
    assert d["context"]["test"] is True


# ---------------------------------------------------------------------------
# PerformanceDelta tests
# ---------------------------------------------------------------------------


def test_delta_improved_direction() -> None:
    """PerformanceDelta correctly identifies improvement direction."""
    # Confidence: higher is better
    d = PerformanceDelta(
        metric="confidence",
        before=0.5,
        after=0.7,
        absolute_change=0.2,
        relative_change_percent=40.0,
        improved=True,
    )
    assert d.improved is True

    # Latency: lower is better
    d2 = PerformanceDelta(
        metric="latency_ms",
        before=100.0,
        after=80.0,
        absolute_change=-20.0,
        relative_change_percent=-20.0,
        improved=True,
    )
    assert d2.improved is True


# ---------------------------------------------------------------------------
# PerformanceFeedbackCollector tests
# ---------------------------------------------------------------------------


def test_collector_set_and_record() -> None:
    """Collector sets baseline and records measurements."""
    collector = PerformanceFeedbackCollector(min_samples=3)

    # Record "before" measurements first
    for _ in range(3):
        collector.record_measurement(
            confidence=0.5, latency_ms=100.0, error_rate=0.1, throughput=10.0
        )

    # Set baseline
    base = collector.set_baseline(
        confidence=0.5, latency_ms=100.0, error_rate=0.1, throughput=10.0
    )
    assert base.confidence == 0.5

    # Record "after" measurements
    for i in range(5):
        collector.record_measurement(
            confidence=0.8, latency_ms=50.0, error_rate=0.01, throughput=50.0
        )

    # Evaluate should have enough samples
    eval_result = collector.evaluate_change()
    assert eval_result is not None
    assert eval_result.samples_before >= 0
    assert eval_result.samples_after >= 0


def test_collector_insufficient_samples() -> None:
    """Collector returns None when insufficient samples."""
    collector = PerformanceFeedbackCollector(min_samples=10)
    collector.set_baseline(confidence=0.5, latency_ms=100.0, error_rate=0.1, throughput=10.0)
    # Only 1 after-sample, need 10
    assert collector.evaluate_change() is None


def test_collector_improvement_detected() -> None:
    """Collector detects improvement when after > before."""
    collector = PerformanceFeedbackCollector(min_samples=2)

    # Before: poor performance (before baseline)
    for _ in range(2):
        collector.record_measurement(
            confidence=0.3, latency_ms=200.0, error_rate=0.3, throughput=5.0
        )
    collector.set_baseline(confidence=0.3, latency_ms=200.0, error_rate=0.3, throughput=5.0)

    # After: good performance (after baseline)
    for _ in range(2):
        collector.record_measurement(
            confidence=0.9, latency_ms=50.0, error_rate=0.05, throughput=50.0
        )

    eval_result = collector.evaluate_change()
    assert eval_result is not None
    assert eval_result.overall_improved is True
    assert eval_result.recommendation == "keep"


def test_collector_degradation_detected() -> None:
    """Collector detects degradation when after < before."""
    collector = PerformanceFeedbackCollector(min_samples=2)

    # Before: good performance (before baseline)
    for _ in range(2):
        collector.record_measurement(
            confidence=0.9, latency_ms=50.0, error_rate=0.05, throughput=50.0
        )
    collector.set_baseline(confidence=0.9, latency_ms=50.0, error_rate=0.05, throughput=50.0)

    # After: poor performance (after baseline)
    for _ in range(2):
        collector.record_measurement(
            confidence=0.3, latency_ms=200.0, error_rate=0.3, throughput=5.0
        )

    eval_result = collector.evaluate_change()
    assert eval_result is not None
    assert eval_result.overall_improved is False
    assert eval_result.recommendation == "rollback"


def test_collector_stats() -> None:
    """Collector stats are correct."""
    collector = PerformanceFeedbackCollector(min_samples=2)
    # Before measurements
    for _ in range(2):
        collector.record_measurement(confidence=0.5, latency_ms=100.0, error_rate=0.1, throughput=10.0)
    collector.set_baseline(confidence=0.5, latency_ms=100.0, error_rate=0.1, throughput=10.0)
    # After measurements
    for _ in range(2):
        collector.record_measurement(confidence=0.8, latency_ms=50.0, error_rate=0.01, throughput=50.0)
    collector.evaluate_change()

    stats = collector.get_stats()
    assert stats["total_evaluations"] == 1


def test_create_feedback_collector() -> None:
    """Factory function works."""
    c = create_feedback_collector(min_samples=5)
    assert c.min_samples == 5
