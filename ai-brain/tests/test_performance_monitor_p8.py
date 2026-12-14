"""Phase 8: Performance Monitor tests."""

from brain_engine.self_learning.performance_monitor import (
    Alert,
    PerformanceMetrics,
    PerformanceMonitor,
    create_performance_monitor,
)


def test_performance_metrics_to_dict() -> None:
    """PerformanceMetrics가 딕셔너리로 변환된다."""
    m = PerformanceMetrics(confidence=0.8, latency_ms=10.0, error_rate=0.0)
    d = m.to_dict()
    assert d["confidence"] == 0.8
    assert d["latency_ms"] == 10.0


def test_alert_to_dict() -> None:
    """Alert이 딕셔너리로 변환된다."""
    a = Alert(
        alert_id="a1", severity="warning", message="test alert",
        metric_name="confidence", current_value=0.5, threshold=0.6,
    )
    d = a.to_dict()
    assert d["alert_id"] == "a1"
    assert d["severity"] == "warning"


def test_monitor_record_inference() -> None:
    """추론 기록이 동작한다."""
    mon = PerformanceMonitor(confidence_threshold=0.5)
    mon.record_inference(confidence=0.8, latency_ms=10.0, error=False)
    mon.record_inference(confidence=0.9, latency_ms=5.0, error=False)
    stats = mon.get_stats()
    assert stats["total_inferences"] == 2
    assert stats["total_errors"] == 0


def test_monitor_degraded_detection() -> None:
    """성능 저하 감지가 동작한다."""
    mon = PerformanceMonitor(confidence_threshold=0.5, error_rate_threshold=0.1)
    for _ in range(10):
        mon.record_inference(confidence=0.2, latency_ms=10.0, error=True)
    assert mon.is_degraded() is True


def test_monitor_not_degraded() -> None:
    """정상 상태에서는 degraded=False."""
    mon = PerformanceMonitor(confidence_threshold=0.5)
    for _ in range(10):
        mon.record_inference(confidence=0.9, latency_ms=10.0, error=False)
    assert mon.is_degraded() is False


def test_monitor_alert_callback() -> None:
    """알림 콜백이 동작한다."""
    mon = PerformanceMonitor(confidence_threshold=0.5, error_rate_threshold=0.1)
    alerts_received = []
    mon.register_alert_callback(lambda a: alerts_received.append(a))
    for _ in range(5):
        mon.record_inference(confidence=0.1, latency_ms=10.0, error=True)
    assert len(alerts_received) > 0


def test_monitor_average_metrics() -> None:
    """평균 지표 계산이 동작한다."""
    mon = PerformanceMonitor()
    mon.record_inference(confidence=0.8, latency_ms=10.0, error=False)
    mon.record_inference(confidence=0.6, latency_ms=20.0, error=False)
    avg = mon.get_average_metrics()
    assert avg.confidence == 0.7
    assert avg.latency_ms == 15.0


def test_monitor_recent_alerts() -> None:
    """최근 알림 조회가 동작한다."""
    mon = PerformanceMonitor(confidence_threshold=0.5, error_rate_threshold=0.1)
    for _ in range(5):
        mon.record_inference(confidence=0.1, latency_ms=10.0, error=True)
    recent = mon.get_recent_alerts(count=3)
    assert len(recent) <= 3


def test_create_performance_monitor() -> None:
    """팩토리 함수가 동작한다."""
    mon = create_performance_monitor()
    assert isinstance(mon, PerformanceMonitor)


def test_monitor_stats() -> None:
    """통계 조회가 동작한다."""
    mon = PerformanceMonitor()
    mon.record_inference(confidence=0.8, latency_ms=10.0, error=False)
    stats = mon.get_stats()
    assert "is_degraded" in stats
    assert "avg_confidence" in stats
    assert "alert_count" in stats


def test_threshold_boundaries() -> None:
    """임계값 경계 조건이 동작한다."""
    mon = PerformanceMonitor(confidence_threshold=0.5)
    mon.record_inference(confidence=0.5, latency_ms=10.0, error=False)
    assert mon.is_degraded() is False  # exactly at threshold, not below
