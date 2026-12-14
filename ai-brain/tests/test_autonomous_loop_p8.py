"""Phase 8: Autonomous Loop tests."""

import tempfile

from brain_engine.self_learning.autonomous_loop import (
    AutonomousLoop,
    AutonomousLoopStats,
    CycleResult,
    create_autonomous_loop,
)


def test_cycle_result_to_dict() -> None:
    """CycleResult가 딕셔너리로 변환된다."""
    r = CycleResult(
        cycle_id="c1", triggered_by="manual",
        evaluation_score=0.8, meta_adapted=True,
        learners_adapted=["disassembly", "cfg"],
        deployment_success=True,
    )
    d = r.to_dict()
    assert d["cycle_id"] == "c1"
    assert d["evaluation_score"] == 0.8
    assert d["meta_adapted"] is True
    assert d["learners_adapted"] == ["disassembly", "cfg"]


def test_autonomous_loop_stats_to_dict() -> None:
    """AutonomousLoopStats가 딕셔너리로 변환된다."""
    s = AutonomousLoopStats(
        total_cycles=10, successful_cycles=8, failed_cycles=2,
        auto_triggered_cycles=3, rollbacks=1, is_running=True,
    )
    d = s.to_dict()
    assert d["total_cycles"] == 10
    assert d["is_running"] is True


def test_autonomous_loop_creation() -> None:
    """AutonomousLoop이 생성된다."""
    with tempfile.TemporaryDirectory() as td:
        loop = create_autonomous_loop(state_dir=td, auto_trigger_enabled=False)
        assert isinstance(loop, AutonomousLoop)
        assert loop.monitor is not None
        assert loop.evaluator is not None
        assert loop.meta_learner is not None
        assert loop.self_coder is not None


def test_run_cycle_manual() -> None:
    """수동 사이클 실행이 동작한다."""
    with tempfile.TemporaryDirectory() as td:
        loop = create_autonomous_loop(state_dir=td, auto_trigger_enabled=False)
        result = loop.run_cycle(triggered_by="manual")
        assert isinstance(result, CycleResult)
        assert result.cycle_id == "cycle_000001"
        assert result.triggered_by == "manual"


def test_run_cycle_auto_degradation() -> None:
    """성능 저하 자동 트리거 사이클이 동작한다."""
    with tempfile.TemporaryDirectory() as td:
        loop = create_autonomous_loop(state_dir=td, auto_trigger_enabled=True)
        # 성능 저하 시뮬레이션
        for _ in range(10):
            loop.record_inference(confidence=0.1, latency_ms=10.0, error=True)
        assert loop.monitor.is_degraded() is True
        result = loop.run_cycle(triggered_by="auto_degradation")
        assert result.triggered_by == "auto_degradation"


def test_get_stats() -> None:
    """통계 조회가 동작한다."""
    with tempfile.TemporaryDirectory() as td:
        loop = create_autonomous_loop(state_dir=td, auto_trigger_enabled=False)
        loop.run_cycle(triggered_by="manual")
        stats = loop.get_stats()
        assert stats.total_cycles == 1
        assert stats.is_running is False


def test_get_cycle_history() -> None:
    """사이클 이력 조회가 동작한다."""
    with tempfile.TemporaryDirectory() as td:
        loop = create_autonomous_loop(state_dir=td, auto_trigger_enabled=False)
        loop.run_cycle(triggered_by="manual")
        loop.run_cycle(triggered_by="manual")
        history = loop.get_cycle_history(count=5)
        assert len(history) == 2


def test_get_monitor_stats() -> None:
    """모니터 통계 조회가 동작한다."""
    with tempfile.TemporaryDirectory() as td:
        loop = create_autonomous_loop(state_dir=td, auto_trigger_enabled=False)
        loop.record_inference(confidence=0.8, latency_ms=10.0, error=False)
        stats = loop.get_monitor_stats()
        assert "avg_confidence" in stats


def test_register_cycle_callback() -> None:
    """사이클 콜백 등록이 동작한다."""
    with tempfile.TemporaryDirectory() as td:
        loop = create_autonomous_loop(state_dir=td, auto_trigger_enabled=False)
        callbacks = []
        loop.register_cycle_callback(lambda r: callbacks.append(r))
        loop.run_cycle(triggered_by="manual")
        assert len(callbacks) == 1


def test_register_alert_callback() -> None:
    """알림 콜백 등록이 동작한다."""
    with tempfile.TemporaryDirectory() as td:
        loop = create_autonomous_loop(state_dir=td, auto_trigger_enabled=False)
        alerts = []
        loop.register_alert_callback(lambda a: alerts.append(a))
        loop.record_inference(confidence=0.1, latency_ms=10.0, error=True)
        loop.record_inference(confidence=0.1, latency_ms=10.0, error=True)
        loop.record_inference(confidence=0.1, latency_ms=10.0, error=True)
        # 임계값(0.6) 이하 confidence로 여러 번 기록하면 알림 발생
        assert len(alerts) > 0


def test_create_autonomous_loop() -> None:
    """팩토리 함수가 동작한다."""
    with tempfile.TemporaryDirectory() as td:
        loop = create_autonomous_loop(state_dir=td)
        assert isinstance(loop, AutonomousLoop)
