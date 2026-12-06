"""
단위 테스트: SelfImprovementEngine (자기 개선 루프 엔진)

검증 항목:
  - 인스턴스 생성 및 설정 로더 연동
  - 성능 스냅샷 기록 및 조회
  - 추세 분석 (향상/하락/정체/데이터 부족)
  - 단순 기울기 계산
  - 개선 제안 생성 (정확도, 신뢰도, 추세 기반)
  - 제안 적용 및 미적용/존재하지 않는 ID 처리
  - 제안 결과 기록
  - 제안 롤백
  - 개선 사이클 실행 (제안 생성 → 적용 → 요약)
  - 사이클/제안/적용 제안 조회
  - 초기화 (reset)
  - 스레드 안전성
"""

from __future__ import annotations

import threading

import pytest

from brain_engine.self_improvement import (
    ImprovementCycle,
    ImprovementProposal,
    PerformanceSnapshot,
    SelfImprovementEngine,
)


class FixedConfigLoader:
    """테스트용 설정 로더."""

    def get_int(self, section: str, key: str, default: int) -> int:
        return default


# ---------------------------------------------------------------------------
# 인스턴스 생성
# ---------------------------------------------------------------------------


def test_self_improvement_instantiation():
    """자기 개선 엔진 인스턴스 생성."""
    engine = SelfImprovementEngine()
    assert engine is not None
    assert engine.trend_window == 10
    assert engine.min_samples_for_trend == 3


def test_self_improvement_with_config_loader():
    """설정 로더 연동."""
    engine = SelfImprovementEngine(config_loader=FixedConfigLoader())
    assert engine.trend_window == 10


# ---------------------------------------------------------------------------
# 성능 기록
# ---------------------------------------------------------------------------


def test_record_performance():
    """성능 스냅샷 기록."""
    engine = SelfImprovementEngine()
    snapshot = engine.record_performance("accuracy", 0.8, context="cycle-1")
    assert isinstance(snapshot, PerformanceSnapshot)
    assert snapshot.metric_name == "accuracy"
    assert snapshot.value == 0.8
    assert snapshot.context == "cycle-1"


def test_get_recent_performance():
    """최근 성능 스냅샷 조회."""
    engine = SelfImprovementEngine(trend_window=2)
    engine.record_performance("accuracy", 0.5)
    engine.record_performance("accuracy", 0.7)
    engine.record_performance("accuracy", 0.9)
    recent = engine.get_recent_performance("accuracy")
    assert len(recent) == 2
    assert recent[0].value == 0.7
    assert recent[1].value == 0.9


def test_get_recent_performance_unknown_metric():
    """없던 지표는 빈 리스트."""
    engine = SelfImprovementEngine()
    assert engine.get_recent_performance("nonexistent") == []


# ---------------------------------------------------------------------------
# 추세 분석
# ---------------------------------------------------------------------------


def test_analyze_trend_improving():
    """상승 추세."""
    engine = SelfImprovementEngine(trend_window=6, min_samples_for_trend=2)
    for v in [0.4, 0.5, 0.6, 0.8]:
        engine.record_performance("accuracy", v)
    assert engine.analyze_trend("accuracy") == "improving"


def test_analyze_trend_declining():
    """하락 추세."""
    engine = SelfImprovementEngine(trend_window=6, min_samples_for_trend=2)
    for v in [0.9, 0.7, 0.5, 0.3]:
        engine.record_performance("accuracy", v)
    assert engine.analyze_trend("accuracy") == "declining"


def test_analyze_trend_stable():
    """정체 추세."""
    engine = SelfImprovementEngine(trend_window=6, min_samples_for_trend=2)
    for v in [0.5, 0.5, 0.5, 0.5]:
        engine.record_performance("accuracy", v)
    assert engine.analyze_trend("accuracy") == "stable"


def test_analyze_trend_insufficient_data():
    """샘플 부족하면 insufficient_data."""
    engine = SelfImprovementEngine(min_samples_for_trend=5)
    engine.record_performance("accuracy", 0.5)
    engine.record_performance("accuracy", 0.7)
    assert engine.analyze_trend("accuracy") == "insufficient_data"


def test_analyze_trend_unknown_metric():
    """기록 없으면 insufficient_data."""
    engine = SelfImprovementEngine()
    assert engine.analyze_trend("unknown") == "insufficient_data"


def test_slope():
    """단순 기울기 계산."""
    engine = SelfImprovementEngine()
    engine.record_performance("accuracy", 0.4)
    engine.record_performance("accuracy", 0.9)
    assert engine.slope("accuracy") == pytest.approx(0.5)

    engine2 = SelfImprovementEngine()
    engine2.record_performance("accuracy", 0.4)
    assert engine2.slope("accuracy") == 0.0


# ---------------------------------------------------------------------------
# 개선 제안 생성
# ---------------------------------------------------------------------------


def test_propose_improvements_low_accuracy():
    """낮은 정확도 → 개선 제안 생성."""
    engine = SelfImprovementEngine()
    proposals = engine.propose_improvements({"accuracy": 0.4})
    assert len(proposals) >= 1
    assert any(p.area == "accuracy_strategy" for p in proposals)


def test_propose_improvements_high_accuracy():
    """높은 정확도 → 전략 완화 제안."""
    engine = SelfImprovementEngine()
    proposals = engine.propose_improvements({"accuracy": 0.95})
    assert len(proposals) >= 1


def test_propose_improvements_low_confidence():
    """낮은 신뢰도 → 보정 제안."""
    engine = SelfImprovementEngine()
    proposals = engine.propose_improvements(
        {"average_confidence": 0.3}
    )
    assert any(p.area == "confidence_calibration" for p in proposals)


def test_propose_improvements_declining_trend():
    """하락 추세 → 추세 개선 제안."""
    engine = SelfImprovementEngine(trend_window=6, min_samples_for_trend=2)
    for v in [0.8, 0.6, 0.4, 0.2]:
        engine.record_performance("accuracy", v)
    proposals = engine.propose_improvements({"accuracy": 0.2})
    assert any(p.area == "accuracy_trend" for p in proposals)


def test_propose_improvements_empty():
    """지표 없으면 제안이 없거나 최소한 구조가 유효."""
    engine = SelfImprovementEngine()
    proposals = engine.propose_improvements({})
    assert isinstance(proposals, list)


def test_proposal_structure():
    """제안 필드 구조."""
    engine = SelfImprovementEngine()
    proposals = engine.propose_improvements({"accuracy": 0.3})
    if proposals:
        p = proposals[0]
        assert isinstance(p, ImprovementProposal)
        assert p.proposal_id.startswith("prop_")
        assert 0.0 <= p.expected_impact <= 1.0
        assert p.applied is False


# ---------------------------------------------------------------------------
# 제안 적용 및 결과
# ---------------------------------------------------------------------------


def test_apply_proposal():
    """제안 적용."""
    engine = SelfImprovementEngine()
    proposals = engine.propose_improvements({"accuracy": 0.3})
    assert len(proposals) >= 1
    assert engine.apply_proposal(proposals[0].proposal_id) is True
    assert proposals[0].applied is True
    assert proposals[0].applied_at is not None


def test_apply_proposal_already_applied():
    """이미 적용된 제안은 재적용해도 True."""
    engine = SelfImprovementEngine()
    proposals = engine.propose_improvements({"accuracy": 0.3})
    engine.apply_proposal(proposals[0].proposal_id)
    assert engine.apply_proposal(proposals[0].proposal_id) is True


def test_apply_proposal_unknown_id():
    """존재하지 않는 제안 ID는 False."""
    engine = SelfImprovementEngine()
    assert engine.apply_proposal("prop_9999") is False


def test_set_proposal_result():
    """제안 결과 기록."""
    engine = SelfImprovementEngine()
    proposals = engine.propose_improvements({"accuracy": 0.3})
    engine.apply_proposal(proposals[0].proposal_id)
    assert engine.set_proposal_result(proposals[0].proposal_id, "success") is True
    assert proposals[0].result == "success"


def test_set_proposal_result_unknown_id():
    """존재하지 않는 제안 결과 기록은 False."""
    engine = SelfImprovementEngine()
    assert engine.set_proposal_result("prop_9999", "success") is False


def test_rollback_proposal():
    """제안 롤백."""
    engine = SelfImprovementEngine()
    proposals = engine.propose_improvements({"accuracy": 0.3})
    engine.apply_proposal(proposals[0].proposal_id)
    assert engine.rollback_proposal(proposals[0].proposal_id) is True
    assert proposals[0].applied is False
    assert proposals[0].result == "rolled_back"


def test_rollback_not_applied():
    """미적용 제안 롤백은 False."""
    engine = SelfImprovementEngine()
    proposals = engine.propose_improvements({"accuracy": 0.3})
    assert engine.rollback_proposal(proposals[0].proposal_id) is False


def test_rollback_unknown_id():
    """존재하지 않는 제안 롤백은 False."""
    engine = SelfImprovementEngine()
    assert engine.rollback_proposal("prop_9999") is False


# ---------------------------------------------------------------------------
# 개선 사이클
# ---------------------------------------------------------------------------


def test_run_improvement_cycle():
    """개선 사이클 실행."""
    engine = SelfImprovementEngine()
    cycle = engine.run_improvement_cycle({"accuracy": 0.4})
    assert isinstance(cycle, ImprovementCycle)
    assert cycle.cycle_id.startswith("cycle_")
    assert cycle.applied_count >= 0
    assert len(cycle.summary) > 0


def test_cycle_structure():
    """사이클 결과 구조."""
    engine = SelfImprovementEngine()
    cycle = engine.run_improvement_cycle({"accuracy": 0.95})
    assert isinstance(cycle.proposals, list)
    assert cycle.timestamp > 0


def test_get_cycles():
    """사이클 목록 조회."""
    engine = SelfImprovementEngine()
    engine.run_improvement_cycle({"accuracy": 0.5})
    engine.run_improvement_cycle({"accuracy": 0.5})
    assert len(engine.get_cycles()) == 2


def test_get_applied_proposals():
    """적용된 제안만 조회."""
    engine = SelfImprovementEngine()
    proposals = engine.propose_improvements({"accuracy": 0.3})
    engine.apply_proposal(proposals[0].proposal_id)
    applied = engine.get_applied_proposals()
    assert len(applied) >= 1
    assert all(p.applied for p in applied)


# ---------------------------------------------------------------------------
# 초기화
# ---------------------------------------------------------------------------


def test_reset_clears_records():
    """초기화로 모든 기록 제거."""
    engine = SelfImprovementEngine()
    engine.record_performance("accuracy", 0.5)
    engine.propose_improvements({"accuracy": 0.3})
    engine.run_improvement_cycle({"accuracy": 0.3})
    engine.reset()
    assert engine.get_recent_performance("accuracy") == []
    assert engine.get_proposals() == []
    assert engine.get_cycles() == []


# ---------------------------------------------------------------------------
# 스레드 안전성
# ---------------------------------------------------------------------------


def test_thread_safety_concurrent_record():
    """동시 기록 호출 안전성."""
    engine = SelfImprovementEngine()
    errors = []

    def worker(thread_id: int):
        try:
            for i in range(20):
                engine.record_performance("accuracy", 0.5 + i * 0.01)
                engine.analyze_trend("accuracy")
        except Exception as exc:  # pragma: no cover - 방어 코드
            errors.append(str(exc))

    threads = [threading.Thread(target=worker, args=(t,)) for t in range(5)]
    for th in threads:
        th.start()
    for th in threads:
        th.join()

    assert len(errors) == 0, f"동시성 오류: {errors}"
    total = sum(len(v) for v in engine._snapshots.values())
    assert total == 100
