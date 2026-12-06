"""
단위 테스트: MetacognitionEngine (메타인지 및 자기 수정 엔진)

검증 항목:
  - 인스턴스 생성 및 설정 로더 연동
  - 자기 평가 (신뢰도, 증거 일관성, 빈약한 대상)
  - 성능 모니터링 (예측 기록, 정확도 측정, 슬라이딩 윈도우)
  - 필요 수정 판정 (needs_revision)
  - 오류 탐지 (detect_errors)
  - 자기 수정 (self_correct)
  - 적응형 임계값 조정 (adjust_threshold)
  - 성찰 요약 (reflect)
  - 메트릭 조회 (get_metrics)
  - 기록 초기화 (reset)
  - 스레드 안전성
"""

from __future__ import annotations

import threading

import pytest

from brain_engine.metacognition import (
    CorrectionRecord,
    MetacognitionEngine,
    MetacognitiveAssessment,
    MetacognitionMetrics,
    PerformanceRecord,
)


class FixedConfigLoader:
    """고정 값을 반환하는 테스트용 설정 로더."""

    def get_float(self, section: str, key: str, default: float) -> float:
        if section == "metacognition" and key == "confidence_threshold":
            return 0.7
        return default

    def get_int(self, section: str, key: str, default: int) -> int:
        return default


# ---------------------------------------------------------------------------
# 인스턴스 생성
# ---------------------------------------------------------------------------


def test_metacognition_instantiation():
    """메타인지 엔진 인스턴스 생성."""
    engine = MetacognitionEngine()
    assert engine is not None
    assert engine.confidence_threshold == 0.6
    assert engine.accuracy_window == 100


def test_metacognition_with_config_loader():
    """설정 로더를 통한 임계값 주입."""
    engine = MetacognitionEngine(config_loader=FixedConfigLoader())
    assert engine.confidence_threshold == 0.7


def test_confidence_threshold_clamped():
    """임계값이 0.0~1.0 범위로 클램프된다."""
    engine = MetacognitionEngine(confidence_threshold=1.5)
    assert engine.confidence_threshold == 1.0
    engine = MetacognitionEngine(confidence_threshold=-0.5)
    assert engine.confidence_threshold == 0.0


# ---------------------------------------------------------------------------
# 자기 평가 (assess)
# ---------------------------------------------------------------------------


def test_assess_high_confidence_reliable():
    """높은 신뢰도 결과는 신뢰 가능 판정."""
    engine = MetacognitionEngine(confidence_threshold=0.6)
    result = engine.assess("하늘은 파랗다.", 0.9, evidence=["하늘은 파란색이다."])
    assert isinstance(result, MetacognitiveAssessment)
    assert result.is_reliable is True
    assert result.accuracy_estimate > 0.0


def test_assess_low_confidence_unreliable():
    """낮은 신뢰도 결과는 신뢰 불가 판정."""
    engine = MetacognitionEngine(confidence_threshold=0.6)
    result = engine.assess("아마 하늘은 파랗다.", 0.3)
    assert result.is_reliable is False
    assert len(result.issues) >= 1
    assert len(result.suggestions) >= 1


def test_assess_conflicting_evidence():
    """근거와 상반되는 결과는 신뢰 불가."""
    engine = MetacognitionEngine(confidence_threshold=0.5)
    result = engine.assess("하늘은 초록색이다.", 0.9, evidence=["땅은 평평하다."])
    assert result.is_reliable is False
    assert any("일관성" in issue for issue in result.issues)


def test_assess_empty_target():
    """빈 대상은 문제점으로 기록."""
    engine = MetacognitionEngine()
    result = engine.assess("", 0.9)
    assert result.is_reliable is False
    assert any("대상" in issue for issue in result.issues)


def test_assess_no_evidence_suggestion():
    """근거 없는 높은 신뢰도는 증거 첨부 제안."""
    engine = MetacognitionEngine(confidence_threshold=0.5)
    result = engine.assess("추론 결과이다.", 0.9)
    assert any("근거" in suggestion for suggestion in result.suggestions)


def test_assess_structure():
    """평가 결과 구조 검증."""
    engine = MetacognitionEngine()
    result = engine.assess("X이다.", 0.8)
    assert 0.0 <= result.confidence <= 1.0
    assert 0.0 <= result.accuracy_estimate <= 1.0
    assert isinstance(result.issues, list)
    assert isinstance(result.suggestions, list)


# ---------------------------------------------------------------------------
# 성능 모니터링 (record_prediction, evaluate_accuracy)
# ---------------------------------------------------------------------------


def test_record_prediction_correct():
    """정확한 예측 기록."""
    engine = MetacognitionEngine()
    record = engine.record_prediction("정답", actual="정답", confidence=0.9)
    assert isinstance(record, PerformanceRecord)
    assert record.correct is True


def test_record_prediction_incorrect():
    """잘못된 예측 기록."""
    engine = MetacognitionEngine()
    record = engine.record_prediction("오답", actual="정답", confidence=0.9)
    assert record.correct is False


def test_record_prediction_pending():
    """실제값 없는 예측은 판정 보류."""
    engine = MetacognitionEngine()
    record = engine.record_prediction("예측", confidence=0.5)
    assert record.correct is None


def test_evaluate_accuracy_empty():
    """기록이 없으면 정확도는 0.0."""
    engine = MetacognitionEngine()
    assert engine.evaluate_accuracy() == 0.0


def test_evaluate_accuracy_with_records():
    """기록 기반 정확도 측정."""
    engine = MetacognitionEngine(accuracy_window=10)
    engine.record_prediction("A", actual="A", confidence=0.9)
    engine.record_prediction("B", actual="C", confidence=0.8)
    engine.record_prediction("D", actual="D", confidence=0.7)
    accuracy = engine.evaluate_accuracy()
    assert accuracy == pytest.approx(2 / 3)


def test_recent_confidence_average():
    """최근 평균 신뢰도."""
    engine = MetacognitionEngine()
    engine.record_prediction("A", actual="A", confidence=0.8)
    engine.record_prediction("B", actual="B", confidence=0.6)
    assert engine.recent_confidence_average() == pytest.approx(0.7)


# ---------------------------------------------------------------------------
# 필요 수정 판정 (needs_revision)
# ---------------------------------------------------------------------------


def test_needs_revision_low_confidence():
    """낮은 신뢰도는 수정 필요."""
    engine = MetacognitionEngine(confidence_threshold=0.6)
    assert engine.needs_revision(0.3) is True


def test_needs_revision_high_confidence():
    """높은 신뢰도는 수정 불필요."""
    engine = MetacognitionEngine(confidence_threshold=0.6)
    assert engine.needs_revision(0.9) is False


def test_needs_revision_with_target():
    """대상 제공 시 추가 평가 반영."""
    engine = MetacognitionEngine(confidence_threshold=0.6)
    assert engine.needs_revision(0.9, target="") is True


# ---------------------------------------------------------------------------
# 오류 탐지 (detect_errors)
# ---------------------------------------------------------------------------


def test_detect_errors_low_confidence():
    """저신뢰도 항목 탐지."""
    engine = MetacognitionEngine(confidence_threshold=0.6)
    results = [("확실한 결과", 0.9), ("불확실한 결과", 0.2)]
    errors = engine.detect_errors(results)
    assert len(errors) == 1
    assert errors[0]["confidence"] == 0.2


def test_detect_errors_empty_result():
    """빈 결과 항목 탐지."""
    engine = MetacognitionEngine()
    errors = engine.detect_errors([("", 0.9)])
    assert len(errors) == 1


def test_detect_errors_no_errors():
    """오류 없는 경우 빈 리스트."""
    engine = MetacognitionEngine(confidence_threshold=0.5)
    errors = engine.detect_errors([("결과 A", 0.8), ("결과 B", 0.9)])
    assert errors == []


# ---------------------------------------------------------------------------
# 자기 수정 (self_correct)
# ---------------------------------------------------------------------------


def test_self_correct_no_change():
    """수정 불필요 시 원본 반환."""
    engine = MetacognitionEngine()
    assert engine.self_correct("정상 출력입니다.") == "정상 출력입니다."


def test_self_correct_empty_output():
    """빈 출력은 그대로 반환."""
    engine = MetacognitionEngine()
    assert engine.self_correct("") == ""


def test_self_correct_with_hint():
    """힌트 반영 수정."""
    engine = MetacognitionEngine()
    corrected = engine.self_correct("결과", hint="검증됨")
    assert "검증됨" in corrected


def test_self_correct_removes_hedge():
    """과도한 불확실성 표현 제거."""
    engine = MetacognitionEngine()
    corrected = engine.self_correct("아마도 결과일 것입니다.")
    assert "아마도" not in corrected


def test_self_correct_recorded():
    """수정 기록이 저장된다."""
    engine = MetacognitionEngine()
    engine.self_correct("짧", hint="보충")
    assert len(engine.get_corrections()) >= 1


# ---------------------------------------------------------------------------
# 적응형 임계값 조정 (adjust_threshold)
# ---------------------------------------------------------------------------


def test_adjust_threshold_low_accuracy_raises():
    """낮은 정확도는 임계값 상향."""
    engine = MetacognitionEngine(confidence_threshold=0.6, accuracy_window=10)
    for i in range(5):
        engine.record_prediction("A", actual="B", confidence=0.8)
    new_threshold = engine.adjust_threshold(target_accuracy=0.8)
    assert new_threshold > 0.6


def test_adjust_threshold_high_accuracy_lowers():
    """높은 정확도는 임계값 하향."""
    engine = MetacognitionEngine(confidence_threshold=0.8, accuracy_window=10)
    for i in range(10):
        engine.record_prediction("A", actual="A", confidence=0.9)
    new_threshold = engine.adjust_threshold(target_accuracy=0.8)
    assert new_threshold < 0.8


def test_adjust_threshold_no_records():
    """기록 없으면 임계값 유지."""
    engine = MetacognitionEngine(confidence_threshold=0.6)
    assert engine.adjust_threshold() == 0.6


# ---------------------------------------------------------------------------
# 성찰 및 메트릭 (reflect, get_metrics)
# ---------------------------------------------------------------------------


def test_reflect_non_empty():
    """성찰 요약은 비어 있지 않다."""
    engine = MetacognitionEngine()
    summary = engine.reflect()
    assert isinstance(summary, str)
    assert len(summary) > 0


def test_reflect_with_records():
    """기록이 있으면 성찰에 정확도 포함."""
    engine = MetacognitionEngine()
    engine.record_prediction("A", actual="A", confidence=0.9)
    summary = engine.reflect()
    assert "정확도" in summary or "예측 기록" in summary


def test_get_metrics_structure():
    """메트릭 구조 검증."""
    engine = MetacognitionEngine()
    metrics = engine.get_metrics()
    assert isinstance(metrics, MetacognitionMetrics)
    assert metrics.total_assessments == 0
    assert metrics.total_predictions == 0
    assert metrics.correct_predictions == 0
    assert 0.0 <= metrics.confidence_threshold <= 1.0


def test_get_metrics_after_activity():
    """활동 후 메트릭 반영."""
    engine = MetacognitionEngine(confidence_threshold=0.5)
    engine.assess("결과", 0.8)
    engine.record_prediction("A", actual="A", confidence=0.8)
    metrics = engine.get_metrics()
    assert metrics.total_assessments == 1
    assert metrics.total_predictions == 1
    assert metrics.correct_predictions == 1
    assert metrics.recent_accuracy == 1.0


# ---------------------------------------------------------------------------
# 저장소 및 초기화
# ---------------------------------------------------------------------------


def test_assessments_storage():
    """평가 기록 저장소."""
    engine = MetacognitionEngine()
    engine.assess("A", 0.9)
    engine.assess("B", 0.4)
    assert len(engine.get_assessments()) == 2


def test_corrections_storage():
    """수정 기록 저장소."""
    engine = MetacognitionEngine()
    engine.self_correct("짧", hint="보충")
    assert len(engine.get_corrections()) >= 1


def test_reset_clears_records():
    """초기화로 모든 기록 제거."""
    engine = MetacognitionEngine()
    engine.assess("A", 0.9)
    engine.record_prediction("A", actual="A", confidence=0.9)
    engine.self_correct("짧", hint="보충")
    engine.reset()
    assert len(engine.get_assessments()) == 0
    assert len(engine.get_corrections()) == 0


# ---------------------------------------------------------------------------
# 스레드 안전성
# ---------------------------------------------------------------------------


def test_thread_safety_concurrent_assess():
    """동시 평가 호출 안전성."""
    engine = MetacognitionEngine()
    errors = []

    def worker(thread_id: int):
        try:
            for i in range(20):
                engine.assess(f"대상 {thread_id}-{i}", 0.8)
                engine.record_prediction(f"예측 {thread_id}-{i}", confidence=0.8)
        except Exception as exc:  # pragma: no cover - 방어 코드
            errors.append(str(exc))

    threads = [threading.Thread(target=worker, args=(t,)) for t in range(5)]
    for th in threads:
        th.start()
    for th in threads:
        th.join()

    assert len(errors) == 0, f"동시성 오류: {errors}"
    assert len(engine.get_assessments()) == 100
