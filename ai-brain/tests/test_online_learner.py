"""
단위 테스트: OnlineLearner (온라인 학습기)

검증 항목:
  - 파라미터 설정 및 조회
  - 보상 기반 파라미터 업데이트
  - 경험 기반 학습
  - 전이 학습
  - 학습 곡선 및 수렴 분석
  - 통계 조회
  - 상태 직렬화/복원
  - 스레드 안전성
"""

from __future__ import annotations

import threading

import pytest

from brain_engine.online_learner import (
    LearningCurve,
    LearningRecord,
    OnlineLearner,
)


class FixedConfigLoader:
    def get_float(self, section, key, default):
        return default

    def get_int(self, section, key, default):
        return default


# ---------------------------------------------------------------------------
# 인스턴스 생성
# ---------------------------------------------------------------------------


def test_online_learner_instantiation():
    ol = OnlineLearner()
    assert ol is not None
    assert ol.learning_rate == 0.1
    assert ol.reward_discount == 0.95


def test_online_learner_with_config():
    ol = OnlineLearner(config_loader=FixedConfigLoader())
    assert ol.learning_rate == 0.1


# ---------------------------------------------------------------------------
# 파라미터 관리
# ---------------------------------------------------------------------------


def test_set_and_get_parameter():
    ol = OnlineLearner()
    ol.set_parameter("confidence_threshold", 0.7)
    assert ol.get_parameter("confidence_threshold") == 0.7


def test_get_parameter_default():
    ol = OnlineLearner()
    assert ol.get_parameter("nonexistent", default=0.5) == 0.5


def test_parameter_clamped():
    ol = OnlineLearner(min_value=0.0, max_value=1.0)
    ol.set_parameter("x", 1.5)
    assert ol.get_parameter("x") == 1.0
    ol.set_parameter("x", -0.5)
    assert ol.get_parameter("x") == 0.0


# ---------------------------------------------------------------------------
# 보상 기반 학습
# ---------------------------------------------------------------------------


def test_update_with_reward_high():
    ol = OnlineLearner(learning_rate=0.1)
    ol.set_parameter("x", 0.5)
    new_value = ol.update_with_reward("x", reward=1.0)
    assert new_value > 0.5  # 높은 보상은 값을 상향


def test_update_with_reward_low():
    ol = OnlineLearner(learning_rate=0.1)
    ol.set_parameter("x", 0.5)
    new_value = ol.update_with_reward("x", reward=0.0)
    assert new_value < 0.5  # 낮은 보상은 값을 하향


def test_update_with_reward_neutral():
    ol = OnlineLearner(learning_rate=0.1)
    ol.set_parameter("x", 0.5)
    new_value = ol.update_with_reward("x", reward=0.5)
    assert new_value == 0.5  # 중립 보상은 변화 없음


# ---------------------------------------------------------------------------
# 경험 기반 학습
# ---------------------------------------------------------------------------


def test_update_from_experience_success():
    ol = OnlineLearner(learning_rate=0.1)
    ol.set_parameter("confidence_threshold", 0.6)
    new_value = ol.update_from_experience(
        problem_text="날씨가 좋다",
        solution_text="산책하자",
        outcome="success",
        confidence=0.9,
        parameter_name="confidence_threshold",
    )
    assert new_value > 0.6  # 성공 + 높은 신뢰도는 임계값 상향


def test_update_from_experience_failure():
    ol = OnlineLearner(learning_rate=0.1)
    ol.set_parameter("confidence_threshold", 0.6)
    new_value = ol.update_from_experience(
        problem_text="날씨가 좋다",
        solution_text="산책하자",
        outcome="failure",
        confidence=0.9,
        parameter_name="confidence_threshold",
    )
    assert new_value < 0.6  # 실패는 임계값 하향


# ---------------------------------------------------------------------------
# 전이 학습
# ---------------------------------------------------------------------------


def test_transfer_knowledge():
    ol = OnlineLearner()
    ol.set_transfer_weight("domain_a", "domain_b", 0.5)
    ol.set_parameter("threshold", 0.3)

    transferred = ol.transfer_knowledge(
        source_domain="domain_a",
        target_domain="domain_b",
        source_parameters={"threshold": 0.8},
    )
    assert "threshold" in transferred
    # 0.3 * 0.5 + 0.8 * 0.5 = 0.55
    assert transferred["threshold"] == pytest.approx(0.55)
    assert ol.get_parameter("threshold") == pytest.approx(0.55)


def test_transfer_knowledge_zero_weight():
    ol = OnlineLearner()
    ol.set_transfer_weight("domain_a", "domain_b", 0.0)
    ol.set_parameter("threshold", 0.3)
    transferred = ol.transfer_knowledge(
        source_domain="domain_a",
        target_domain="domain_b",
        source_parameters={"threshold": 0.8},
    )
    assert transferred == {}


# ---------------------------------------------------------------------------
# 학습 곡선 및 수렴 분석
# ---------------------------------------------------------------------------


def test_learning_curve():
    ol = OnlineLearner()
    ol.set_parameter("x", 0.5)
    ol.update_with_reward("x", 0.8)
    ol.update_with_reward("x", 0.9)
    curve = ol.get_learning_curve("x")
    assert curve is not None
    assert len(curve.values) >= 2


def test_analyze_convergence_insufficient():
    ol = OnlineLearner()
    result = ol.analyze_convergence("x", window=10)
    assert result["converged"] is False
    assert result["reason"] == "insufficient_data"


# ---------------------------------------------------------------------------
# 통계
# ---------------------------------------------------------------------------


def test_get_stats_empty():
    ol = OnlineLearner()
    stats = ol.get_stats()
    assert stats["total_updates"] == 0
    assert stats["average_reward"] == 0.0


def test_get_stats_with_updates():
    ol = OnlineLearner()
    ol.update_with_reward("x", 0.8)
    ol.update_with_reward("x", 0.9)
    stats = ol.get_stats()
    assert stats["total_updates"] == 2
    assert stats["average_reward"] == pytest.approx(0.85)


# ---------------------------------------------------------------------------
# 상태 직렬화/복원
# ---------------------------------------------------------------------------


def test_state_roundtrip():
    ol = OnlineLearner()
    ol.set_parameter("x", 0.7)
    ol.update_with_reward("x", 0.8)
    state = ol.to_dict()
    # update_with_reward("x", 0.8) 후: 0.7 + 0.1*(0.8-0.5) = 0.73
    assert state["parameters"]["x"] == pytest.approx(0.73)

    ol2 = OnlineLearner()
    ol2.set_state(state)
    assert ol2.get_parameter("x") == pytest.approx(0.73)


# ---------------------------------------------------------------------------
# 스레드 안전성
# ---------------------------------------------------------------------------


def test_thread_safety():
    ol = OnlineLearner()
    errors = []

    def worker(tid):
        try:
            for i in range(20):
                ol.update_with_reward(f"param_{tid}", 0.5 + i * 0.01)
        except Exception as exc:
            errors.append(str(exc))

    threads = [threading.Thread(target=worker, args=(t,)) for t in range(5)]
    for th in threads:
        th.start()
    for th in threads:
        th.join()

    assert len(errors) == 0, f"동시성 오류: {errors}"
