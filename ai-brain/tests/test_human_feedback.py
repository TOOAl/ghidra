"""
단위 테스트: HumanFeedbackSystem (인간 피드백 루프)

검증 항목:
  - 피드백 제출 및 조회
  - 평점 검증 (1~5 범위)
  - 보상 모델 생성 및 예측
  - 피드백 기반 특성 가중치 업데이트
  - 파라미터 조정 권고
  - 통계 조회
  - 상태 직렬화/복원
  - 스레드 안전성
"""

from __future__ import annotations

import threading

import pytest

from brain_engine.human_feedback import (
    FeedbackEntry,
    HumanFeedbackSystem,
    RewardModel,
)


class FixedConfigLoader:
    def get_int(self, section, key, default):
        return default


# ---------------------------------------------------------------------------
# 인스턴스 생성
# ---------------------------------------------------------------------------


def test_human_feedback_instantiation():
    hfs = HumanFeedbackSystem()
    assert hfs is not None


def test_human_feedback_with_config():
    hfs = HumanFeedbackSystem(config_loader=FixedConfigLoader())
    assert hfs.max_feedback_entries == 10000


# ---------------------------------------------------------------------------
# 피드백 제출
# ---------------------------------------------------------------------------


def test_submit_feedback():
    hfs = HumanFeedbackSystem()
    fid = hfs.submit_feedback(
        output_id="out_1",
        rating=4.5,
        user_id="user1",
        accuracy_rating=4.0,
        usefulness_rating=5.0,
        comment="좋은 답변입니다",
        context="test",
    )
    assert fid.startswith("fb_")
    entry = hfs.get_feedback("out_1")
    assert entry is not None
    assert entry.rating == 4.5
    assert entry.comment == "좋은 답변입니다"


def test_rating_clamped():
    hfs = HumanFeedbackSystem()
    hfs.submit_feedback("out_1", rating=6.0)  # 5.0보다 큼
    entry = hfs.get_feedback("out_1")
    assert entry.rating == 5.0

    hfs.submit_feedback("out_2", rating=0.0)  # 1.0보다 작음
    entry = hfs.get_feedback("out_2")
    assert entry.rating == 1.0


def test_get_feedback_not_found():
    hfs = HumanFeedbackSystem()
    assert hfs.get_feedback("nonexistent") is None


# ---------------------------------------------------------------------------
# 보상 모델
# ---------------------------------------------------------------------------


def test_predict_reward_no_feedback():
    hfs = HumanFeedbackSystem()
    # 피드백이 없으면 기본값 0.5
    reward = hfs.predict_reward("out_new")
    assert reward == 0.5


def test_predict_reward_with_feedback():
    hfs = HumanFeedbackSystem()
    hfs.submit_feedback("out_1", rating=5.0)
    reward = hfs.predict_reward("out_1")
    # 실제 피드백이 있으면 실제 보상을 반환
    assert reward == 1.0  # (5.0 - 1.0) / 4.0 = 1.0


def test_record_reward_prediction():
    hfs = HumanFeedbackSystem()
    hfs.record_reward_prediction("out_1", predicted_reward=0.8)
    reward = hfs.predict_reward("out_1")
    assert reward == 0.8


# ---------------------------------------------------------------------------
# 피드백 기반 파라미터 조정
# ---------------------------------------------------------------------------


def test_get_parameter_adjustments_low_rating():
    hfs = HumanFeedbackSystem()
    # 낮은 평점 여러 개 제출
    for i in range(5):
        hfs.submit_feedback(f"out_{i}", rating=2.0)
    adjustments = hfs.get_parameter_adjustments()
    assert "confidence_threshold" in adjustments


def test_get_parameter_adjustments_high_rating():
    hfs = HumanFeedbackSystem()
    for i in range(5):
        hfs.submit_feedback(f"out_{i}", rating=4.5)
    adjustments = hfs.get_parameter_adjustments()
    # 높은 평점은 임계값 하향 (유연함)
    assert adjustments.get("confidence_threshold", 0) <= 0


# ---------------------------------------------------------------------------
# 통계
# ---------------------------------------------------------------------------


def test_get_stats_empty():
    hfs = HumanFeedbackSystem()
    stats = hfs.get_stats()
    assert stats["total_feedback"] == 0
    assert stats["average_rating"] == 0.0


def test_get_stats_with_feedback():
    hfs = HumanFeedbackSystem()
    hfs.submit_feedback("out_1", rating=4.0)
    hfs.submit_feedback("out_2", rating=5.0)
    hfs.submit_feedback("out_3", rating=3.0)
    stats = hfs.get_stats()
    assert stats["total_feedback"] == 3
    assert stats["average_rating"] == pytest.approx(4.0)


# ---------------------------------------------------------------------------
# 상태 직렬화/복원
# ---------------------------------------------------------------------------


def test_state_roundtrip():
    hfs = HumanFeedbackSystem()
    hfs.submit_feedback("out_1", rating=4.0, comment="좋음")
    state = hfs.to_dict()
    assert len(state["feedback_entries"]) == 1

    hfs2 = HumanFeedbackSystem()
    hfs2.set_state(state)
    restored = hfs2.get_all_feedback()
    assert len(restored) == 1
    assert restored[0].output_id == "out_1"


# ---------------------------------------------------------------------------
# 스레드 안전성
# ---------------------------------------------------------------------------


def test_thread_safety():
    hfs = HumanFeedbackSystem()
    errors = []

    def worker(tid):
        try:
            for i in range(20):
                hfs.submit_feedback(f"out_{tid}_{i}", rating=3.0 + i * 0.1)
        except Exception as exc:
            errors.append(str(exc))

    threads = [threading.Thread(target=worker, args=(t,)) for t in range(5)]
    for th in threads:
        th.start()
    for th in threads:
        th.join()

    assert len(errors) == 0, f"동시성 오류: {errors}"
    assert len(hfs.get_all_feedback()) == 100
