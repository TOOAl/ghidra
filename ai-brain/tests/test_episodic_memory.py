"""
단위 테스트: EpisodicMemory (에피소딕 메모리 시스템)

검증 항목:
  - 경험 에피소드 저장 및 조회
  - 유사도 기반 경험 회상
  - 성공 경험만 회상
  - 최대 에피소드 수 제한 및 오래된 것 제거
  - 경험 중요도 감쇠
  - 결과 업데이트 (피드백 반영)
  - 통계 조회
  - 상태 직렬화/복원
  - 스레드 안전성
"""

from __future__ import annotations

import threading

import pytest

from brain_engine.episodic_memory import (
    ExperienceEpisode,
    EpisodicMemory,
    MemoryQuery,
)


class FixedConfigLoader:
    def get_int(self, section, key, default):
        return default

    def get_float(self, section, key, default):
        return default


# ---------------------------------------------------------------------------
# 인스턴스 생성
# ---------------------------------------------------------------------------


def test_episodic_memory_instantiation():
    em = EpisodicMemory()
    assert em is not None
    assert em.max_episodes == 10000
    assert em.similarity_threshold == 0.6


def test_episodic_memory_with_config():
    em = EpisodicMemory(config_loader=FixedConfigLoader())
    assert em.max_episodes == 10000


# ---------------------------------------------------------------------------
# 경험 저장 및 조회
# ---------------------------------------------------------------------------


def test_store_experience():
    em = EpisodicMemory()
    eid = em.store_experience(
        problem_text="오늘 날씨가 좋다",
        solution_text="산책하기 좋다",
        outcome="success",
        confidence=0.9,
        context="daytime",
        tags=["날씨", "산책"],
        importance=0.8,
    )
    assert eid.startswith("ep_")
    ep = em.get_episode(eid)
    assert ep is not None
    assert ep.problem_text == "오늘 날씨가 좋다"
    assert ep.outcome == "success"
    assert ep.confidence == 0.9


def test_get_episode_not_found():
    em = EpisodicMemory()
    assert em.get_episode("ep_999999") is None


def test_store_multiple_experiences():
    em = EpisodicMemory()
    for i in range(5):
        em.store_experience(
            problem_text=f"문제 {i}",
            solution_text=f"해결 {i}",
            outcome="success",
            confidence=0.8,
        )
    assert len(em.get_all_episodes()) == 5


# ---------------------------------------------------------------------------
# 경험 회상
# ---------------------------------------------------------------------------


def test_recall_similar_experience():
    em = EpisodicMemory()
    em.store_experience(
        problem_text="오늘 날씨가 좋으니 산책하자",
        solution_text="공원에서 산책하기",
        outcome="success",
        confidence=0.9,
        tags=["날씨"],
    )
    em.store_experience(
        problem_text="수학 문제를 풀어야 한다",
        solution_text="공식을 적용한다",
        outcome="success",
        confidence=0.8,
        tags=["수학"],
    )

    results = em.recall_successful_only("오늘 날씨가 좋으니 산책하자", top_k=3)
    assert len(results) >= 1
    assert any("날씨" in r.problem_text for r in results)


def test_recall_empty_memory():
    em = EpisodicMemory()
    results = em.recall_successful_only("어떤 문제라도", top_k=5)
    assert results == []


def test_recall_with_outcome_filter():
    em = EpisodicMemory()
    em.store_experience("문제 A", "해결 A", "success", 0.9, tags=["A"])
    em.store_experience("문제 B", "해결 B", "failure", 0.3, tags=["B"])

    success_only = em.recall_successful_only("문제", top_k=5)
    assert all(e.outcome == "success" for e in success_only)


def test_recall_min_confidence():
    em = EpisodicMemory()
    em.store_experience("문제", "해결", "success", 0.9)
    em.store_experience("문제", "해결", "success", 0.3)

    results = em.recall(
        MemoryQuery(query_text="문제", top_k=5, min_confidence=0.5)
    )
    assert all(e.confidence >= 0.5 for e in results)


# ---------------------------------------------------------------------------
# 최대 에피소드 수 제한
# ---------------------------------------------------------------------------


def test_max_episodes_limit():
    em = EpisodicMemory()
    em.max_episodes = 3
    for i in range(5):
        em.store_experience(f"문제 {i}", f"해결 {i}", "success", 0.5)
    assert len(em.get_all_episodes()) <= 3


# ---------------------------------------------------------------------------
# 결과 업데이트
# ---------------------------------------------------------------------------


def test_update_outcome():
    em = EpisodicMemory()
    eid = em.store_experience("문제", "해결", "success", 0.8)
    assert em.update_outcome(eid, "failure", 0.2) is True
    ep = em.get_episode(eid)
    assert ep.outcome == "failure"
    assert ep.confidence == 0.2

    assert em.update_outcome("ep_999999", "success", 1.0) is False


# ---------------------------------------------------------------------------
# 중요도 감쇠
# ---------------------------------------------------------------------------


def test_decay_importance():
    em = EpisodicMemory()
    em.store_experience("문제", "해결", "success", 0.8, importance=1.0)
    em.decay_importance()
    ep = em.get_all_episodes()[0]
    assert ep.importance < 1.0


# ---------------------------------------------------------------------------
# 통계
# ---------------------------------------------------------------------------


def test_get_stats():
    em = EpisodicMemory()
    em.store_experience("문제 1", "해결 1", "success", 0.9)
    em.store_experience("문제 2", "해결 2", "failure", 0.3)
    em.store_experience("문제 3", "해결 3", "success", 0.7)
    stats = em.get_stats()
    assert stats["total_episodes"] == 3
    assert stats["success_episodes"] == 2
    assert stats["failure_episodes"] == 1


# ---------------------------------------------------------------------------
# 상태 직렬화/복원
# ---------------------------------------------------------------------------


def test_state_roundtrip():
    em = EpisodicMemory()
    em.store_experience("문제", "해결", "success", 0.9, tags=["테스트"])
    state = em.to_dict()
    assert len(state["episodes"]) == 1

    em2 = EpisodicMemory()
    em2.set_state(state)
    restored = em2.get_all_episodes()
    assert len(restored) == 1
    assert restored[0].problem_text == "문제"


# ---------------------------------------------------------------------------
# 스레드 안전성
# ---------------------------------------------------------------------------


def test_thread_safety():
    em = EpisodicMemory()
    errors = []

    def worker(tid):
        try:
            for i in range(20):
                em.store_experience(f"문제 {tid}-{i}", f"해결 {i}", "success", 0.5)
                em.recall_successful_only(f"문제 {tid}", top_k=2)
        except Exception as exc:
            errors.append(str(exc))

    threads = [threading.Thread(target=worker, args=(t,)) for t in range(5)]
    for th in threads:
        th.start()
    for th in threads:
        th.join()

    assert len(errors) == 0, f"동시성 오류: {errors}"
    assert len(em.get_all_episodes()) == 100
