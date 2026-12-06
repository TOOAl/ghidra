"""
단위 테스트: BrainState (통합 상태 관리)

검증 항목:
  - 싱글톤 아님: 여러 인스턴스 독립성
  - 기분 상태 업데이트 (focus, fatigue, curiosity, stability)
  - RLock 기반 스레드 안전성
  - snapshot/restore
  - 호기심 버퍼 추가/해결
  - 소셜 메시지/패턴/에이전트/신뢰도/상호작용
  - 인지 사이클 통계 업데이트
  - 유휴 트레이너 통계 업데이트
"""

from __future__ import annotations

import threading
import time

import pytest

from brain_engine.state import (
    BrainState,
    MoodStateRecord,
    CuriosityItemRecord,
    GeneralizerPatternRecord,
)


# ---------------------------------------------------------------------------
# 테스트: 인스턴스화 및 독립성
# ---------------------------------------------------------------------------


def test_brainstate_not_singleton():
    """BrainState는 싱글톤이 아님."""
    state1 = BrainState()
    state2 = BrainState()
    assert state1 is not state2


def test_brainstate_default_mood():
    """기본 기분 상태."""
    state = BrainState()
    m = state.mood
    assert m.focus == 0.7
    assert m.fatigue == 0.3
    assert m.curiosity == 0.6
    assert m.stability == 0.7


# ---------------------------------------------------------------------------
# 테스트: 기분 상태 업데이트
# ---------------------------------------------------------------------------


def test_update_mood(config_loader=None):
    """기분 상태 업데이트."""
    state = BrainState()
    state.update_mood(focus=0.9, fatigue=0.2, curiosity=0.8, stability=0.9)
    m = state.mood
    assert m.focus == 0.9
    assert m.fatigue == 0.2
    assert m.curiosity == 0.8
    assert m.stability == 0.9


def test_update_mood_partial(config_loader=None):
    """부분 업데이트 (지정한 필드만 변경)."""
    state = BrainState()
    original_focus = state.mood.focus
    state.update_mood(focus=0.95)
    assert state.mood.focus == 0.95
    assert state.mood.fatigue == 0.3  # 변경되지 않음
    assert state.mood.curiosity == 0.6  # 변경되지 않음


def test_update_mood_clamp():
    """값이 0~1 범위로 클램프됨."""
    state = BrainState()
    state.update_mood(focus=1.5, fatigue=-0.5)
    assert state.mood.focus == 1.0
    assert state.mood.fatigue == 0.0


# ---------------------------------------------------------------------------
# 테스트: 스레드 안전성
# ---------------------------------------------------------------------------


def test_thread_safety_concurrent_mood_update():
    """다중 스레드 동시 기분 업데이트."""
    state = BrainState()
    errors = []

    def worker(thread_id):
        try:
            for i in range(100):
                state.update_mood(
                    focus=0.5 + thread_id * 0.01,
                    fatigue=0.3 + i * 0.001,
                )
        except Exception as e:
            errors.append(str(e))

    threads = [threading.Thread(target=worker, args=(t,)) for t in range(5)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()

    assert len(errors) == 0, f"스레드 안전성 오류: {errors}"


def test_thread_safety_concurrent_snapshot_restore():
    """다중 스레드 동시 스냅샷/복원."""
    state = BrainState()
    state.update_mood(focus=0.8, fatigue=0.2)
    errors = []
    snapshots = []

    def worker(thread_id):
        try:
            for _ in range(50):
                snap = state.snapshot()
                snapshots.append(snap)
                state.restore(snap)
        except Exception as e:
            errors.append(str(e))

    threads = [threading.Thread(target=worker, args=(t,)) for t in range(5)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()

    assert len(errors) == 0, f"스레드 안전성 오류: {errors}"
    # 복원 후에도 상태가 일관되어야 함
    m = state.mood
    assert 0.0 <= m.focus <= 1.0
    assert 0.0 <= m.fatigue <= 1.0


# ---------------------------------------------------------------------------
# 테스트: snapshot/restore
# ---------------------------------------------------------------------------


def test_snapshot_restore():
    """스냅샷과 복원."""
    state = BrainState()
    state.update_mood(focus=0.9, fatigue=0.1, curiosity=0.8, stability=0.85)

    snap = state.snapshot()
    assert snap["mood"]["focus"] == 0.9
    assert snap["mood"]["fatigue"] == 0.1
    assert snap["mood"]["curiosity"] == 0.8
    assert snap["mood"]["stability"] == 0.85

    # 상태 변경 후 복원
    state.update_mood(focus=0.1, fatigue=0.9)
    state.restore(snap)
    m = state.mood
    assert m.focus == 0.9
    assert m.fatigue == 0.1
    assert m.curiosity == 0.8
    assert m.stability == 0.85


def test_snapshot_is_copy():
    """스냅샷은 원본과 독립적인 복사본임."""
    state = BrainState()
    state.update_mood(focus=0.5)
    snap = state.snapshot()
    state.update_mood(focus=0.9)
    assert snap["mood"]["focus"] == 0.5  # 스냅샷은 변경되지 않음


# ---------------------------------------------------------------------------
# 테스트: 호기심 버퍼
# ---------------------------------------------------------------------------


def test_add_curiosity_item():
    """호기심 아이템 추가."""
    state = BrainState()
    record = CuriosityItemRecord(
        text="테스트 텍스트",
        lang="ko",
        curiosity_score=0.8,
        timestamp=time.time(),
        source="test",
    )
    state.add_curiosity_item(record)
    assert len(state.curiosity_buffer) == 1
    assert state.curiosity_buffer[0].text == "테스트 텍스트"
    assert state.curiosity_buffer[0].curiosity_score == 0.8


def test_mark_curiosity_resolved():
    """호기심 아이템 해결 표시."""
    state = BrainState()
    record = CuriosityItemRecord(
        text="테스트 텍스트",
        lang="ko",
        curiosity_score=0.8,
        timestamp=time.time(),
        source="test",
    )
    state.add_curiosity_item(record)
    assert state.curiosity_buffer[0].resolved is False

    state.mark_curiosity_resolved(0)
    assert state.curiosity_buffer[0].resolved is True


# ---------------------------------------------------------------------------
# 테스트: 소셜 기능
# ---------------------------------------------------------------------------


def test_register_social_agent():
    """소셜 에이전트 등록."""
    state = BrainState()
    state.register_social_agent("agent1", "테스트 에이전트", "general")
    assert "agent1" in state.social_agents
    assert state.social_agents["agent1"]["name"] == "테스트 에이전트"
    assert state.social_agents["agent1"]["specialization"] == "general"


def test_add_social_message():
    """소셜 메시지 추가."""
    state = BrainState()
    state.add_social_message({
        "message_id": "msg1",
        "sender_id": "agent1",
        "receiver_id": "agent2",
        "content": "안녕하세요",
        "message_type": "knowledge_share",
        "timestamp": time.time(),
        "read": False,
        "priority": 1,
    })
    assert len(state.social_messages) == 1
    assert state.social_messages[0]["content"] == "안녕하세요"


def test_add_shared_pattern():
    """공유 패턴 추가."""
    state = BrainState()
    state.add_shared_pattern("행위자", {
        "share_id": "share1",
        "sender_id": "agent1",
        "var_name": "행위자",
        "value": "선생님",
        "confidence": 0.9,
        "source_text": "테스트",
        "lang": "ko",
        "shared_at": time.time(),
        "used_by": [],
    })
    assert "행위자" in state.social_shared_patterns
    assert len(state.social_shared_patterns["행위자"]) == 1
    assert state.social_shared_patterns["행위자"][0]["value"] == "선생님"


def test_set_social_trust():
    """소셜 신뢰도 설정."""
    state = BrainState()
    state.set_social_trust("agent1", "agent2", 0.8)
    assert state.social_trust_matrix["agent1"]["agent2"] == 0.8


def test_record_social_interaction():
    """소셜 상호작용 기록."""
    state = BrainState()
    state.record_social_interaction("agent1", "agent2", True)
    state.record_social_interaction("agent1", "agent2", False)
    assert state.social_interactions["agent1"]["agent2"] == 2


# ---------------------------------------------------------------------------
# 테스트: 인지 사이클 통계
# ---------------------------------------------------------------------------


def test_update_cognitive_cycle_stats():
    """인지 사이클 통계 업데이트."""
    state = BrainState()
    state.update_cognitive_cycle_stats(
        total_cycles=10,
        successful_cycles=8,
        failed_cycles=2,
        avg_stage_confidence=0.85,
    )
    stats = state.cognitive_cycle_stats
    assert stats["total_cycles"] == 10
    assert stats["successful_cycles"] == 8
    assert stats["failed_cycles"] == 2
    assert stats["avg_stage_confidence"] == 0.85


# ---------------------------------------------------------------------------
# 테스트: 유휴 트레이너 통계
# ---------------------------------------------------------------------------


def test_update_idle_trainer_stats():
    """유휴 트레이너 통계 업데이트."""
    state = BrainState()
    state.update_idle_trainer_stats(
        total_training_sessions=5,
        patterns_retrained=10,
        thresholds_adjusted=3,
        verifier_improvements=2,
        patterns_consolidated=7,
        patterns_forgotten=1,
        patterns_strengthened=5,
        patterns_weakened=2,
    )
    stats = state.idle_trainer_stats
    assert stats["total_training_sessions"] == 5
    assert stats["patterns_retrained"] == 10
    assert stats["patterns_consolidated"] == 7
    assert stats["patterns_forgotten"] == 1
    assert stats["patterns_strengthened"] == 5
    assert stats["patterns_weakened"] == 2