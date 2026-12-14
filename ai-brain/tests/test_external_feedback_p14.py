"""
Phase 14-5: External Feedback Loop tests.

외부 피드백 수집기 및 루프의 기능 검증.

테스트 항목:
  1. FeedbackEntry 직렬화/역직렬화
  2. ExternalFeedbackCollector: 사용자 평가, 수정, 품질 신호, 목표 조정 추가
  3. AggregatedFeedback 집계
  4. 미처리 항목 처리 및 processed 표시
  5. ExternalFeedbackLoop: 평점 낮음 시 진화 트리거
  6. ExternalFeedbackLoop: 사용자 수정 → 지식 기록
  7. ExternalFeedbackLoop: 품질 신호 저하 시 진화 트리거
  8. create_external_feedback_loop 팩토리 함수
"""

import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from brain_engine.self_learning.external_feedback_collector import (  # noqa: E402
    FeedbackEntry,
    create_external_feedback_collector,
)
from brain_engine.self_learning.external_feedback_loop import (  # noqa: E402
    ExternalFeedbackLoop,
    create_external_feedback_loop,
)

# ---------------------------------------------------------------------------
# FeedbackEntry tests
# ---------------------------------------------------------------------------


def test_feedback_entry_to_dict() -> None:
    """FeedbackEntry가 딕셔너리로 올바르게 직렬화된다."""
    entry = FeedbackEntry(
        entry_id="fb_001",
        timestamp=1234567890.0,
        source="user",
        feedback_type="rating",
        content="Good response",
        rating=4.5,
        confidence=0.9,
        metadata={"key": "value"},
        processed=True,
    )
    d = entry.to_dict()
    assert d["entry_id"] == "fb_001"
    assert d["source"] == "user"
    assert d["rating"] == 4.5
    assert d["processed"] is True


def test_feedback_entry_from_dict() -> None:
    """딕셔너리에서 FeedbackEntry를 복원한다."""
    d = {
        "entry_id": "fb_002",
        "timestamp": 1234567891.0,
        "source": "analysis",
        "feedback_type": "quality",
        "content": "Quality signal",
        "rating": 3.5,
        "confidence": 0.95,
        "metadata": {},
        "processed": False,
    }
    entry = FeedbackEntry.from_dict(d)
    assert entry.entry_id == "fb_002"
    assert entry.rating == 3.5
    assert entry.processed is False


# ---------------------------------------------------------------------------
# ExternalFeedbackCollector tests
# ---------------------------------------------------------------------------


def test_collector_add_user_rating(tmp_path: Path) -> None:
    """사용자 평가가 추가된다."""
    collector = create_external_feedback_collector(state_dir=tmp_path)
    entry_id = collector.add_user_rating(rating=4.0, content="Great!")
    assert entry_id is not None
    assert collector.get_stats()["rating_count"] == 1
    assert collector.get_stats()["total_entries"] == 1


def test_collector_add_user_correction(tmp_path: Path) -> None:
    """사용자 수정이 추가된다."""
    collector = create_external_feedback_collector(state_dir=tmp_path)
    entry_id = collector.add_user_correction(
        original_content="Wrong answer",
        corrected_content="Right answer",
    )
    assert entry_id is not None
    stats = collector.get_stats()
    assert stats["correction_count"] == 1


def test_collector_add_quality_signal(tmp_path: Path) -> None:
    """분석 품질 신호가 추가된다."""
    collector = create_external_feedback_collector(state_dir=tmp_path)
    entry_id = collector.add_quality_signal(
        confidence=0.8,
        latency_ms=50.0,
        error_rate=0.1,
        throughput=10.0,
    )
    assert entry_id is not None
    stats = collector.get_stats()
    assert stats["quality_signal_count"] == 1


def test_collector_add_goal_adjustment(tmp_path: Path) -> None:
    """진화 목표 조정이 추가된다."""
    collector = create_external_feedback_collector(state_dir=tmp_path)
    entry_id = collector.add_goal_adjustment(
        goal_id="analysis_confidence",
        new_target_value=0.9,
        reason="User wants higher confidence",
    )
    assert entry_id is not None
    stats = collector.get_stats()
    assert stats["goal_adjustment_count"] == 1


def test_collector_aggregated_feedback(tmp_path: Path) -> None:
    """집계된 피드백 요약이 올바르게 반환된다."""
    collector = create_external_feedback_collector(state_dir=tmp_path)
    collector.add_user_rating(rating=5.0, content="Excellent")
    collector.add_user_rating(rating=2.0, content="Bad")
    collector.add_user_correction("A", "B")
    collector.add_quality_signal(0.9, 30.0, 0.05, 20.0)

    agg = collector.get_aggregated()
    assert agg.total_entries == 4
    assert agg.rating_count == 3  # 2 user ratings + 1 quality signal (mapped to rating)
    assert agg.correction_count == 1
    assert agg.quality_signal_count == 1
    assert agg.avg_rating is not None
    assert agg.avg_rating > 0.0


def test_collector_unprocessed(tmp_path: Path) -> None:
    """미처리 항목을 조회하고 처리 표시한다."""
    collector = create_external_feedback_collector(state_dir=tmp_path)
    eid = collector.add_user_rating(rating=3.0, content="OK")

    unprocessed = collector.get_unprocessed()
    assert len(unprocessed) == 1
    assert unprocessed[0].entry_id == eid
    assert unprocessed[0].processed is False

    collector.mark_processed(eid)
    unprocessed = collector.get_unprocessed()
    assert len(unprocessed) == 0


def test_collector_mark_all_processed(tmp_path: Path) -> None:
    """모든 미처리 항목을 한 번에 처리 표시한다."""
    collector = create_external_feedback_collector(state_dir=tmp_path)
    collector.add_user_rating(rating=4.0)
    collector.add_user_rating(rating=3.0)

    count = collector.mark_all_processed()
    assert count == 2
    assert len(collector.get_unprocessed()) == 0


# ---------------------------------------------------------------------------
# ExternalFeedbackLoop tests
# ---------------------------------------------------------------------------


def test_loop_creation(tmp_path: Path) -> None:
    """ExternalFeedbackLoop가 생성된다."""
    loop = create_external_feedback_loop(state_dir=tmp_path)
    assert loop is not None
    assert loop.is_running() is False


def test_loop_add_user_rating_triggers_evolution(tmp_path: Path) -> None:
    """낮은 사용자 평가가 진화 사이클을 트리거한다."""
    loop = create_external_feedback_loop(state_dir=tmp_path)
    # 2.0점은 low_rating_threshold(2.5) 이하 → 진화 트리거
    entry_id = loop.add_user_rating(rating=2.0, content="Not good")
    actions = loop.process_unprocessed()
    assert len(actions) == 1
    assert actions[0].action_type == "evolution_trigger"
    assert actions[0].trigger_entry_id == entry_id


def test_loop_add_user_correction_records_knowledge(tmp_path: Path) -> None:
    """사용자 수정이 지식 기록 액션을 생성한다."""
    loop = create_external_feedback_loop(state_dir=tmp_path)
    loop.add_user_correction(
        original_content="Wrong",
        corrected_content="Right",
    )
    actions = loop.process_unprocessed()
    assert len(actions) == 1
    assert actions[0].action_type == "knowledge_record"


def test_loop_quality_signal_degradation_triggers_evolution(tmp_path: Path) -> None:
    """품질 저하 신호가 진화를 트리거한다."""
    loop = create_external_feedback_loop(state_dir=tmp_path)
    # confidence=0.3, error_rate=0.6 → 저하 감지
    loop.add_quality_signal(
        confidence=0.3,
        latency_ms=500.0,
        error_rate=0.6,
        throughput=1.0,
    )
    actions = loop.process_unprocessed()
    assert len(actions) == 1
    assert actions[0].action_type == "evolution_trigger"


def test_loop_quality_signal_good_no_trigger(tmp_path: Path) -> None:
    """양호한 품질 신호는 진화를 트리거하지 않는다."""
    loop = create_external_feedback_loop(state_dir=tmp_path)
    loop.add_quality_signal(
        confidence=0.9,
        latency_ms=30.0,
        error_rate=0.02,
        throughput=50.0,
    )
    actions = loop.process_unprocessed()
    assert len(actions) == 0  # 품질이 양호하므로 트리거 없음


def test_loop_get_stats(tmp_path: Path) -> None:
    """루프 통계가 반환된다."""
    loop = create_external_feedback_loop(state_dir=tmp_path)
    loop.add_user_rating(rating=4.0, content="Good")
    stats = loop.get_stats()
    assert "feedback" in stats
    assert "actions" in stats
    assert "config" in stats
    assert stats["feedback"]["rating_count"] == 1


def test_loop_factory_function(tmp_path: Path) -> None:
    """create_external_feedback_loop 팩토리 함수가 작동한다."""
    loop = create_external_feedback_loop(state_dir=tmp_path)
    assert isinstance(loop, ExternalFeedbackLoop)


def test_loop_high_rating_no_trigger(tmp_path: Path) -> None:
    """높은 평점은 진화를 트리거하지 않는다."""
    loop = create_external_feedback_loop(state_dir=tmp_path)
    loop.add_user_rating(rating=5.0, content="Excellent")
    actions = loop.process_unprocessed()
    assert len(actions) == 0


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
