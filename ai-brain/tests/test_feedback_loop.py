#!/usr/bin/env python3
"""
온라인 학습 + 피드백 루프 테스트

FeedbackRecord, FeedbackStore, FeedbackCollector,
OnlineLearningTrigger, FeedbackInferenceWrapper를 테스트한다.
순수 Python, CPU-only, 외부 네트워크 호출 없음.
"""

from __future__ import annotations

import sys
import time
from pathlib import Path

import pytest

# 상위 디렉토리를 sys.path에 추가
_PIPELINE_ROOT = Path(__file__).resolve().parent.parent
if str(_PIPELINE_ROOT) not in sys.path:
    sys.path.insert(0, str(_PIPELINE_ROOT))

from brain_engine.feedback_loop import (  # noqa: E402
    FEEDBACK_CORRECT,
    FEEDBACK_CORRECTED,
    FEEDBACK_INCORRECT,
    FeedbackCollector,
    FeedbackInferenceWrapper,
    FeedbackRecord,
    FeedbackStore,
    OnlineLearningTrigger,
    create_feedback_pipeline,
)
from brain_engine.online_learner import OnlineLearner  # noqa: E402
from brain_engine.semantic_memory import SemanticMemory  # noqa: E402

# ---------------------------------------------------------------------------
# 픽스처
# ---------------------------------------------------------------------------


@pytest.fixture
def tmp_state_dir(tmp_path: Path) -> Path:
    """임시 상태 디렉토리를 반환한다."""
    d = tmp_path / "state"
    d.mkdir(parents=True, exist_ok=True)
    return d


@pytest.fixture
def feedback_store(tmp_state_dir: Path) -> FeedbackStore:
    """FeedbackStore 인스턴스를 반환한다."""
    return FeedbackStore(tmp_state_dir)


@pytest.fixture
def online_learner() -> OnlineLearner:
    """OnlineLearner 인스턴스를 반환한다."""
    return OnlineLearner(learning_rate=0.1, reward_discount=0.95)


@pytest.fixture
def feedback_collector(
    feedback_store: FeedbackStore, online_learner: OnlineLearner
) -> FeedbackCollector:
    """FeedbackCollector 인스턴스를 반환한다."""
    return FeedbackCollector(feedback_store, online_learner)


@pytest.fixture
def feedback_trigger(
    feedback_store: FeedbackStore, online_learner: OnlineLearner
) -> OnlineLearningTrigger:
    """OnlineLearningTrigger 인스턴스를 반환한다."""
    return OnlineLearningTrigger(feedback_store, online_learner, threshold=3)


# ---------------------------------------------------------------------------
# FeedbackRecord 테스트
# ---------------------------------------------------------------------------


def test_feedback_record_creation() -> None:
    """FeedbackRecord가 정상적으로 생성되어야 한다."""
    record = FeedbackRecord(
        timestamp=time.time(),
        input_text="오늘 날씨가 좋네요",
        task="sentiment",
        prediction={"label": "positive", "confidence": 0.85},
        user_feedback="correct",
        confidence=0.85,
    )
    assert record.input_text == "오늘 날씨가 좋네요"
    assert record.task == "sentiment"
    assert record.user_feedback == FEEDBACK_CORRECT
    assert record.confidence == 0.85
    assert record.is_positive() is True
    assert record.reward() == 1.0


def test_feedback_record_incorrect() -> None:
    """incorrect 피드백의 is_positive/reward가 정상 작동해야 한다."""
    record = FeedbackRecord(
        timestamp=time.time(),
        input_text="테스트",
        task="nli",
        prediction={"label": "entailment"},
        user_feedback=FEEDBACK_INCORRECT,
        confidence=0.5,
    )
    assert record.is_positive() is False
    assert record.reward() == 0.0


def test_feedback_record_corrected() -> None:
    """corrected 피드백의 reward가 0.7이어야 한다."""
    record = FeedbackRecord(
        timestamp=time.time(),
        input_text="테스트",
        task="entity",
        prediction={"entities": {}},
        user_feedback=FEEDBACK_CORRECTED,
        confidence=0.6,
        corrected_result={"entities": {"시간": []}},
    )
    assert record.is_positive() is True
    assert record.reward() == 0.7


def test_feedback_record_serialization() -> None:
    """FeedbackRecord를 딕셔너리로 직렬화/복원할 수 있어야 한다."""
    original = FeedbackRecord(
        timestamp=1234567890.0,
        input_text="입력 텍스트",
        task="sentiment",
        prediction={"label": "positive"},
        user_feedback=FEEDBACK_CORRECT,
        confidence=0.9,
        corrected_result={"label": "negative"},
        context={"source": "test"},
    )
    d = original.to_dict()
    restored = FeedbackRecord.from_dict(d)
    assert restored.timestamp == original.timestamp
    assert restored.input_text == original.input_text
    assert restored.task == original.task
    assert restored.user_feedback == original.user_feedback
    assert restored.confidence == original.confidence
    assert restored.corrected_result == original.corrected_result
    assert restored.context == original.context


# ---------------------------------------------------------------------------
# FeedbackStore 테스트
# ---------------------------------------------------------------------------


def test_feedback_store_add_and_get(feedback_store: FeedbackStore) -> None:
    """피드백 추가 및 조회가 정상 작동해야 한다."""
    record = FeedbackRecord(
        timestamp=time.time(),
        input_text="입력1",
        task="sentiment",
        prediction={"label": "positive"},
        user_feedback=FEEDBACK_CORRECT,
        confidence=0.8,
    )
    feedback_store.add(record)
    records = feedback_store.get_all()
    assert len(records) == 1
    assert records[0].input_text == "입력1"


def test_feedback_store_get_recent(feedback_store: FeedbackStore) -> None:
    """최근 피드백 조회가 정상 작동해야 한다."""
    for i in range(5):
        feedback_store.add(
            FeedbackRecord(
                timestamp=time.time() + i,
                input_text=f"입력{i}",
                task="sentiment",
                prediction={"label": "positive"},
                user_feedback=FEEDBACK_CORRECT,
                confidence=0.8,
            )
        )
    recent = feedback_store.get_recent(limit=3)
    assert len(recent) == 3
    assert recent[0].input_text == "입력2"
    assert recent[2].input_text == "입력4"


def test_feedback_store_stats_empty(feedback_store: FeedbackStore) -> None:
    """빈 저장소의 통계가 정상 반환되어야 한다."""
    stats = feedback_store.get_stats()
    assert stats["total"] == 0
    assert stats["positive_rate"] == 0.0
    assert stats["avg_confidence"] == 0.0


def test_feedback_store_stats_with_data(feedback_store: FeedbackStore) -> None:
    """데이터가 있는 저장소의 통계가 정상 반환되어야 한다."""
    feedback_store.add(
        FeedbackRecord(
            timestamp=time.time(),
            input_text="입력1",
            task="sentiment",
            prediction={"label": "positive"},
            user_feedback=FEEDBACK_CORRECT,
            confidence=0.9,
        )
    )
    feedback_store.add(
        FeedbackRecord(
            timestamp=time.time(),
            input_text="입력2",
            task="nli",
            prediction={"label": "entailment"},
            user_feedback=FEEDBACK_INCORRECT,
            confidence=0.4,
        )
    )
    feedback_store.add(
        FeedbackRecord(
            timestamp=time.time(),
            input_text="입력3",
            task="entity",
            prediction={"entities": {}},
            user_feedback=FEEDBACK_CORRECTED,
            confidence=0.7,
        )
    )
    stats = feedback_store.get_stats()
    assert stats["total"] == 3
    assert stats["correct"] == 1
    assert stats["incorrect"] == 1
    assert stats["corrected"] == 1
    assert stats["positive_rate"] == round(2 / 3, 4)
    assert stats["tasks"]["sentiment"] == 1
    assert stats["tasks"]["nli"] == 1
    assert stats["tasks"]["entity"] == 1


def test_feedback_store_get_negative_feedback(feedback_store: FeedbackStore) -> None:
    """부정적 피드백 조회가 정상 작동해야 한다."""
    feedback_store.add(
        FeedbackRecord(
            timestamp=time.time(),
            input_text="입력1",
            task="sentiment",
            prediction={"label": "positive"},
            user_feedback=FEEDBACK_CORRECT,
            confidence=0.9,
        )
    )
    feedback_store.add(
        FeedbackRecord(
            timestamp=time.time(),
            input_text="입력2",
            task="sentiment",
            prediction={"label": "negative"},
            user_feedback=FEEDBACK_INCORRECT,
            confidence=0.3,
        )
    )
    negatives = feedback_store.get_negative_feedback()
    assert len(negatives) == 1
    assert negatives[0].user_feedback == FEEDBACK_INCORRECT


def test_feedback_store_persistence(tmp_state_dir: Path) -> None:
    """피드백이 디스크에 영구 저장되어야 한다."""
    store1 = FeedbackStore(tmp_state_dir)
    store1.add(
        FeedbackRecord(
            timestamp=time.time(),
            input_text="지속성 테스트",
            task="sentiment",
            prediction={"label": "positive"},
            user_feedback=FEEDBACK_CORRECT,
            confidence=0.8,
        )
    )

    # 새로 로드해도 데이터가 유지되어야 함
    store2 = FeedbackStore(tmp_state_dir)
    records = store2.get_all()
    assert len(records) == 1
    assert records[0].input_text == "지속성 테스트"


def test_feedback_store_clear(feedback_store: FeedbackStore) -> None:
    """피드백 삭제가 정상 작동해야 한다."""
    feedback_store.add(
        FeedbackRecord(
            timestamp=time.time(),
            input_text="입력",
            task="sentiment",
            prediction={"label": "positive"},
            user_feedback=FEEDBACK_CORRECT,
            confidence=0.8,
        )
    )
    assert len(feedback_store.get_all()) == 1
    feedback_store.clear()
    assert len(feedback_store.get_all()) == 0


# ---------------------------------------------------------------------------
# FeedbackCollector 테스트
# ---------------------------------------------------------------------------


def test_feedback_collector_submit(
    feedback_collector: FeedbackCollector, feedback_store: FeedbackStore
) -> None:
    """피드백 제출이 저장소와 학습기에 정상 반영되어야 한다."""
    record = feedback_collector.submit(
        input_text="테스트 입력",
        task="sentiment",
        prediction={"label": "positive", "confidence": 0.85},
        user_feedback=FEEDBACK_CORRECT,
        confidence=0.85,
    )
    assert record.user_feedback == FEEDBACK_CORRECT
    assert record.reward() == 1.0

    # 저장소에 반영됨
    assert len(feedback_store.get_all()) == 1

    # 학습기에 보상 기록됨
    stats = feedback_collector.get_collector_stats()
    assert stats["feedback"]["total"] == 1
    assert stats["learner"]["total_updates"] == 1


def test_feedback_collector_stats(feedback_collector: FeedbackCollector) -> None:
    """수집기 통계가 정상 반환되어야 한다."""
    feedback_collector.submit(
        input_text="입력1",
        task="sentiment",
        prediction={"label": "positive"},
        user_feedback=FEEDBACK_CORRECT,
        confidence=0.9,
    )
    feedback_collector.submit(
        input_text="입력2",
        task="nli",
        prediction={"label": "neutral"},
        user_feedback=FEEDBACK_INCORRECT,
        confidence=0.4,
    )
    stats = feedback_collector.get_collector_stats()
    assert stats["feedback"]["total"] == 2
    assert stats["feedback"]["correct"] == 1
    assert stats["feedback"]["incorrect"] == 1
    assert stats["learner"]["total_updates"] == 2


# ---------------------------------------------------------------------------
# OnlineLearningTrigger 테스트
# ---------------------------------------------------------------------------


def test_trigger_should_trigger_insufficient(
    feedback_trigger: OnlineLearningTrigger,
) -> None:
    """피드백이 부족하면 트리거되지 않아야 한다."""
    should, reason = feedback_trigger.should_trigger()
    assert should is False
    assert "부족" in reason


def test_trigger_should_trigger_threshold(
    feedback_trigger: OnlineLearningTrigger,
    feedback_store: FeedbackStore,
) -> None:
    """임계치 도달 시 트리거되어야 한다."""
    # min_feedback_for_retrain=5 기본값, threshold=3
    # 총 5건 이상이어야 하고, 마지막 트리거 이후 신규 피드백이 3건 이상이어야 함
    for _ in range(5):
        feedback_store.add(
            FeedbackRecord(
                timestamp=time.time(),
                input_text="입력",
                task="sentiment",
                prediction={"label": "positive"},
                user_feedback=FEEDBACK_INCORRECT,
                confidence=0.3,
            )
        )
    should, reason = feedback_trigger.should_trigger()
    assert should is True
    assert "누적" in reason


def test_trigger_retrain(feedback_trigger: OnlineLearningTrigger) -> None:
    """trigger_retrain이 정상 실행되어야 한다."""
    notes = [
        {"slug": "note1", "title": "노트1", "body": "테스트 내용1", "category": "wiki", "tags": []},
        {"slug": "note2", "title": "노트2", "body": "테스트 내용2", "category": "wiki", "tags": []},
    ]
    result = feedback_trigger.trigger_retrain(notes=notes)
    assert "triggered_at" in result
    assert "message" in result
    assert "semantic_retrained" in result


def test_trigger_get_status(feedback_trigger: OnlineLearningTrigger) -> None:
    """get_trigger_status가 정상 반환되어야 한다."""
    status = feedback_trigger.get_trigger_status()
    assert "total_feedback" in status
    assert "threshold" in status
    assert "should_trigger" in status
    assert "reason" in status


# ---------------------------------------------------------------------------
# FeedbackInferenceWrapper 테스트
# ---------------------------------------------------------------------------


class _MockInferenceEngine:
    """테스트용 모의 추론 엔진."""

    def __init__(self) -> None:
        self.model_name = "mock_model"
        self.model_type = "mock"
        self.bits = 8
        self.lang = "ko"

    def infer_sentiment(self, text: str) -> dict:
        return {
            "text": text,
            "label": "positive",
            "confidence": 0.85,
            "score": 0.7,
            "lang": "ko",
        }

    def infer_nli(self, premise: str, hypothesis: str) -> dict:
        return {
            "premise": premise,
            "hypothesis": hypothesis,
            "label": "entailment",
            "confidence": 0.9,
            "similarity": 0.85,
            "lang": "ko",
        }

    def infer_entity(self, text: str) -> dict:
        return {
            "text": text,
            "entities": {},
            "lang": "ko",
        }

    def infer_all(self, text: str, premise: str | None = None, hypothesis: str | None = None) -> dict:
        return {
            "model": self.model_name,
            "model_type": self.model_type,
            "bits": self.bits,
            "lang": self.lang,
            "sentiment": self.infer_sentiment(text),
            "nli": self.infer_nli(premise or text, hypothesis or text),
            "entity": self.infer_entity(text),
        }


def test_feedback_inference_wrapper_sentiment(
    feedback_store: FeedbackStore, feedback_collector: FeedbackCollector
) -> None:
    """감성 분석 추론에 피드백이 정상 반영되어야 한다."""
    engine = _MockInferenceEngine()
    wrapper = FeedbackInferenceWrapper(
        inference_engine=engine,
        store=feedback_store,
        collector=feedback_collector,
    )
    result = wrapper.infer_with_feedback(
        input_text="오늘 날씨가 좋네요",
        task="sentiment",
        lang="ko",
    )
    assert result["sentiment"]["label"] == "positive"
    assert "base_confidence" in result
    assert "adjusted_confidence" in result
    assert "feedback_warning" in result
    assert result["feedback_applied"] is False  # 피드백 없음


def test_feedback_inference_wrapper_with_negative_feedback(
    feedback_store: FeedbackStore, feedback_collector: FeedbackCollector
) -> None:
    """부정적 피드백이 있으면 경고가 표시되어야 한다."""
    engine = _MockInferenceEngine()
    wrapper = FeedbackInferenceWrapper(
        inference_engine=engine,
        store=feedback_store,
        collector=feedback_collector,
    )

    # 부정적 피드백 추가
    feedback_store.add(
        FeedbackRecord(
            timestamp=time.time(),
            input_text="나쁜 텍스트",
            task="sentiment",
            prediction={"label": "negative"},
            user_feedback=FEEDBACK_INCORRECT,
            confidence=0.3,
        )
    )

    result = wrapper.infer_with_feedback(
        input_text="나쁜 텍스트",
        task="sentiment",
        lang="ko",
    )
    assert result["feedback_warning"] is not None
    assert result["feedback_applied"] is True
    assert "부정적 피드백" in result["feedback_warning"]


def test_feedback_inference_wrapper_nli(
    feedback_store: FeedbackStore, feedback_collector: FeedbackCollector
) -> None:
    """NLI 추론에 피드백이 정상 반영되어야 한다."""
    engine = _MockInferenceEngine()
    wrapper = FeedbackInferenceWrapper(
        inference_engine=engine,
        store=feedback_store,
        collector=feedback_collector,
    )
    result = wrapper.infer_with_feedback(
        input_text="전제 텍스트",
        task="nli",
        premise="전제 텍스트",
        hypothesis="가설 텍스트",
        lang="ko",
    )
    assert result["nli"]["label"] == "entailment"
    assert "adjusted_confidence" in result


def test_feedback_inference_wrapper_record_feedback(
    feedback_store: FeedbackStore, feedback_collector: FeedbackCollector
) -> None:
    """인ferenceWrapper를 통한 피드백 제출이 정상 작동해야 한다."""
    engine = _MockInferenceEngine()
    wrapper = FeedbackInferenceWrapper(
        inference_engine=engine,
        store=feedback_store,
        collector=feedback_collector,
    )
    record = wrapper.record_inference_feedback(
        input_text="피드백 테스트",
        task="sentiment",
        prediction={"label": "positive", "confidence": 0.8},
        user_feedback=FEEDBACK_CORRECT,
        confidence=0.8,
    )
    assert record.user_feedback == FEEDBACK_CORRECT
    assert len(feedback_store.get_all()) == 1


# ---------------------------------------------------------------------------
# create_feedback_pipeline 테스트
# ---------------------------------------------------------------------------


def test_create_feedback_pipeline(tmp_state_dir: Path) -> None:
    """create_feedback_pipeline이 모든 컴포넌트를 정상 생성해야 한다."""
    store, collector, trigger = create_feedback_pipeline(tmp_state_dir)
    assert isinstance(store, FeedbackStore)
    assert isinstance(collector, FeedbackCollector)
    assert isinstance(trigger, OnlineLearningTrigger)
    assert trigger.store is store
    assert trigger.learner is collector.learner


def test_create_feedback_pipeline_with_semantic(tmp_state_dir: Path) -> None:
    """SemanticMemory를 전달해도 파이프라인이 정상 생성되어야 한다."""
    semantic = SemanticMemory(state_dir=tmp_state_dir)
    store, collector, trigger = create_feedback_pipeline(
        tmp_state_dir, semantic_memory=semantic
    )
    assert trigger.semantic_memory is semantic


# ---------------------------------------------------------------------------
# CLI 통합 테스트 (모의)
# ---------------------------------------------------------------------------


def test_feedback_record_to_dict_keys() -> None:
    """FeedbackRecord.to_dict의 키가 예상대로 반환되어야 한다."""
    record = FeedbackRecord(
        timestamp=1.0,
        input_text="x",
        task="sentiment",
        prediction={},
        user_feedback=FEEDBACK_CORRECT,
        confidence=0.5,
    )
    d = record.to_dict()
    expected_keys = {
        "timestamp",
        "input_text",
        "task",
        "prediction",
        "user_feedback",
        "confidence",
        "corrected_result",
        "context",
    }
    assert set(d.keys()) == expected_keys


def test_online_learner_integration_with_feedback(
    feedback_collector: FeedbackCollector,
) -> None:
    """피드백 제출이 OnlineLearner의 파라미터 업데이트로 이어져야 한다."""
    # 여러 번 incorrect 피드백 제출
    for _ in range(5):
        feedback_collector.submit(
            input_text="반복 입력",
            task="sentiment",
            prediction={"label": "positive"},
            user_feedback=FEEDBACK_INCORRECT,
            confidence=0.2,
        )
    learner_stats = feedback_collector.learner.get_stats()
    assert learner_stats["total_updates"] == 5
    assert learner_stats["average_reward"] == 0.0  # incorrect는 보상 0
