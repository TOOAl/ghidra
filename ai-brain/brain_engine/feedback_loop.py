#!/usr/bin/env python3
"""
온라인 학습 + 피드백 루프 엔진 (Feedback Loop Engine)

사용자 추론 결과에 대한 피드백을 수집·저장하고,
일정 임계치 도달 시 SemanticMemory 재학습을 트리거하며,
추론 시 피드백을 반영해 신뢰도/컨텍스트를 보정한다.

주요 컴포넌트:
  - FeedbackRecord: 피드백 레코드 데이터 모델
  - FeedbackStore: JSON 기반 피드백 영구 저장소
  - FeedbackCollector: 피드백 수집 인터페이스
  - OnlineLearningTrigger: 피드백 기반 온라인 학습 트리거
  - FeedbackInferenceWrapper: 추론 시 피드백 반영 래퍼

순수 Python 표준 라이브러리만 사용 (CPU-only, 외부 API 불필요).
"""

from __future__ import annotations

import json
import threading
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

from brain_engine.online_learner import OnlineLearner
from brain_engine.semantic_memory import SemanticMemory

# ---------------------------------------------------------------------------
# 상수
# ---------------------------------------------------------------------------

FEEDBACK_FILE_NAME = "feedback.json"
FEEDBACK_VERSION = 1

DEFAULT_FEEDBACK_THRESHOLD = 10  # 피드백 누적 임계치 (이 수치 도달 시 재학습)
DEFAULT_MIN_FEEDBACK_FOR_RETRAIN = 5  # 재학습 최소 피드백 수
DEFAULT_CONFIDENCE_BOOST = 0.05  # 신뢰도 보정 폭
DEFAULT_MAX_FEEDBACK_ENTRIES = 1000  # 최대 피드백 보관 수 (오래된 순 제거)

# 피드백 유형
FEEDBACK_CORRECT = "correct"
FEEDBACK_INCORRECT = "incorrect"
FEEDBACK_CORRECTED = "corrected"

# 추론 태스크
TASK_SENTIMENT = "sentiment"
TASK_NLI = "nli"
TASK_ENTITY = "entity"
TASK_ALL = "all"


# ---------------------------------------------------------------------------
# 데이터 모델
# ---------------------------------------------------------------------------


@dataclass
class FeedbackRecord:
    """추론 결과에 대한 사용자 피드백 레코드.

    Attributes:
        timestamp: 피드백 발생 시각 (unix epoch 초)
        input_text: 추론 입력 텍스트
        task: 추론 태스크 (sentiment/nli/entity/all)
        prediction: 모델이 예측한 결과
        user_feedback: 사용자 피드백 (correct/incorrect/corrected)
        confidence: 모델이 산출한 신뢰도 (0.0 ~ 1.0)
        corrected_result: 사용자가 수정한 정답 (user_feedback=corrected 시)
        context: 추가 맥락 정보 (선택)
    """

    timestamp: float
    input_text: str
    task: str
    prediction: dict[str, Any]
    user_feedback: str
    confidence: float
    corrected_result: dict[str, Any] | None = None
    context: dict[str, Any] | None = None

    def to_dict(self) -> dict[str, Any]:
        """직렬화 가능한 딕셔너리로 변환한다."""
        return asdict(self)

    @staticmethod
    def from_dict(d: dict[str, Any]) -> FeedbackRecord:
        """딕셔너리에서 FeedbackRecord를 복원한다."""
        return FeedbackRecord(
            timestamp=d.get("timestamp", time.time()),
            input_text=d.get("input_text", ""),
            task=d.get("task", TASK_ALL),
            prediction=d.get("prediction", {}),
            user_feedback=d.get("user_feedback", FEEDBACK_INCORRECT),
            confidence=d.get("confidence", 0.0),
            corrected_result=d.get("corrected_result"),
            context=d.get("context"),
        )

    def is_positive(self) -> bool:
        """긍정적 피드백 여부를 반환한다 (correct 또는 corrected)."""
        return self.user_feedback in (FEEDBACK_CORRECT, FEEDBACK_CORRECTED)

    def reward(self) -> float:
        """피드백을 보상 값(0.0 ~ 1.0)으로 매핑한다."""
        if self.user_feedback == FEEDBACK_CORRECT:
            return 1.0
        if self.user_feedback == FEEDBACK_CORRECTED:
            return 0.7
        return 0.0


# ---------------------------------------------------------------------------
# 피드백 저장소
# ---------------------------------------------------------------------------


class FeedbackStore:
    """JSON 기반 피드백 영구 저장소.

    state/feedback.json에 피드백 레코드를 누적 저장하며,
    최대 보관 수를 초과하면 오래된 레코드부터 제거한다.
    """

    def __init__(self, state_dir: Path | str) -> None:
        """FeedbackStore 초기화.

        Args:
            state_dir: 상태 파일 디렉토리 경로
        """
        self.state_dir = Path(state_dir)
        self.path = self.state_dir / FEEDBACK_FILE_NAME
        self._lock = threading.RLock()
        self._records: list[FeedbackRecord] = []
        self._load()

    # ------------------------------------------------------------------
    # 내부: 로드/저장
    # ------------------------------------------------------------------

    def _load(self) -> None:
        """디스크에서 피드백 레코드를 로드한다."""
        if not self.path.exists():
            self._records = []
            return
        try:
            raw = json.loads(self.path.read_text(encoding="utf-8"))
            records_raw = raw.get("records", [])
            self._records = [FeedbackRecord.from_dict(r) for r in records_raw]
        except Exception:
            # 손상된 파일은 비움 (안전 우선)
            self._records = []

    def _save(self) -> None:
        """피드백 레코드를 디스크에 저장한다."""
        try:
            self.state_dir.mkdir(parents=True, exist_ok=True)
            data: dict[str, Any] = {
                "version": FEEDBACK_VERSION,
                "count": len(self._records),
                "records": [r.to_dict() for r in self._records],
            }
            self.path.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")
        except Exception:
            pass  # 저장 실패는 추론을 중단시키지 않음

    # ------------------------------------------------------------------
    # 공개 API
    # ------------------------------------------------------------------

    def add(self, record: FeedbackRecord) -> None:
        """피드백 레코드를 추가하고 저장한다.

        Args:
            record: 추가할 피드백 레코드
        """
        with self._lock:
            self._records.append(record)
            # 최대 보관 수 초과 시 오래된 순 제거
            if len(self._records) > DEFAULT_MAX_FEEDBACK_ENTRIES:
                self._records = self._records[-DEFAULT_MAX_FEEDBACK_ENTRIES:]
            self._save()

    def get_all(self) -> list[FeedbackRecord]:
        """모든 피드백 레코드를 반환한다."""
        with self._lock:
            return list(self._records)

    def get_recent(self, limit: int = 50) -> list[FeedbackRecord]:
        """최근 피드백 레코드를 반환한다.

        Args:
            limit: 반환할 최대 개수
        """
        with self._lock:
            return list(self._records[-limit:])

    def get_stats(self) -> dict[str, Any]:
        """피드백 통계를 반환한다."""
        with self._lock:
            total = len(self._records)
            if total == 0:
                return {
                    "total": 0,
                    "correct": 0,
                    "incorrect": 0,
                    "corrected": 0,
                    "positive_rate": 0.0,
                    "avg_confidence": 0.0,
                    "tasks": {},
                }

            correct = sum(1 for r in self._records if r.user_feedback == FEEDBACK_CORRECT)
            incorrect = sum(1 for r in self._records if r.user_feedback == FEEDBACK_INCORRECT)
            corrected = sum(1 for r in self._records if r.user_feedback == FEEDBACK_CORRECTED)
            positive = correct + corrected
            avg_confidence = sum(r.confidence for r in self._records) / total

            tasks: dict[str, int] = {}
            for r in self._records:
                tasks[r.task] = tasks.get(r.task, 0) + 1

            return {
                "total": total,
                "correct": correct,
                "incorrect": incorrect,
                "corrected": corrected,
                "positive_rate": round(positive / total, 4),
                "avg_confidence": round(avg_confidence, 4),
                "tasks": tasks,
            }

    def get_negative_feedback(self, limit: int = 50) -> list[FeedbackRecord]:
        """부정적 피드백(incorrect) 레코드를 반환한다.

        Args:
            limit: 반환할 최대 개수
        """
        with self._lock:
            negatives = [r for r in self._records if r.user_feedback == FEEDBACK_INCORRECT]
            return list(negatives[-limit:])

    def clear(self) -> None:
        """모든 피드백 레코드를 삭제한다."""
        with self._lock:
            self._records = []
            self._save()


# ---------------------------------------------------------------------------
# 피드백 수집기
# ---------------------------------------------------------------------------


class FeedbackCollector:
    """추론 결과에 대한 사용자 피드백을 수집하는 인터페이스.

    FeedbackStore에 레코드를 누적하고, OnlineLearner에 보상을 기록한다.
    """

    def __init__(
        self,
        store: FeedbackStore,
        learner: OnlineLearner | None = None,
    ) -> None:
        """FeedbackCollector 초기화.

        Args:
            store: 피드백 저장소
            learner: 온라인 학습기 (선택, 기본값은 새로 생성)
        """
        self.store = store
        self.learner = learner or OnlineLearner()
        self._lock = threading.RLock()

    def submit(
        self,
        input_text: str,
        task: str,
        prediction: dict[str, Any],
        user_feedback: str,
        confidence: float = 0.0,
        corrected_result: dict[str, Any] | None = None,
        context: dict[str, Any] | None = None,
        parameter_name: str = "confidence_threshold",
    ) -> FeedbackRecord:
        """피드백을 제출하고 학습 기록에 반영한다.

        Args:
            input_text: 추론 입력 텍스트
            task: 추론 태스크
            prediction: 모델 예측 결과
            user_feedback: 사용자 피드백 (correct/incorrect/corrected)
            confidence: 모델 신뢰도
            corrected_result: 수정된 정답
            context: 추가 맥락
            parameter_name: 업데이트할 학습 파라미터 이름

        Returns:
            FeedbackRecord: 생성된 피드백 레코드
        """
        with self._lock:
            record = FeedbackRecord(
                timestamp=time.time(),
                input_text=input_text,
                task=task,
                prediction=prediction,
                user_feedback=user_feedback,
                confidence=confidence,
                corrected_result=corrected_result,
                context=context,
            )

            # 저장소에 누적
            self.store.add(record)

            # 온라인 학습기에 보상 기록
            self.learner.update_with_reward(
                parameter_name=parameter_name,
                reward=record.reward(),
                context=f"task:{task}|feedback:{user_feedback}",
            )

            return record

    def get_collector_stats(self) -> dict[str, Any]:
        """수집기 통계를 반환한다."""
        store_stats = self.store.get_stats()
        learner_stats = self.learner.get_stats()
        return {
            "feedback": store_stats,
            "learner": learner_stats,
        }


# ---------------------------------------------------------------------------
# 온라인 학습 트리거
# ---------------------------------------------------------------------------


class OnlineLearningTrigger:
    """피드백 누적 임계치 도달 시 SemanticMemory 재학습을 트리거한다.

    피드백이 일정 개수 이상 누적되면:
      1. 부정적 피드백이 많은 입력들을 모아 SemanticMemory에 재학습
      2. OnlineLearner의 should_retrain_neural_model()로 신경망 재학습 필요 여부 판단
    """

    def __init__(
        self,
        store: FeedbackStore,
        learner: OnlineLearner | None = None,
        semantic_memory: SemanticMemory | None = None,
        threshold: int = DEFAULT_FEEDBACK_THRESHOLD,
        min_feedback_for_retrain: int = DEFAULT_MIN_FEEDBACK_FOR_RETRAIN,
    ) -> None:
        """OnlineLearningTrigger 초기화.

        Args:
            store: 피드백 저장소
            learner: 온라인 학습기
            semantic_memory: 의미 기억 (재학습 대상)
            threshold: 피드백 누적 임계치
            min_feedback_for_retrain: 재학습 최소 피드백 수
        """
        self.store = store
        self.learner = learner or OnlineLearner()
        self.semantic_memory = semantic_memory
        self.threshold = max(1, threshold)
        self.min_feedback_for_retrain = max(1, min_feedback_for_retrain)
        self._lock = threading.RLock()
        self._last_trigger_count = 0  # 마지막 트리거 시점의 피드백 총 개수

    def should_trigger(self) -> tuple[bool, str]:
        """학습 트리거 조건을 판단한다.

        Returns:
            (trigger 여부, 이유 메시지)
        """
        stats = self.store.get_stats()
        total = stats["total"]

        if total < self.min_feedback_for_retrain:
            return False, f"피드백 부족: {total} < {self.min_feedback_for_retrain}"

        # 마지막 트리거 이후 새로운 피드백이 threshold 이상 누적됨
        new_feedback = total - self._last_trigger_count
        if new_feedback >= self.threshold:
            return True, f"새 피드백 누적: {new_feedback} >= {self.threshold}"

        # 신경망 모델 재학습 필요 신호
        signal = self.learner.get_neural_adaptation_signal()
        if signal["should_retrain"]:
            return True, "신경망 재학습 필요 (평균 보상 낮음)"

        return False, "트리거 조건 미달성"

    def trigger_retrain(
        self,
        notes: list[dict[str, Any]],
        negative_feedback: list[FeedbackRecord] | None = None,
    ) -> dict[str, Any]:
        """온라인 학습을 실행한다.

        Args:
            notes: SemanticMemory 재학습용 노트 목록
            negative_feedback: 부정적 피드백 레코드 (학습 강조용)

        Returns:
            dict: 학습 결과 요약
        """
        with self._lock:
            stats = self.store.get_stats()
            total = stats["total"]
            positive_rate = stats["positive_rate"]

            result: dict[str, Any] = {
                "triggered_at": time.time(),
                "total_feedback": total,
                "positive_rate": positive_rate,
                "semantic_retrained": False,
                "neural_retrain_recommended": False,
                "message": "",
            }

            # 1. SemanticMemory 재학습 (의미 기억 갱신)
            if self.semantic_memory is not None and notes:
                try:
                    train_result = self.semantic_memory.ensure_trained(notes)
                    result["semantic_retrained"] = train_result.get("retrained", False)
                    result["semantic_stats"] = train_result
                    result["message"] += "의미 기억 재학습 완료. "
                except Exception as exc:  # noqa: BLE001
                    result["semantic_error"] = str(exc)
                    result["message"] += f"의미 기억 재학습 실패: {exc}. "

            # 2. 신경망 재학습 권고
            signal = self.learner.get_neural_adaptation_signal()
            result["neural_retrain_recommended"] = signal["should_retrain"]
            result["neural_signal"] = signal
            if signal["should_retrain"]:
                result["message"] += "신경망 재학습 권고됨. "

            # 3. 부정적 피드백 기반 학습 강조
            if negative_feedback:
                for fb in negative_feedback:
                    self.learner.update_with_reward(
                        parameter_name="confidence_threshold",
                        reward=fb.reward(),
                        context=f"retrain|task:{fb.task}",
                    )
                result["negative_feedback_learned"] = len(negative_feedback)

            # 4. 트리거 카운트 갱신
            self._last_trigger_count = total

            if not result["message"]:
                result["message"] = "학습 실행됨 (변경사항 없음)"

            return result

    def get_trigger_status(self) -> dict[str, Any]:
        """트리거 상태 정보를 반환한다."""
        stats = self.store.get_stats()
        total = stats["total"]
        new_feedback = total - self._last_trigger_count
        should, reason = self.should_trigger()
        return {
            "total_feedback": total,
            "last_trigger_count": self._last_trigger_count,
            "new_feedback_since_last_trigger": new_feedback,
            "threshold": self.threshold,
            "should_trigger": should,
            "reason": reason,
            "min_feedback_for_retrain": self.min_feedback_for_retrain,
        }


# ---------------------------------------------------------------------------
# 피드백 반영 추론 래퍼
# ---------------------------------------------------------------------------


class FeedbackInferenceWrapper:
    """추론 시 피드백을 반영해 신뢰도와 컨텍스트를 보정하는 래퍼.

    LocalInferenceEngine을 감싸며, 최근 피드백 기반으로:
      - 신뢰도 임계값 동적 조정
      - 부정적 피드백이 많은 입력에 대한 경고 표시
    """

    def __init__(
        self,
        inference_engine: Any,
        store: FeedbackStore,
        collector: FeedbackCollector | None = None,
        learner: OnlineLearner | None = None,
        confidence_boost: float = DEFAULT_CONFIDENCE_BOOST,
    ) -> None:
        """FeedbackInferenceWrapper 초기화.

        Args:
            inference_engine: 기본 추론 엔진 (LocalInferenceEngine 등)
            store: 피드백 저장소
            collector: 피드백 수집기 (피드백 제출용)
            learner: 온라인 학습기
            confidence_boost: 신뢰도 보정 폭
        """
        self.engine = inference_engine
        self.store = store
        self.collector = collector or FeedbackCollector(store, learner)
        self.learner = self.collector.learner
        self.confidence_boost = max(0.0, min(0.5, confidence_boost))
        self._lock = threading.RLock()

    def _adjust_confidence(self, base_confidence: float, input_text: str) -> float:
        """최근 피드백 기반으로 신뢰도를 보정한다.

        Args:
            base_confidence: 엔진이 산출한 기본 신뢰도
            input_text: 추론 입력 텍스트

        Returns:
            float: 보정된 신뢰도
        """
        recent = self.store.get_recent(limit=100)
        if not recent:
            return base_confidence

        # 동일한 입력에 대한 최근 피드백 찾기
        similar_feedback = [
            r for r in recent if r.input_text == input_text
        ]
        if not similar_feedback:
            return base_confidence

        # 부정적 피드백 비율에 따라 신뢰도 하향 조정
        negative_count = sum(1 for r in similar_feedback if r.user_feedback == FEEDBACK_INCORRECT)
        positive_count = sum(1 for r in similar_feedback if r.is_positive())
        total_similar = len(similar_feedback)

        if total_similar == 0:
            return base_confidence

        negative_ratio = negative_count / total_similar
        positive_ratio = positive_count / total_similar

        # 부정 비율이 높으면 신뢰도 낮춤, 양 비율이 높으면 약간 상향
        adjustment = (positive_ratio - negative_ratio) * self.confidence_boost
        adjusted = base_confidence + adjustment
        return max(0.0, min(1.0, adjusted))

    def _get_feedback_warning(self, input_text: str) -> str | None:
        """입력에 대한 부정적 피드백 경고를 반환한다."""
        recent = self.store.get_recent(limit=100)
        similar = [
            r for r in recent
            if r.input_text == input_text and r.user_feedback == FEEDBACK_INCORRECT
        ]
        if not similar:
            return None
        return (
            f"이 입력에 대해 {len(similar)}건의 부정적 피드백이 누적되었습니다. "
            "결과를 신중히 검토하세요."
        )

    def infer_with_feedback(
        self,
        input_text: str,
        task: str = TASK_ALL,
        premise: str | None = None,
        hypothesis: str | None = None,
        lang: str = "ko",
    ) -> dict[str, Any]:
        """피드백 반영 추론을 수행한다.

        Args:
            input_text: 추론 입력 텍스트
            task: 추론 태스크
            premise: NLI 전제
            hypothesis: NLI 가설
            lang: 언어 코드

        Returns:
            dict: 추론 결과 (feedback_warning, adjusted_confidence 등 포함)
        """
        with self._lock:
            # 기본 추론 수행
            result: dict[str, Any] = {}

            if task == TASK_SENTIMENT:
                result = {"sentiment": self.engine.infer_sentiment(input_text)}
            elif task == TASK_NLI:
                p = premise or input_text
                h = hypothesis or input_text
                result = {"nli": self.engine.infer_nli(p, h)}
            elif task == TASK_ENTITY:
                result = {"entity": self.engine.infer_entity(input_text)}
            else:
                result = self.engine.infer_all(
                    text=input_text,
                    premise=premise,
                    hypothesis=hypothesis,
                )

            # 신뢰도 추출 (결과 구조에 따라 다름)
            base_confidence = self._extract_confidence(result)
            adjusted_confidence = self._adjust_confidence(base_confidence, input_text)
            warning = self._get_feedback_warning(input_text)

            result["feedback_warning"] = warning
            result["base_confidence"] = round(base_confidence, 4)
            result["adjusted_confidence"] = round(adjusted_confidence, 4)
            result["feedback_applied"] = warning is not None

            return result

    def _extract_confidence(self, result: dict[str, Any]) -> float:
        """추론 결과에서 신뢰도 값을 추출한다."""
        # 중첩된 결과 구조에서 confidence 필드 탐색
        for key in ("sentiment", "nli", "entity", "all"):
            val = result.get(key)
            if isinstance(val, dict):
                conf = val.get("confidence", val.get("score", 0.0))
                if isinstance(conf, (int, float)):
                    return float(conf)
        # 최상위 confidence/score
        conf = result.get("confidence", result.get("score", 0.0))
        if isinstance(conf, (int, float)):
            return float(conf)
        return 0.0

    def record_inference_feedback(
        self,
        input_text: str,
        task: str,
        prediction: dict[str, Any],
        user_feedback: str,
        confidence: float = 0.0,
        corrected_result: dict[str, Any] | None = None,
        context: dict[str, Any] | None = None,
        parameter_name: str = "confidence_threshold",
    ) -> FeedbackRecord:
        """추론 결과에 대한 피드백을 수집기로 제출한다.

        Args:
            input_text: 추론 입력 텍스트
            task: 추론 태스크
            prediction: 모델 예측 결과
            user_feedback: 사용자 피드백 (correct/incorrect/corrected)
            confidence: 모델 신뢰도
            corrected_result: 수정된 정답
            context: 추가 맥락
            parameter_name: 업데이트할 학습 파라미터 이름

        Returns:
            FeedbackRecord: 생성된 피드백 레코드
        """
        with self._lock:
            return self.collector.submit(
                input_text=input_text,
                task=task,
                prediction=prediction,
                user_feedback=user_feedback,
                confidence=confidence,
                corrected_result=corrected_result,
                context=context,
                parameter_name=parameter_name,
            )


# ---------------------------------------------------------------------------
# 편의 함수: 피드백 파이프라인 생성
# ---------------------------------------------------------------------------


def create_feedback_pipeline(
    state_dir: Path | str,
    semantic_memory: SemanticMemory | None = None,
    learner: OnlineLearner | None = None,
) -> tuple[FeedbackStore, FeedbackCollector, OnlineLearningTrigger]:
    """피드백 루프 파이프라인을 생성한다.

    Args:
        state_dir: 상태 파일 디렉토리
        semantic_memory: 의미 기억 인스턴스
        learner: 온라인 학습기

    Returns:
        (store, collector, trigger) 튜플
    """
    store = FeedbackStore(state_dir)
    learner = learner or OnlineLearner()
    collector = FeedbackCollector(store, learner)
    trigger = OnlineLearningTrigger(store, learner, semantic_memory)
    return store, collector, trigger
