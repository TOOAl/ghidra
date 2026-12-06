"""
인간 피드백 루프 모듈 (Human Feedback Loop, RLHF 스타일)

사용자 피드백을 수집하고, 모델의 출력 품질을 평가하며,
피드백을 바탕으로 파라미터와 전략을 조정한다.
외부 라이브러리 없이 순수 Python 표준 라이브러리만 사용한다.

주요 기능:
  - 사용자 피드백 수집 (평가, 코멘트, 수정 제안)
  - 출력 품질 평가 (만족도, 정확도, 유용성)
  - 피드백 기반 파라미터 조정
  - RLHF 스타일 보상 모델링
  - 피드백 히스토리 및 통계
  - 스레드 안전성 (RLock 사용)

순수 Python 구현, 외부 의존 없음.
"""

from __future__ import annotations

import threading
import time
from dataclasses import dataclass, field
from typing import Optional


@dataclass
class FeedbackEntry:
    """피드백 항목."""

    feedback_id: str
    output_id: str  # 평가 대상 출력 ID
    user_id: Optional[str]
    rating: float  # 1.0 ~ 5.0
    accuracy_rating: Optional[float] = None  # 1.0 ~ 5.0
    usefulness_rating: Optional[float] = None  # 1.0 ~ 5.0
    comment: Optional[str] = None
    correction: Optional[str] = None  # 사용자가 수정한 정답
    timestamp: float = field(default_factory=time.time)
    context: Optional[str] = None

    def to_dict(self) -> dict:
        return {
            "feedback_id": self.feedback_id,
            "output_id": self.output_id,
            "user_id": self.user_id,
            "rating": self.rating,
            "accuracy_rating": self.accuracy_rating,
            "usefulness_rating": self.usefulness_rating,
            "comment": self.comment,
            "correction": self.correction,
            "timestamp": self.timestamp,
            "context": self.context,
        }

    @staticmethod
    def from_dict(d: dict) -> "FeedbackEntry":
        return FeedbackEntry(
            feedback_id=d["feedback_id"],
            output_id=d["output_id"],
            user_id=d.get("user_id"),
            rating=d.get("rating", 3.0),
            accuracy_rating=d.get("accuracy_rating"),
            usefulness_rating=d.get("usefulness_rating"),
            comment=d.get("comment"),
            correction=d.get("correction"),
            timestamp=d.get("timestamp", time.time()),
            context=d.get("context"),
        )


@dataclass
class RewardModel:
    """보상 모델 (피드백 기반)."""

    output_id: str
    predicted_reward: float  # 0.0 ~ 1.0
    actual_reward: Optional[float] = None  # 0.0 ~ 1.0 (피드백 후 결정)
    features: dict[str, float] = field(default_factory=dict)
    timestamp: float = field(default_factory=time.time)

    def to_dict(self) -> dict:
        return {
            "output_id": self.output_id,
            "predicted_reward": self.predicted_reward,
            "actual_reward": self.actual_reward,
            "features": self.features,
            "timestamp": self.timestamp,
        }

    @staticmethod
    def from_dict(d: dict) -> "RewardModel":
        return RewardModel(
            output_id=d["output_id"],
            predicted_reward=d.get("predicted_reward", 0.5),
            actual_reward=d.get("actual_reward"),
            features=d.get("features", {}),
            timestamp=d.get("timestamp", time.time()),
        )


class HumanFeedbackSystem:
    """
    인간 피드백 시스템.

    사용자 피드백을 수집해 모델의 출력 품질을 평가하고,
    피드백을 바탕으로 보상 모델을 학습시킨다. 스레드 안전성을 위해 RLock을 사용한다.
    """

    def __init__(
        self,
        config_loader: Optional[object] = None,
        max_feedback_entries: int = 10000,
    ) -> None:
        """
        HumanFeedbackSystem 초기화.

        Args:
            config_loader: 설정 로더 인스턴스 (선택)
            max_feedback_entries: 최대 피드백 항목 수
        """
        self.config_loader = config_loader
        self.max_feedback_entries = max(100, max_feedback_entries)
        self._lock = threading.RLock()

        if config_loader is not None:
            try:
                self.max_feedback_entries = config_loader.get_int(
                    "human_feedback", "max_feedback_entries", self.max_feedback_entries
                )
            except Exception:
                pass

        self._feedback_entries: dict[str, FeedbackEntry] = {}
        self._reward_models: dict[str, RewardModel] = {}
        self._feedback_counter = 0

        # 피드백 기반 가중치 (출력 특성 -> 가중치)
        self._feature_weights: dict[str, float] = {}

        # 누적 통계
        self._total_feedback = 0
        self._average_rating = 0.0

        # 피드백 제출 시 호출될 콜백 (온라인 러너 연동용)
        self.on_feedback_callback: Optional[callable] = None

    # ------------------------------------------------------------------
    # 피드백 수집
    # ------------------------------------------------------------------

    def submit_feedback(
        self,
        output_id: str,
        rating: float,
        user_id: Optional[str] = None,
        accuracy_rating: Optional[float] = None,
        usefulness_rating: Optional[float] = None,
        comment: Optional[str] = None,
        correction: Optional[str] = None,
        context: Optional[str] = None,
    ) -> str:
        """
        사용자 피드백을 제출한다.

        Args:
            output_id: 평가 대상 출력 ID
            rating: 전체 평점 (1.0 ~ 5.0)
            user_id: 사용자 ID (선택)
            accuracy_rating: 정확도 평점 (1.0 ~ 5.0, 선택)
            usefulness_rating: 유용성 평점 (1.0 ~ 5.0, 선택)
            comment: 코멘트 (선택)
            correction: 사용자 수정된 정답 (선택)
            context: 피드백 맥락 (선택)

        Returns:
            str: 생성된 피드백 ID
        """
        with self._lock:
            self._feedback_counter += 1
            feedback_id = f"fb_{self._feedback_counter:06d}"

            entry = FeedbackEntry(
                feedback_id=feedback_id,
                output_id=output_id,
                user_id=user_id,
                rating=max(1.0, min(5.0, rating)),
                accuracy_rating=(
                    max(1.0, min(5.0, accuracy_rating))
                    if accuracy_rating is not None
                    else None
                ),
                usefulness_rating=(
                    max(1.0, min(5.0, usefulness_rating))
                    if usefulness_rating is not None
                    else None
                ),
                comment=comment,
                correction=correction,
                timestamp=time.time(),
                context=context,
            )

            self._feedback_entries[feedback_id] = entry

            # 최대 항목 수 초과 시 오래된 것부터 제거
            if len(self._feedback_entries) > self.max_feedback_entries:
                self._evict_old_feedback()

            # 통계 업데이트
            self._total_feedback += 1
            self._update_average_rating()

            # 보상 모델 업데이트
            self._update_reward_model_from_feedback(entry)

            # 콜백 호출 (온라인 러너 연동)
            if self.on_feedback_callback is not None:
                try:
                    self.on_feedback_callback(
                        feedback_id=feedback_id,
                        rating=entry.rating,
                        accuracy_rating=entry.accuracy_rating,
                        usefulness_rating=entry.usefulness_rating,
                        context=entry.context,
                    )
                except Exception:  # pragma: no cover - 콜백 실패는 파이프라인에 영향 없음
                    pass

            return feedback_id

    def _evict_old_feedback(self) -> None:
        """오래된 피드백을 제거한다."""
        if len(self._feedback_entries) <= self.max_feedback_entries:
            return

        sorted_feedback = sorted(
            self._feedback_entries.items(),
            key=lambda item: item[1].timestamp,
        )
        remove_count = len(self._feedback_entries) - self.max_feedback_entries
        for feedback_id, _ in sorted_feedback[:remove_count]:
            del self._feedback_entries[feedback_id]

    def _update_average_rating(self) -> None:
        """평균 평점을 업데이트한다."""
        if not self._feedback_entries:
            self._average_rating = 0.0
            return
        total = sum(e.rating for e in self._feedback_entries.values())
        self._average_rating = total / len(self._feedback_entries)

    def _update_reward_model_from_feedback(self, entry: FeedbackEntry) -> None:
        """피드백을 바탕으로 보상 모델을 업데이트한다."""
        # 평점을 0.0~1.0 보상으로 변환
        actual_reward = (entry.rating - 1.0) / 4.0

        # 특성 추출 (간단한 휴리스틱)
        features = self._extract_features(entry)

        # 보상 모델 저장/업데이트
        if entry.output_id in self._reward_models:
            # 기존 모델 업데이트 (가중 평균)
            existing = self._reward_models[entry.output_id]
            existing.actual_reward = actual_reward
            existing.features.update(features)
        else:
            self._reward_models[entry.output_id] = RewardModel(
                output_id=entry.output_id,
                predicted_reward=actual_reward,
                actual_reward=actual_reward,
                features=features,
            )

        # 특성 가중치 업데이트 (단순 선형 보상 모델)
        self._update_feature_weights(features, actual_reward)

    def _extract_features(self, entry: FeedbackEntry) -> dict[str, float]:
        """피드백 항목에서 특성을 추출한다."""
        features: dict[str, float] = {}

        # 평점 기반 특성
        features["rating"] = entry.rating / 5.0
        if entry.accuracy_rating is not None:
            features["accuracy"] = entry.accuracy_rating / 5.0
        if entry.usefulness_rating is not None:
            features["usefulness"] = entry.usefulness_rating / 5.0

        # 코멘트 기반 특성 (간단한 키워드 감지)
        comment = (entry.comment or "").lower()
        if "좋" in comment or "great" in comment or "excellent" in comment:
            features["positive_comment"] = 1.0
        if "나쁘" in comment or "bad" in comment or "poor" in comment:
            features["negative_comment"] = 1.0
        if "수정" in comment or "correct" in comment or "fix" in comment:
            features["needs_correction"] = 1.0

        # 수정 제안 존재 여부
        features["has_correction"] = 1.0 if entry.correction else 0.0

        return features

    def _update_feature_weights(
        self, features: dict[str, float], actual_reward: float
    ) -> None:
        """특성 가중치를 업데이트한다 (단순 온라인 학습)."""
        learning_rate = 0.1
        for feature_name, feature_value in features.items():
            current_weight = self._feature_weights.get(feature_name, 0.0)
            # 오차 기반 가중치 업데이트
            error = actual_reward - current_weight
            new_weight = current_weight + learning_rate * error * feature_value
            self._feature_weights[feature_name] = max(
                -1.0, min(1.0, new_weight)
            )

    # ------------------------------------------------------------------
    # 보상 예측
    # ------------------------------------------------------------------

    def predict_reward(
        self, output_id: str, features: dict[str, float] | None = None
    ) -> float:
        """
        출력의 보상을 예측한다.

        Args:
            output_id: 출력 ID
            features: 출력 특성 (선택)

        Returns:
            float: 예측된 보상 (0.0 ~ 1.0)
        """
        with self._lock:
            # 기존 보상 모델이 있으면 사용
            if output_id in self._reward_models:
                model = self._reward_models[output_id]
                if model.actual_reward is not None:
                    return model.actual_reward
                return model.predicted_reward

            # 특성 기반 예측
            if features:
                predicted = 0.5  # 기본값
                for feature_name, feature_value in features.items():
                    weight = self._feature_weights.get(feature_name, 0.0)
                    predicted += weight * feature_value
                return max(0.0, min(1.0, predicted))

            return 0.5

    def record_reward_prediction(
        self,
        output_id: str,
        predicted_reward: float,
        features: dict[str, float] | None = None,
    ) -> None:
        """
        보상 예측을 기록한다 (실제 피드백 전).

        Args:
            output_id: 출력 ID
            predicted_reward: 예측된 보상 (0.0 ~ 1.0)
            features: 출력 특성 (선택)
        """
        with self._lock:
            self._reward_models[output_id] = RewardModel(
                output_id=output_id,
                predicted_reward=max(0.0, min(1.0, predicted_reward)),
                actual_reward=None,
                features=features or {},
            )

    # ------------------------------------------------------------------
    # 피드백 기반 파라미터 조정 권고
    # ------------------------------------------------------------------

    def get_parameter_adjustments(self) -> dict[str, float]:
        """
        피드백을 바탕으로 파라미터 조정 권고값을 반환한다.

        Returns:
            dict[str, float]: 파라미터 이름 -> 조정 권고값 (-1.0 ~ 1.0)
        """
        with self._lock:
            adjustments: dict[str, float] = {}

            # 평균 평점이 낮으면 전체적으로 보수적 조정
            if self._average_rating < 3.0:
                adjustments["confidence_threshold"] = 0.05  # 임계값 상향 (보수적)
                adjustments["max_reasoning_steps"] = 0.0  # 유지
            elif self._average_rating > 4.0:
                adjustments["confidence_threshold"] = -0.05  # 임계값 하향 (유연함)

            # 부정 코멘트가 많으면 더 보수적
            negative_count = sum(
                1
                for e in self._feedback_entries.values()
                if e.comment and ("나쁘" in e.comment.lower() or "bad" in e.comment.lower())
            )
            if negative_count > len(self._feedback_entries) * 0.3:
                adjustments["confidence_threshold"] = adjustments.get(
                    "confidence_threshold", 0
                ) + 0.05

            return adjustments

    # ------------------------------------------------------------------
    # 통계 및 조회
    # ------------------------------------------------------------------

    def get_feedback(self, output_id: str) -> Optional[FeedbackEntry]:
        """특정 출력의 피드백을 조회한다."""
        with self._lock:
            for entry in self._feedback_entries.values():
                if entry.output_id == output_id:
                    return entry
            return None

    def get_all_feedback(self) -> list[FeedbackEntry]:
        """모든 피드백을 반환한다."""
        with self._lock:
            return list(self._feedback_entries.values())

    def get_stats(self) -> dict:
        """피드백 통계를 반환한다."""
        with self._lock:
            total = len(self._feedback_entries)
            if total == 0:
                return {
                    "total_feedback": 0,
                    "average_rating": 0.0,
                    "rating_distribution": {},
                    "reward_models": 0,
                    "feature_weights": {},
                }

            # 평점 분포
            distribution: dict[str, int] = {}
            for e in self._feedback_entries.values():
                key = f"{int(e.rating)}점"
                distribution[key] = distribution.get(key, 0) + 1

            return {
                "total_feedback": total,
                "average_rating": round(self._average_rating, 3),
                "rating_distribution": distribution,
                "reward_models": len(self._reward_models),
                "feature_weights": {
                    k: round(v, 3) for k, v in self._feature_weights.items()
                },
            }

    def reset(self) -> None:
        """모든 피드백을 초기화한다."""
        with self._lock:
            self._feedback_entries.clear()
            self._reward_models.clear()
            self._feature_weights.clear()
            self._feedback_counter = 0
            self._total_feedback = 0
            self._average_rating = 0.0

    # ------------------------------------------------------------------
    # 상태 직렬화
    # ------------------------------------------------------------------

    def to_dict(self) -> dict:
        """시스템 상태를 직렬화 가능한 딕셔너리로 변환한다."""
        with self._lock:
            return {
                "max_feedback_entries": self.max_feedback_entries,
                "feedback_entries": [e.to_dict() for e in self._feedback_entries.values()],
                "reward_models": {
                    k: v.to_dict() for k, v in self._reward_models.items()
                },
                "feature_weights": dict(self._feature_weights),
                "feedback_counter": self._feedback_counter,
                "total_feedback": self._total_feedback,
                "average_rating": self._average_rating,
            }

    @classmethod
    def from_dict(cls, data: dict) -> "HumanFeedbackSystem":
        """딕셔너리에서 시스템 상태를 복원한다."""
        instance = cls(
            max_feedback_entries=data.get("max_feedback_entries", 10000),
        )
        for fb_d in data.get("feedback_entries", []):
            entry = FeedbackEntry.from_dict(fb_d)
            instance._feedback_entries[entry.feedback_id] = entry
        for rm_d in data.get("reward_models", {}).values():
            model = RewardModel.from_dict(rm_d)
            instance._reward_models[model.output_id] = model
        instance._feature_weights = dict(data.get("feature_weights", {}))
        instance._feedback_counter = data.get("feedback_counter", 0)
        instance._total_feedback = data.get("total_feedback", 0)
        instance._average_rating = data.get("average_rating", 0.0)
        return instance

    def get_state(self) -> dict:
        return self.to_dict()

    def set_state(self, state: dict) -> None:
        restored = HumanFeedbackSystem.from_dict(state)
        with self._lock:
            self._feedback_entries = restored._feedback_entries
            self._reward_models = restored._reward_models
            self._feature_weights = restored._feature_weights
            self._feedback_counter = restored._feedback_counter
            self._total_feedback = restored._total_feedback
            self._average_rating = restored._average_rating
            self.max_feedback_entries = restored.max_feedback_entries
