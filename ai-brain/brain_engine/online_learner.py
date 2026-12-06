"""
온라인 학습기 (Online Learner)

과거 경험과 피드백을 바탕으로 모델 파라미터, 신뢰도 임계값,
전략 가중치를 적응형으로 조정한다.
외부 라이브러리 없이 순수 Python 표준 라이브러리만 사용한다.

주요 기능:
  - 경험 기반 파라미터 적응 (신뢰도, 임계값, 가중치)
  - 보상 함수 기반 학습 (성공/실패에 따른 가중치 업데이트)
  - 전이 학습 (한 도메인의 지식을 다른 도메인에 적용)
  - 학습 곡선 추적 및 수렴 분석
  - 스레드 안전성 (RLock 사용)

순수 Python 구현, 외부 의존 없음.
"""

from __future__ import annotations

import threading
import time
from dataclasses import dataclass, field
from typing import Optional


@dataclass
class LearningRecord:
    """학습 기록."""

    timestamp: float
    parameter_name: str
    old_value: float
    new_value: float
    reward: float  # 0.0 ~ 1.0
    context: Optional[str] = None

    def to_dict(self) -> dict:
        return {
            "timestamp": self.timestamp,
            "parameter_name": self.parameter_name,
            "old_value": self.old_value,
            "new_value": self.new_value,
            "reward": self.reward,
            "context": self.context,
        }

    @staticmethod
    def from_dict(d: dict) -> "LearningRecord":
        return LearningRecord(
            timestamp=d.get("timestamp", time.time()),
            parameter_name=d["parameter_name"],
            old_value=d["old_value"],
            new_value=d["new_value"],
            reward=d.get("reward", 0.0),
            context=d.get("context"),
        )


@dataclass
class LearningCurve:
    """학습 곡선 데이터."""

    parameter_name: str
    values: list[float] = field(default_factory=list)
    rewards: list[float] = field(default_factory=list)
    timestamps: list[float] = field(default_factory=list)

    def to_dict(self) -> dict:
        return {
            "parameter_name": self.parameter_name,
            "values": self.values,
            "rewards": self.rewards,
            "timestamps": self.timestamps,
        }


class OnlineLearner:
    """
    온라인 학습 엔진.

    경험과 보상 신호를 바탕으로 파라미터를 실시간으로 적응형으로
    조정한다. 스레드 안전성을 위해 RLock을 사용한다.
    """

    def __init__(
        self,
        config_loader: Optional[object] = None,
        learning_rate: float = 0.1,
        reward_discount: float = 0.95,
        min_value: float = 0.0,
        max_value: float = 1.0,
    ) -> None:
        """
        OnlineLearner 초기화.

        Args:
            config_loader: 설정 로더 인스턴스 (선택)
            learning_rate: 학습률 (0.0 ~ 1.0)
            reward_discount: 보상 할인율 (0.0 ~ 1.0)
            min_value: 파라미터 최소값
            max_value: 파라미터 최대값
        """
        self.config_loader = config_loader
        self.learning_rate = max(0.0, min(1.0, learning_rate))
        self.reward_discount = max(0.0, min(1.0, reward_discount))
        self.min_value = min_value
        self.max_value = max_value
        self._lock = threading.RLock()

        if config_loader is not None:
            try:
                self.learning_rate = config_loader.get_float(
                    "online_learner", "learning_rate", self.learning_rate
                )
                self.reward_discount = config_loader.get_float(
                    "online_learner", "reward_discount", self.reward_discount
                )
            except Exception:
                pass

        # 파라미터 저장소 (이름 -> 현재 값)
        self._parameters: dict[str, float] = {}

        # 학습 기록
        self._learning_records: list[LearningRecord] = []
        self._learning_curves: dict[str, LearningCurve] = {}

        # 도메인 간 전이 학습 매핑 (소스 도메인 -> 타겟 도메인 -> 가중치)
        self._transfer_weights: dict[str, dict[str, float]] = {}

        # 누적 보상 및 시도 횟수 (파라미터별)
        self._cumulative_rewards: dict[str, float] = {}
        self._attempt_counts: dict[str, int] = {}

        # 신경망 모델 적응 상태
        self._neural_retrain_threshold = 10.0  # 누적 보상 임계값
        self._neural_adaptation_history: list[dict] = []  # 적응 이벤트 기록
        self._last_neural_training_reward = 0.0  # 마지막 신경망 학습 시점의 누적 보상

    # ------------------------------------------------------------------
    # 신경망 모델 적응 (피드백 루프 연결)
    # ------------------------------------------------------------------

    def should_retrain_neural_model(self) -> bool:
        """
        누적 보상 기반으로 신경망 모델 재학습 필요 여부를 판단한다.

        Returns:
            bool: 재학습이 필요하면 True
        """
        with self._lock:
            total_reward = sum(self._cumulative_rewards.values())
            total_attempts = sum(self._attempt_counts.values())
            if total_attempts == 0:
                return False

            # 마지막 학습 이후 누적 보상이 임계값을 초과하면 재학습 필요
            reward_since_last_training = total_reward - self._last_neural_training_reward
            if reward_since_last_training >= self._neural_retrain_threshold:
                return True

            # 평균 보상이 낮게 유지되면 재학습 필요 (성능 저하 신호)
            if total_attempts >= 10:
                avg_reward = total_reward / total_attempts
                if avg_reward < 0.4:
                    return True

            return False

    def get_neural_adaptation_signal(self) -> dict:
        """
        신경망 모델 적응을 위한 신호를 반환한다.

        Returns:
            dict: 적응 권고사항 (should_retrain, recommended_params, reward_stats)
        """
        with self._lock:
            total_reward = sum(self._cumulative_rewards.values())
            total_attempts = sum(self._attempt_counts.values())

            # 파라미터별 평균 보상
            param_avg_rewards = {}
            for name in self._cumulative_rewards:
                count = self._attempt_counts.get(name, 1)
                param_avg_rewards[name] = self._cumulative_rewards[name] / count

            # 신뢰도 임계값 조정 권고
            conf_threshold = self._parameters.get("confidence_threshold", 0.6)
            if param_avg_rewards.get("confidence_threshold", 0.5) < 0.4:
                conf_threshold = max(0.1, conf_threshold - 0.05)
            elif param_avg_rewards.get("confidence_threshold", 0.5) > 0.7:
                conf_threshold = min(0.9, conf_threshold + 0.05)

            return {
                "should_retrain": self.should_retrain_neural_model(),
                "recommended_confidence_threshold": round(conf_threshold, 3),
                "total_attempts": total_attempts,
                "avg_reward": round(total_reward / max(total_attempts, 1), 4),
                "reward_since_last_training": round(
                    total_reward - self._last_neural_training_reward, 4
                ),
                "parameter_avg_rewards": {
                    k: round(v, 4) for k, v in param_avg_rewards.items()
                },
            }

    def record_neural_training_event(self, model_path: str, reward_at_training: float) -> None:
        """
        신경망 모델 학습 이벤트를 기록한다.

        Args:
            model_path: 학습된 모델 파일 경로
            reward_at_training: 학습 시점의 누적 보상
        """
        with self._lock:
            self._last_neural_training_reward = reward_at_training
            self._neural_adaptation_history.append(
                {
                    "timestamp": time.time(),
                    "model_path": model_path,
                    "cumulative_reward": reward_at_training,
                }
            )

    def get_adaptation_history(self) -> list[dict]:
        """신경망 적응 이력을 반환한다."""
        with self._lock:
            return list(self._neural_adaptation_history)

    # ------------------------------------------------------------------
    # 파라미터 관리
    # ------------------------------------------------------------------

    def set_parameter(
        self, name: str, value: float, context: Optional[str] = None
    ) -> None:
        """
        파라미터 값을 설정한다.

        Args:
            name: 파라미터 이름
            value: 설정할 값
            context: 설정 맥락 (선택)
        """
        with self._lock:
            value = max(self.min_value, min(self.max_value, value))
            old_value = self._parameters.get(name, value)
            self._parameters[name] = value

            if name not in self._learning_curves:
                self._learning_curves[name] = LearningCurve(parameter_name=name)
            self._learning_curves[name].values.append(value)
            self._learning_curves[name].timestamps.append(time.time())

            if context:
                self._learning_curves[name].rewards.append(0.0)  # 보상 없음 (초기 설정)

    def get_parameter(self, name: str, default: float = 0.5) -> float:
        """파라미터 값을 반환한다."""
        with self._lock:
            return self._parameters.get(name, default)

    def get_all_parameters(self) -> dict[str, float]:
        """모든 파라미터를 반환한다."""
        with self._lock:
            return dict(self._parameters)

    # ------------------------------------------------------------------
    # 보상 기반 학습
    # ------------------------------------------------------------------

    def update_with_reward(
        self,
        parameter_name: str,
        reward: float,
        context: Optional[str] = None,
    ) -> float:
        """
        보상 신호를 바탕으로 파라미터를 업데이트한다.

        Args:
            parameter_name: 업데이트할 파라미터 이름
            reward: 보상 값 (0.0 ~ 1.0, 1.0이 가장 좋음)
            context: 학습 맥락 (선택)

        Returns:
            float: 업데이트된 새 값
        """
        with self._lock:
            reward = max(0.0, min(1.0, reward))
            old_value = self._parameters.get(parameter_name, 0.5)

            # 보상 기반 그라디언트 업데이트 (단순화된 형태)
            # 보상이 높으면 현재 값을 유지/약간 상향, 낮으면 하향
            gradient = reward - 0.5  # 0.5가 중립
            delta = self.learning_rate * gradient

            new_value = old_value + delta
            new_value = max(self.min_value, min(self.max_value, new_value))
            self._parameters[parameter_name] = new_value

            # 학습 기록 저장
            record = LearningRecord(
                timestamp=time.time(),
                parameter_name=parameter_name,
                old_value=old_value,
                new_value=new_value,
                reward=reward,
                context=context,
            )
            self._learning_records.append(record)

            # 학습 곡선 업데이트
            if parameter_name not in self._learning_curves:
                self._learning_curves[parameter_name] = LearningCurve(
                    parameter_name=parameter_name
                )
            self._learning_curves[parameter_name].values.append(new_value)
            self._learning_curves[parameter_name].rewards.append(reward)
            self._learning_curves[parameter_name].timestamps.append(time.time())

            # 누적 보상 및 시도 횟수
            self._cumulative_rewards[parameter_name] = (
                self._cumulative_rewards.get(parameter_name, 0.0) + reward
            )
            self._attempt_counts[parameter_name] = (
                self._attempt_counts.get(parameter_name, 0) + 1
            )

            return new_value

    def update_from_experience(
        self,
        problem_text: str,
        solution_text: str,
        outcome: str,
        confidence: float,
        parameter_name: str = "confidence_threshold",
    ) -> float:
        """
        경험 결과를 바탕으로 학습한다.

        Args:
            problem_text: 문제 텍스트
            solution_text: 해결책 텍스트
            outcome: 결과 ("success", "failure", "partial")
            confidence: 해결책 신뢰도
            parameter_name: 업데이트할 파라미터 이름

        Returns:
            float: 업데이트된 새 값
        """
        # 결과를 보상으로 매핑
        outcome_to_reward = {
            "success": 1.0,
            "partial": 0.5,
            "failure": 0.0,
        }
        reward = outcome_to_reward.get(outcome, 0.0)

        # 신뢰도도 보상에 반영 (높은 신뢰도 + 성공 = 더 높은 보상)
        if outcome == "success":
            reward = min(1.0, reward + confidence * 0.2)
        elif outcome == "failure":
            reward = max(0.0, reward - confidence * 0.2)

        context = f"problem:{problem_text[:50]}..."
        return self.update_with_reward(
            parameter_name=parameter_name,
            reward=reward,
            context=context,
        )

    # ------------------------------------------------------------------
    # 전이 학습
    # ------------------------------------------------------------------

    def set_transfer_weight(
        self, source_domain: str, target_domain: str, weight: float
    ) -> None:
        """
        도메인 간 전이 학습 가중치를 설정한다.

        Args:
            source_domain: 소스 도메인 이름
            target_domain: 타겟 도메인 이름
            weight: 전이 가중치 (0.0 ~ 1.0)
        """
        with self._lock:
            weight = max(0.0, min(1.0, weight))
            if source_domain not in self._transfer_weights:
                self._transfer_weights[source_domain] = {}
            self._transfer_weights[source_domain][target_domain] = weight

    def get_transfer_weight(
        self, source_domain: str, target_domain: str
    ) -> float:
        """전이 가중치를 반환한다."""
        with self._lock:
            return self._transfer_weights.get(source_domain, {}).get(
                target_domain, 0.0
            )

    def transfer_knowledge(
        self,
        source_domain: str,
        target_domain: str,
        source_parameters: dict[str, float],
    ) -> dict[str, float]:
        """
        소스 도메인의 지식을 타겟 도메인으로 전이한다.

        Args:
            source_domain: 소스 도메인 이름
            target_domain: 타겟 도메인 이름
            source_parameters: 소스 도메인의 파라미터 값들

        Returns:
            dict[str, float]: 전이된 파라미터 값들 (타겟 도메인에 적용된 값)
        """
        with self._lock:
            weight = self.get_transfer_weight(source_domain, target_domain)
            if weight <= 0.0:
                return {}

            transferred: dict[str, float] = {}
            for param_name, source_value in source_parameters.items():
                target_current = self._parameters.get(param_name, source_value)
                # 전이 가중치만큼 소스 값을 혼합
                transferred_value = (
                    target_current * (1.0 - weight) + source_value * weight
                )
                transferred_value = max(
                    self.min_value, min(self.max_value, transferred_value)
                )
                self._parameters[param_name] = transferred_value
                transferred[param_name] = transferred_value

            return transferred

    # ------------------------------------------------------------------
    # 학습 곡선 및 수렴 분석
    # ------------------------------------------------------------------

    def get_learning_curve(self, parameter_name: str) -> Optional[LearningCurve]:
        """특정 파라미터의 학습 곡선을 반환한다."""
        with self._lock:
            return self._learning_curves.get(parameter_name)

    def analyze_convergence(
        self, parameter_name: str, window: int = 10
    ) -> dict:
        """
        파라미터의 수렴 여부를 분석한다.

        Args:
            parameter_name: 분석할 파라미터 이름
            window: 수렴 판정용 최근 샘플 수

        Returns:
            dict: 수렴 분석 결과
        """
        with self._lock:
            curve = self._learning_curves.get(parameter_name)
            if curve is None or len(curve.values) < window:
                return {
                    "parameter_name": parameter_name,
                    "converged": False,
                    "reason": "insufficient_data",
                }

            recent_values = curve.values[-window:]
            recent_rewards = curve.rewards[-window:]

            # 값의 분산이 작으면 수렴으로 간주
            mean_val = sum(recent_values) / len(recent_values)
            variance = sum((v - mean_val) ** 2 for v in recent_values) / len(
                recent_values
            )

            # 최근 보상이 일정 수준 이상이면 수렴
            mean_reward = sum(recent_rewards) / len(recent_rewards)

            converged = variance < 0.01 and mean_reward > 0.7

            return {
                "parameter_name": parameter_name,
                "converged": converged,
                "current_value": recent_values[-1] if recent_values else 0.0,
                "variance": round(variance, 6),
                "mean_reward": round(mean_reward, 3),
                "sample_count": len(curve.values),
                "reason": "converged" if converged else "still_learning",
            }

    def get_stats(self) -> dict:
        """학습 통계를 반환한다."""
        with self._lock:
            total_updates = len(self._learning_records)
            if total_updates == 0:
                return {
                    "total_updates": 0,
                    "average_reward": 0.0,
                    "parameters": {},
                    "converged_parameters": [],
                }

            avg_reward = (
                sum(r.reward for r in self._learning_records) / total_updates
            )

            converged = []
            for name in self._parameters:
                result = self.analyze_convergence(name, window=5)
                if result.get("converged"):
                    converged.append(name)

            return {
                "total_updates": total_updates,
                "average_reward": round(avg_reward, 3),
                "parameters": dict(self._parameters),
                "converged_parameters": converged,
            }

    def reset(self) -> None:
        """모든 학습 상태를 초기화한다."""
        with self._lock:
            self._parameters.clear()
            self._learning_records.clear()
            self._learning_curves.clear()
            self._transfer_weights.clear()
            self._cumulative_rewards.clear()
            self._attempt_counts.clear()

    # ------------------------------------------------------------------
    # 상태 직렬화
    # ------------------------------------------------------------------

    def to_dict(self) -> dict:
        """학습기 상태를 직렬화 가능한 딕셔너리로 변환한다."""
        with self._lock:
            return {
                "learning_rate": self.learning_rate,
                "reward_discount": self.reward_discount,
                "min_value": self.min_value,
                "max_value": self.max_value,
                "parameters": dict(self._parameters),
                "learning_records": [r.to_dict() for r in self._learning_records],
                "learning_curves": {
                    name: c.to_dict() for name, c in self._learning_curves.items()
                },
                "transfer_weights": dict(self._transfer_weights),
                "cumulative_rewards": dict(self._cumulative_rewards),
                "attempt_counts": dict(self._attempt_counts),
            }

    @classmethod
    def from_dict(cls, data: dict) -> "OnlineLearner":
        """딕셔너리에서 학습기 상태를 복원한다."""
        instance = cls(
            learning_rate=data.get("learning_rate", 0.1),
            reward_discount=data.get("reward_discount", 0.95),
            min_value=data.get("min_value", 0.0),
            max_value=data.get("max_value", 1.0),
        )
        instance._parameters = dict(data.get("parameters", {}))
        for r_d in data.get("learning_records", []):
            instance._learning_records.append(LearningRecord.from_dict(r_d))
        for name, c_d in data.get("learning_curves", {}).items():
            curve = LearningCurve(
                parameter_name=name,
                values=c_d.get("values", []),
                rewards=c_d.get("rewards", []),
                timestamps=c_d.get("timestamps", []),
            )
            instance._learning_curves[name] = curve
        instance._transfer_weights = {
            k: dict(v) for k, v in data.get("transfer_weights", {}).items()
        }
        instance._cumulative_rewards = dict(data.get("cumulative_rewards", {}))
        instance._attempt_counts = dict(data.get("attempt_counts", {}))
        return instance

    def get_state(self) -> dict:
        return self.to_dict()

    def set_state(self, state: dict) -> None:
        restored = OnlineLearner.from_dict(state)
        with self._lock:
            self._parameters = restored._parameters
            self._learning_records = restored._learning_records
            self._learning_curves = restored._learning_curves
            self._transfer_weights = restored._transfer_weights
            self._cumulative_rewards = restored._cumulative_rewards
            self._attempt_counts = restored._attempt_counts
            self.learning_rate = restored.learning_rate
            self.reward_discount = restored.reward_discount
            self.min_value = restored.min_value
            self.max_value = restored.max_value
