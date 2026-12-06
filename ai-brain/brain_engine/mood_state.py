"""
감정/기분 상태 모델링 모듈 (Mood State Modeling Module)

두뇌의 내적 상태(집중, 피로, 호기심, 안정감 등)를 모델링하고,
이 상태가 추론, 학습, 유휴 시간 배경 훈련 등에 영향을 미치도록 한다.

순수 Python 구현, 외부 의존 없음.

주요 상태 차원:
  - focus (집중력): 0.0~1.0, 높을수록 추론 precision이 상승
  - fatigue (피로도): 0.0~1.0, 높을수록 학습 효율 저하, 오류 가능성 증가
  - curiosity (호기심): 0.0~1.0, 높을수록 미지 표현 탐색 성향 강화
  - stability (안정감): 0.0~1.0, 높을수록 모순 해결 시 보수적 접근

상태 변화:
  - 추론 성공 시: focus 상승, fatigue 소폭 상승
  - 추론 실패 시: focus 하락, fatigue 상승
  - 유휴 시간: fatigue 감소, stability 회복
  - 배경 훈련: fatigue 소폭 상승, curiosity 소폭 상승
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Optional


@dataclass
class MoodState:
    """두뇌의 감정/기분 상태.

    모든 차원은 0.0~1.0 범위의 실수 값이다.
    """

    focus: float = 0.7  # 집중력
    fatigue: float = 0.3  # 피로도
    curiosity: float = 0.6  # 호기심
    stability: float = 0.7  # 안정감

    # 상태 변화 이력
    history: list[dict] = field(default_factory=list)

    # 마지막 업데이트 시간
    last_updated: float = field(default_factory=time.time)

    def clamp(self) -> None:
        """모든 상태 값을 0.0~1.0 범위로 클램프."""
        self.focus = max(0.0, min(1.0, self.focus))
        self.fatigue = max(0.0, min(1.0, self.fatigue))
        self.curiosity = max(0.0, min(1.0, self.curiosity))
        self.stability = max(0.0, min(1.0, self.stability))

    def record(self, reason: str = "") -> None:
        """현재 상태를 이력에 기록."""
        self.history.append(
            {
                "timestamp": time.time(),
                "focus": self.focus,
                "fatigue": self.fatigue,
                "curiosity": self.curiosity,
                "stability": self.stability,
                "reason": reason,
            }
        )
        # 이력이 너무 길면 오래된 것 제거
        if len(self.history) > 1000:
            self.history = self.history[-1000:]
        self.last_updated = time.time()

    def get_overall_health(self) -> float:
        """전체 두뇌 건강도 (0.0~1.0).

        focus와 stability가 높고, fatigue가 낮을수록 건강도가 높다.
        """
        return (
            0.35 * self.focus
            + 0.25 * self.stability
            + 0.25 * (1.0 - self.fatigue)
            + 0.15 * self.curiosity
        )

    def is_ready_for_inference(self) -> bool:
        """추론 수행 가능 여부.

        피로도가 너무 높으면 추론을 연기하는 것이 좋음.
        """
        return self.fatigue < 0.85 and self.focus > 0.2

    def is_ready_for_training(self) -> bool:
        """훈련 수행 가능 여부.

        피로도가 높으면 배경 훈련을 제한함.
        """
        return self.fatigue < 0.9


class MoodDynamics:
    """기분 상태 역학 모델.

    이벤트(추론 성공/실패, 유휴 시간, 배경 훈련 등)에 따라
    기분 상태를 업데이트한다.
    """

    def __init__(self, mood: Optional[MoodState] = None) -> None:
        self.mood = mood or MoodState()

    def on_inference_success(
        self,
        confidence: float,
        reasoning_steps: int,
    ) -> None:
        """추론 성공 시 기분 상태 업데이트."""
        m = self.mood
        # 성공 시 집중력 상승 (높은 신뢰도일수록 더 상승)
        m.focus += 0.05 * confidence
        # 피로도 소폭 상승 (사용한 만큼 피로)
        m.fatigue += 0.02 * reasoning_steps / 8.0
        # 호기심 소폭 상승 (성공 경험이 탐색 욕구를 자극)
        m.curiosity += 0.02
        # 안정감 소폭 상승
        m.stability += 0.01
        m.clamp()
        m.record(reason="inference_success")

    def on_inference_failure(
        self,
        error_type: str,
    ) -> None:
        """추론 실패 시 기분 상태 업데이트."""
        m = self.mood
        # 실패 시 집중력 하락
        m.focus -= 0.08
        # 피로도 상승 (실패는 더 피로함)
        m.fatigue += 0.05
        # 호기심 소폭 하락 (실패로 인한 회피 성향)
        m.curiosity -= 0.02
        # 안정감 하락
        m.stability -= 0.03
        m.clamp()
        m.record(reason=f"inference_failure:{error_type}")

    def on_idle_period(
        self,
        idle_duration_seconds: float,
    ) -> None:
        """유휴 시간 동안 기분 상태 업데이트 (휴식 효과)."""
        m = self.mood
        # 휴식으로 피로도 감소 (오래 쉴수록 더 감소)
        recovery = min(0.15, idle_duration_seconds / 600.0)
        m.fatigue -= recovery
        # 안정감 회복
        m.stability += min(0.1, recovery * 0.8)
        # 집중력 부분 회복
        m.focus += min(0.05, recovery * 0.5)
        m.clamp()
        m.record(reason=f"idle_rest:{idle_duration_seconds:.0f}s")

    def on_background_training(
        self,
        patterns_consolidated: int,
        patterns_forgotten: int,
    ) -> None:
        """배경 훈련 후 기분 상태 업데이트."""
        m = self.mood
        # 훈련은 피로도를 증가시킴
        m.fatigue += 0.03
        # 통합된 패턴이 많으면 성취감으로 집중력 상승
        if patterns_consolidated > 0:
            m.focus += min(0.05, patterns_consolidated * 0.01)
        # 잊힌 패턴이 많으면 약간의 상실감
        if patterns_forgotten > 0:
            m.curiosity += min(0.03, patterns_forgotten * 0.005)
        m.clamp()
        m.record(reason="background_training")

    def get_inference_bonus(self) -> float:
        """추론 시 적용할 보너스/페널티 계수.

        focus가 높으면 보너스, fatigue가 높으면 페널티.
        반환값: 0.5~1.5 범위
        """
        m = self.mood
        bonus = 1.0 + 0.3 * (m.focus - 0.5) - 0.4 * (m.fatigue - 0.3)
        return max(0.5, min(1.5, bonus))

    def get_learning_rate_modifier(self) -> float:
        """학습 시 학습률 수정 계수.

        fatigue가 높으면 학습률 감소, curiosity가 높으면 증가.
        반환값: 0.5~1.5 범위
        """
        m = self.mood
        modifier = 1.0 - 0.3 * m.fatigue + 0.2 * (m.curiosity - 0.5)
        return max(0.5, min(1.5, modifier))

    def get_summary(self) -> dict:
        """현재 기분 상태 요약."""
        return {
            "focus": round(self.mood.focus, 3),
            "fatigue": round(self.mood.fatigue, 3),
            "curiosity": round(self.mood.curiosity, 3),
            "stability": round(self.mood.stability, 3),
            "overall_health": round(self.mood.get_overall_health(), 3),
            "inference_bonus": round(self.get_inference_bonus(), 3),
            "learning_rate_modifier": round(self.get_learning_rate_modifier(), 3),
            "ready_for_inference": self.mood.is_ready_for_inference(),
            "ready_for_training": self.mood.is_ready_for_training(),
            "history_length": len(self.mood.history),
        }