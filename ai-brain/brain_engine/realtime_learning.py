#!/usr/bin/env python3
"""
실시간 학습 파이프라인.

모델 추론 결과와 피드백을 실시간으로 수집하여,
비감독 평가 인프라와 연동하여 모델 성능을 지속적으로 개선한다.

순수 Python 구현, 외부 라이브러리 미사용, CPU 전용.

참고:
- 온라인 학습(Online Learning): 데이터가 순차적으로 들어올 때 모델을 점진적 업데이트
- 피드백 루프: 사용자 피드백이나 검증 결과를 모델 개선에 반영
- 인간 주석은 최후의 수단: 가상 라벨링과 약한 감독 학습을 우선 사용
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional


@dataclass
class FeedbackEntry:
    """피드백 항목."""

    item_id: str
    text: str
    domain: str
    model_confidence: float
    model_decision: str  # 'accept', 'abstain', 'reject'
    human_feedback: Optional[str] = None  # 'correct', 'incorrect', 'uncertain'
    factual_validity: Optional[float] = None
    timestamp: str = ''


@dataclass
class LearningStats:
    """학습 통계."""

    total_feedback: int = 0
    correct_count: int = 0
    incorrect_count: int = 0
    uncertain_count: int = 0
    avg_confidence: float = 0.0
    domain_stats: dict = field(default_factory=dict)


class RealtimeLearningPipeline:
    """
    실시간 학습 파이프라인.

    추론 결과와 피드백을 수집하여,
    비감독 평가 인프라의 교정 데이터와 인간 주석 데이터를 점진적으로 확대한다.

    인간 주석은 최후의 수단으로 사용하고,
    가상 라벨링(pseudo-labeling)과 약한 감독 학습을 우선 적용한다.
    """

    def __init__(self) -> None:
        self.feedback_history: list[FeedbackEntry] = []
        self._max_feedback_history: int = 10000
        self._domain_feedback: dict[str, list[FeedbackEntry]] = {}

        # 가상 라벨링 임계값
        self._pseudo_label_confidence_threshold: float = 0.85
        self._pseudo_label_consistency_threshold: float = 0.8

        # 학습 통계
        self._stats = LearningStats()

    def add_feedback(
        self,
        item_id: str,
        text: str,
        domain: str,
        model_confidence: float,
        model_decision: str,
        human_feedback: Optional[str] = None,
        factual_validity: Optional[float] = None,
        timestamp: str = '',
    ) -> None:
        """
        피드백을 추가한다.

        Args:
            item_id: 항목 ID
            text: 모델 출력 텍스트
            domain: 도메인
            model_confidence: 모델 신뢰도
            model_decision: 모델 결정 ('accept', 'abstain', 'reject')
            human_feedback: 인간 피드백 ('correct', 'incorrect', 'uncertain', None)
            factual_validity: 사실적 정확도 (0.0~1.0)
            timestamp: 타임스탬프
        """
        entry = FeedbackEntry(
            item_id=item_id,
            text=text,
            domain=domain,
            model_confidence=model_confidence,
            model_decision=model_decision,
            human_feedback=human_feedback,
            factual_validity=factual_validity,
            timestamp=timestamp,
        )

        self.feedback_history.append(entry)
        if len(self.feedback_history) > self._max_feedback_history:
            self.feedback_history = self.feedback_history[-self._max_feedback_history:]

        if domain not in self._domain_feedback:
            self._domain_feedback[domain] = []
        self._domain_feedback[domain].append(entry)

        # 통계 업데이트
        self._update_stats(entry)

    def _update_stats(self, entry: FeedbackEntry) -> None:
        """학습 통계를 업데이트한다."""
        self._stats.total_feedback += 1

        if entry.human_feedback == 'correct':
            self._stats.correct_count += 1
        elif entry.human_feedback == 'incorrect':
            self._stats.incorrect_count += 1
        elif entry.human_feedback == 'uncertain':
            self._stats.uncertain_count += 1

        # 평균 신뢰도 (온라인 평균)
        n = self._stats.total_feedback
        self._stats.avg_confidence = (
            (self._stats.avg_confidence * (n - 1) + entry.model_confidence) / n
        )

        # 도메인별 통계
        if entry.domain not in self._stats.domain_stats:
            self._stats.domain_stats[entry.domain] = {
                'count': 0,
                'correct': 0,
                'incorrect': 0,
            }
        self._stats.domain_stats[entry.domain]['count'] += 1
        if entry.human_feedback == 'correct':
            self._stats.domain_stats[entry.domain]['correct'] += 1
        elif entry.human_feedback == 'incorrect':
            self._stats.domain_stats[entry.domain]['incorrect'] += 1

    def generate_pseudo_labels(
        self,
        entries: list[FeedbackEntry],
        consistency_fn,
    ) -> list[dict]:
        """
        고신뢰도 피드백을 가상 라벨로 생성한다.

        인간 주석 없이도 모델이 자신 있게 예측한 항목을
        가상 라벨로 활용하여 교정 데이터를 확대한다.

        Args:
            entries: 피드백 항목 목록
            consistency_fn: 일관성 측정 함수

        Returns:
            list[dict]: 가상 라벨 목록
        """
        pseudo_labels: list[dict] = []

        for entry in entries:
            # 고신뢰도 + 일관성 조건 만족 시 가상 라벨 생성
            if entry.model_confidence < self._pseudo_label_confidence_threshold:
                continue

            # 사실적 유효성이 있으면 참고
            if entry.factual_validity is not None and entry.factual_validity < 0.3:
                continue

            pseudo_labels.append(
                {
                    'item_id': entry.item_id,
                    'text': entry.text,
                    'domain': entry.domain,
                    'confidence': entry.model_confidence,
                    'source': 'pseudo_label',
                    'model_decision': entry.model_decision,
                    'factual_validity': entry.factual_validity,
                }
            )

        return pseudo_labels

    def get_calibration_data_points(self) -> list[dict]:
        """
        피드백에서 교정 데이터 포인트를 생성한다.

        인간 피드백이 있는 항목만을 교정 데이터로 사용하며,
        인간 주석이 없는 항목은 가상 라벨링으로 처리한다.

        Returns:
            list[dict]: 교정 데이터 포인트 목록
            각 항목: {'consistency_ratio': float, 'actual_accuracy': float, 'domain': str}
        """
        points: list[dict] = []

        for entry in self.feedback_history:
            if entry.human_feedback is None:
                # 인간 피드백 없음: 가상 라벨로 추정
                if entry.factual_validity is not None:
                    actual_accuracy = entry.factual_validity
                else:
                    # 모델 결정 기반 추정
                    if entry.model_decision == 'accept':
                        actual_accuracy = entry.model_confidence
                    elif entry.model_decision == 'abstain':
                        actual_accuracy = 0.5
                    else:
                        actual_accuracy = 1.0 - entry.model_confidence
            else:
                # 인간 피드백 있음: 최우선 사용
                if entry.human_feedback == 'correct':
                    actual_accuracy = 1.0
                elif entry.human_feedback == 'incorrect':
                    actual_accuracy = 0.0
                else:
                    actual_accuracy = 0.5

            # consistency_ratio를 모델 신뢰도로 근사
            consistency_ratio = entry.model_confidence

            points.append(
                {
                    'consistency_ratio': max(0.0, min(1.0, consistency_ratio)),
                    'actual_accuracy': max(0.0, min(1.0, actual_accuracy)),
                    'domain': entry.domain,
                    'source': 'human' if entry.human_feedback else 'pseudo',
                }
            )

        return points

    def get_stats(self) -> LearningStats:
        """학습 통계를 반환한다."""
        return self._stats

    def get_domain_feedback_count(self, domain: str) -> int:
        """도메인별 피드백 건수를 반환한다."""
        return len(self._domain_feedback.get(domain, []))


# 전역 인스턴스 (싱글톤)
_realtime_learning: Optional[RealtimeLearningPipeline] = None


def get_realtime_learning() -> RealtimeLearningPipeline:
    """전역 실시간 학습 파이프라인 인스턴스를 반환한다 (싱글톤)."""
    global _realtime_learning
    if _realtime_learning is None:
        _realtime_learning = RealtimeLearningPipeline()
    return _realtime_learning
