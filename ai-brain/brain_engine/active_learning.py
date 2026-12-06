#!/usr/bin/env python3
"""불확실성 기반 Active Learning 모듈.

보류(abstain) 항목 중 불확실성이 높은 항목을 우선순위로 지정하여,
독립 검토자 섭외 후 효율적인 검토 순서를 결정한다.

설계 원리 (Settles, 2009 Active Learning):
- 불확실성 샘플링: 모델이 가장 확신이 없는 샘플을 우선 검토 대상으로 지정.
- 독립 검토자의 검토 비용을 최소화하면서 최대 정보Gain을 얻는 순서 결정.

한계: 이 모듈은 독립 검토자를 대체하지 않는다. 독립 검토자 섭외 전까지는
'검토 우선순위 후보'로만 사용하며, 최종 라벨은 독립 검토자가 제공해야 한다.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional

from brain_engine.multi_event_context_probe import MultiEventContextProbe, ProbeResult


@dataclass
class ActiveLearningItem:
    """Active Learning 대상 단일 항목."""

    item_id: str
    source_text: str
    question: str

    # 불확실성 지표 (0.0 ~ 1.0, 1.0이 가장 불확실함)
    target_confidence_score: float = 1.0       # 표적 신뢰도에 따른 불확실성
    event_confidence_score: float = 1.0        # 사건 추출 불확실성
    relation_confidence_score: float = 1.0     # 관계 추출 불확실성
    abstention_score: float = 1.0              # 보류 여부에 따른 불확실성

    # 최종 우선순위 점수 (높을수록 우선 검토)
    priority_score: float = 0.0

    # 우선순위 등급
    priority_grade: str = 'low'  # critical | high | medium | low

    # 검토 권장사항
    recommendation: str = ''

    # 메타
    probe_result: Optional[ProbeResult] = None


@dataclass
class ActiveLearningResult:
    """Active Learning 측정 결과."""

    items: list[ActiveLearningItem] = field(default_factory=list)

    # 우선순위별 통계
    critical_count: int = 0
    high_count: int = 0
    medium_count: int = 0
    low_count: int = 0

    measured_at: str = ''
    note: str = ''


class ActiveLearningSelector:
    """불확실성 기반 Active Learning 선택기."""

    def __init__(self, probe: Optional[MultiEventContextProbe] = None) -> None:
        self.probe = probe or MultiEventContextProbe(seed=0)

    def _confidence_to_uncertainty(self, confidence: str) -> float:
        """신뢰도 문자열을 불확실성 점수(0~1)로 변환."""
        mapping = {
            'high': 0.2,
            'medium': 0.5,
            'low': 0.8,
            'none': 1.0,
        }
        return mapping.get(confidence, 1.0)

    def _score_item(
        self,
        item_id: str,
        text: str,
        question: str,
        conversation_time: Optional[str] = None,
    ) -> ActiveLearningItem:
        """단일 항목의 불확실성 점수를 계산한다."""
        probe_result = self.probe.probe(text, question, conversation_time=conversation_time)

        item = ActiveLearningItem(
            item_id=item_id,
            source_text=text,
            question=question,
            probe_result=probe_result,
        )

        # 1. 표적 신뢰도에 따른 불확실성
        item.target_confidence_score = self._confidence_to_uncertainty(
            probe_result.question_target.confidence
        )

        # 2. 사건 추출 불확실성 (사건 평균 신뢰도)
        if probe_result.events:
            event_scores = [
                self._confidence_to_uncertainty(ev.confidence) for ev in probe_result.events
            ]
            item.event_confidence_score = sum(event_scores) / len(event_scores)
        else:
            item.event_confidence_score = 1.0  # 사건 없음 = 최대 불확실성

        # 3. 관계 추출 불확실성 (관계 평균 신뢰도)
        if probe_result.relations:
            rel_scores = [
                self._confidence_to_uncertainty(rel.confidence) for rel in probe_result.relations
            ]
            item.relation_confidence_score = sum(rel_scores) / len(rel_scores)
        else:
            item.relation_confidence_score = 0.0  # 관계가 없으면 불확실성 낮음

        # 4. 보류 점수
        if probe_result.abstain:
            item.abstention_score = 1.0
        else:
            item.abstention_score = 0.0

        # 최종 우선순위 점수 (가중 합산)
        # 보류 항목에 더 높은 가중치 부여 (검토가 가장 시급함)
        item.priority_score = (
            0.4 * item.target_confidence_score
            + 0.3 * item.event_confidence_score
            + 0.2 * item.relation_confidence_score
            + 0.5 * item.abstention_score
        )

        # 우선순위 등급 결정
        if item.priority_score >= 0.8:
            item.priority_grade = 'critical'
        elif item.priority_score >= 0.6:
            item.priority_grade = 'high'
        elif item.priority_score >= 0.4:
            item.priority_grade = 'medium'
        else:
            item.priority_grade = 'low'

        # 권장사항
        if probe_result.abstain:
            item.recommendation = (
                f'보류 항목. 실패 모드: {probe_result.failure_mode}. '
                '독립 검토자 우선 검토 권장.'
            )
        elif item.priority_grade in ('critical', 'high'):
            item.recommendation = (
                f'불확실성 높음 (점수: {item.priority_score:.2f}). '
                '독립 검토자 검토 권장.'
            )
        else:
            item.recommendation = f'낮은 우선순위 (점수: {item.priority_score:.2f}).'

        return item

    def select(
        self,
        items: list[tuple[str, str, str]],
        conversation_time: Optional[str] = None,
    ) -> ActiveLearningResult:
        """복수 항목에 대해 불확실성 기반 우선순위를 결정한다.

        items: [(item_id, source_text, question), ...] 리스트
        """
        result = ActiveLearningResult()
        result.measured_at = __import__('datetime').datetime.now().isoformat()

        scored_items: list[ActiveLearningItem] = []
        for item_id, text, question in items:
            scored = self._score_item(item_id, text, question, conversation_time)
            scored_items.append(scored)

        # 우선순위 점수 내림차순 정렬
        scored_items.sort(key=lambda x: x.priority_score, reverse=True)

        result.items = scored_items

        # 등급별 통계
        for it in scored_items:
            if it.priority_grade == 'critical':
                result.critical_count += 1
            elif it.priority_grade == 'high':
                result.high_count += 1
            elif it.priority_grade == 'medium':
                result.medium_count += 1
            else:
                result.low_count += 1

        result.note = (
            '우선순위는 불확실성 기반 보조 지표이며, '
            '최종 라벨은 독립 검토자가 제공해야 한다.'
        )
        return result

    def to_report(self, result: ActiveLearningResult) -> str:
        """Active Learning 결과를 텍스트 보고서로 변환."""
        lines: list[str] = []
        lines.append('=== Active Learning 우선순위 보고서 ===')
        lines.append(f'측정 일시: {result.measured_at}')
        lines.append(f'총 대상 항목: {len(result.items)}건')
        lines.append('')
        lines.append('-- 우선순위 분포 --')
        lines.append(f'Critical (즉시 검토): {result.critical_count}건')
        lines.append(f'High (우선 검토): {result.high_count}건')
        lines.append(f'Medium (보통 검토): {result.medium_count}건')
        lines.append(f'Low (나중 검토): {result.low_count}건')
        lines.append('')
        lines.append('-- 우선순위 상세 (상위 10건) --')
        for it in result.items[:10]:
            lines.append(
                f'  [{it.priority_grade}] {it.item_id}: 점수={it.priority_score:.2f} | '
                f'보류={it.probe_result.abstain if it.probe_result else "N/A"} | '
                f'{it.recommendation}'
            )
        lines.append('')
        lines.append(f'비고: {result.note}')
        return '\n'.join(lines)


__all__ = [
    'ActiveLearningItem', 'ActiveLearningResult', 'ActiveLearningSelector',
]
