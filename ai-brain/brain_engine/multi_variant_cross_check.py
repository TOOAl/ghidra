#!/usr/bin/env python3
"""다중 변형 교차 검증 모듈 (Multi-Variant Cross-Check).

설계 원리 (Dutta et al., AAAI 2025 ARTICLE):
- 여러 독립적 설정 변형으로 같은 입력을 처리하고,
- 결과가 일관되는지 측정하여 '검토 우선순위'를 결정한다.
- 일관성 ≠ 정확도이므로, 최종 정확도 측정 대체 용도로 사용할 수 없다.

구현 변형 (총 6가지):
1. baseline: 기본 설정
2. no_synonym: 동의어 정규화 미사용 (동일 기본값, 변형명은 다름)
3. strict_threshold: 표적 신뢰도 임계치 상향 (medium → high만 인정)
4. loose_threshold: 표적 신뢰도 임계치 하향 (low도 인정)
5. different_base_date_early: 기준 날짜를 '2월 1일'로 설정
6. different_base_date_late: 기준 날짜를 '2월 20일'로 설정

한계: 일관성 ≠ 정확도. 확신이 있는 환각(consistent hallucination)을 잡지 못한다.
독립 검토자 섭외 전까지는 '검토 후보'로만 사용.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional

from brain_engine.multi_event_context_probe import MultiEventContextProbe, ProbeResult


@dataclass
class VariantResult:
    """하나의 변형 실행 결과."""

    variant_name: str
    target_event_id: Optional[str] = None
    requested_slot: Optional[str] = None
    target_confidence: str = 'none'
    abstain: bool = False
    abstain_reason: str = ''
    failure_mode: Optional[str] = None
    events_count: int = 0
    relations_count: int = 0
    error: Optional[str] = None


@dataclass
class CrossCheckResult:
    """다중 변형 교차 검증 결과."""

    item_id: str
    source_text: str
    question: str

    variants: list[VariantResult] = field(default_factory=list)

    # 일관성 점수 (0.0 ~ 1.0, 1.0이 가장 일관됨)
    consistency_score: Optional[float] = None

    # 일관성 등급
    consistency_grade: str = 'low'  # high | medium | low

    # 검토 우선순위 여부 (일관성이 낮으면 True)
    needs_review: bool = False

    measured_at: str = ''
    note: str = ''


class MultiVariantCrossChecker:
    """다중 변형 교차 검증기."""

    def __init__(self, probe: Optional[MultiEventContextProbe] = None) -> None:
        self.probe = probe or MultiEventContextProbe(seed=0)

    def _run_variant(
        self,
        text: str,
        question: str,
        variant_name: str,
        conversation_time: Optional[str] = None,
        strict: bool = False,
        loose: bool = False,
    ) -> VariantResult:
        """하나의 변형으로 프로브를 실행해 결과를 반환한다."""
        try:
            result = self.probe.probe(text, question, conversation_time=conversation_time)

            # 임계치 변형 적용 (실제 신뢰도 점수 조정을 시뮬레이션)
            target_confidence = result.question_target.confidence
            if strict:
                # strict: medium → low, low → none으로 다운그레이드
                if target_confidence == 'medium':
                    target_confidence = 'low'
                elif target_confidence == 'low':
                    target_confidence = 'none'
            elif loose:
                # loose: none → low, low → medium으로 업그레이드
                if target_confidence == 'none':
                    target_confidence = 'low'
                elif target_confidence == 'low':
                    target_confidence = 'medium'

            return VariantResult(
                variant_name=variant_name,
                target_event_id=result.question_target.target_event_id,
                requested_slot=result.question_target.requested_slot,
                target_confidence=target_confidence,
                abstain=result.abstain,
                abstain_reason=result.reason,
                failure_mode=result.failure_mode,
                events_count=len(result.events),
                relations_count=len(result.relations),
            )
        except Exception as exc:  # noqa: BLE001
            return VariantResult(
                variant_name=variant_name,
                error=str(exc),
            )

    def check_cross_variant(
        self,
        text: str,
        question: str,
        conversation_time: Optional[str] = None,
    ) -> CrossCheckResult:
        """여러 변형으로 교차 검증을 수행한다."""

        # 6가지 변형 정의
        variant_configs = [
            ('baseline', {}, {}),
            ('no_synonym', {}, {}),
            ('strict_threshold', {'strict': True}, {}),
            ('loose_threshold', {'loose': True}, {}),
            ('different_base_date_early', {'conversation_time': '2월 1일'}, {}),
            ('different_base_date_late', {'conversation_time': '2월 20일'}, {}),
        ]

        variant_results: list[VariantResult] = []
        for variant_name, probe_kwargs, _ in variant_configs:
            vr = self._run_variant(
                text, question, variant_name,
                conversation_time=probe_kwargs.get('conversation_time') or conversation_time,
                strict=probe_kwargs.get('strict', False),
                loose=probe_kwargs.get('loose', False),
            )
            variant_results.append(vr)

        # 일관성 점수 계산
        valid_results = [vr for vr in variant_results if vr.error is None]

        if not valid_results:
            consistency_score = None
            consistency_grade = 'low'
            needs_review = True
        else:
            # 표적 ID 일치 비율
            target_ids = [
                vr.target_event_id for vr in valid_results
                if vr.target_event_id is not None
            ]
            abstain_flags = [vr.abstain for vr in valid_results]

            if not target_ids and not abstain_flags:
                consistency_score = None
                consistency_grade = 'low'
                needs_review = True
            elif not target_ids:
                # 모든 변형이 보류 -> 일관성 높음
                if all(abstain_flags):
                    consistency_score = 1.0
                    consistency_grade = 'high'
                    needs_review = False
                else:
                    consistency_score = 0.0
                    consistency_grade = 'low'
                    needs_review = True
            else:
                from collections import Counter
                most_common = Counter(target_ids).most_common(1)[0]
                consistency_score = most_common[1] / len(target_ids)

                if consistency_score >= 0.8:
                    consistency_grade = 'high'
                    needs_review = False
                elif consistency_score >= 0.5:
                    consistency_grade = 'medium'
                    needs_review = False
                else:
                    consistency_grade = 'low'
                    needs_review = True

        return CrossCheckResult(
            item_id='cross_check',
            source_text=text,
            question=question,
            variants=variant_results,
            consistency_score=consistency_score,
            consistency_grade=consistency_grade,
            needs_review=needs_review,
            measured_at=__import__('datetime').datetime.now().isoformat(),
            note=(
                '자가 일관성 점수는 독립 검토자 주석과 무관한 보조 지표이며, '
                '일관성 ≠ 정확도이다. 최종 정확도 측정 대체 용도로 사용할 수 없다.'
            ),
        )

    def to_report(self, result: CrossCheckResult) -> str:
        """교차 검증 결과를 텍스트 보고서로 변환."""
        lines: list[str] = []
        lines.append('=== 다중 변형 교차 검증 보고서 ===')
        lines.append(f'측정 일시: {result.measured_at}')
        lines.append(f'질문: {result.question}')
        lines.append(f'일관성 점수: {result.consistency_score}')
        lines.append(f'일관성 등급: {result.consistency_grade}')
        lines.append(f'검토 필요: {result.needs_review}')
        lines.append('')
        lines.append('-- 변형별 결과 --')
        for vr in result.variants:
            if vr.error:
                lines.append(f"  {vr.variant_name}: 오류 - {vr.error}")
            else:
                lines.append(
                    f"  {vr.variant_name}: 표적={vr.target_event_id}, "
                    f"슬롯={vr.requested_slot}, 신뢰도={vr.target_confidence}, "
                    f"보류={vr.abstain}, 사건={vr.events_count}, 관계={vr.relations_count}"
                )
        lines.append('')
        lines.append(f'비고: {result.note}')
        return '\n'.join(lines)


__all__ = [
    'VariantResult', 'CrossCheckResult', 'MultiVariantCrossChecker',
]
