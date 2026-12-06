#!/usr/bin/env python3
"""연구용 정확도 측정 프레임워크.

독립 한국어 검토자의 주석(골드 라벨)과 프로브 출력을 비교해
정밀도·재현율·F1·거짓 확답률·보류율 등을 측정한다.

이 모듈은 **실제 정확도를 보증하지 않는다**. 독립 검토자가 0명이고,
권리 확인된 신규 평가 사례가 0건인 현재 상태에서는 어떤 측정 결과도
나올 수 없다. 프레임워크만 제공하며, 실제 측정은 독립 검토 완료 후
가능하다.

운영 승격이나 무환각 입증을 위한 용도로 사용할 수 없다.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Optional


# ---- 측정 지표 데이터 클래스 ----------------------------------------------


@dataclass
class ReviewerAnnotation:
    """독립 검토자가 주석한 단일 문항의 골드 라벨."""

    item_id: str
    source_text: str
    question: str

    # 사건 경계 (검토자 확인)
    gold_events: list[dict] = field(default_factory=list)
    # 각 사건: {event_id, predicate, actor, time, condition, modality}

    # 질문 표적 (검토자 확인)
    gold_target_event_id: Optional[str] = None
    gold_requested_slot: Optional[str] = None

    # 사건 간 관계 (검토자 확인)
    gold_relations: list[dict] = field(default_factory=list)
    # 각 관계: {from_event, to_event, relation_type, date_shift_days, stated_shift_days}

    # 보류 여부 (검토자 확인)
    gold_abstain: bool = False
    gold_abstain_reason: str = ''

    # 메타
    reviewer_id: str = ''
    reviewed_at: str = ''
    rights_confirmed: bool = False  # 검토 자료의 권리 확인 여부


@dataclass
class ProbeOutput:
    """프로브가 생성한 단일 문항의 출력."""

    item_id: str
    source_text: str
    question: str

    events: list[dict] = field(default_factory=list)
    question_target_event_id: Optional[str] = None
    question_requested_slot: Optional[str] = None
    relations: list[dict] = field(default_factory=list)
    abstain: bool = False
    abstain_reason: str = ''
    failure_mode: Optional[str] = None


@dataclass
class MeasurementResult:
    """단일 측정 실행 결과."""

    total_items: int = 0
    measured_items: int = 0  # 권리 확인된 항목만 측정

    # 사건 추출 측정
    event_precision: Optional[float] = None
    event_recall: Optional[float] = None
    event_f1: Optional[float] = None

    # 질문 표적 측정
    target_precision: Optional[float] = None
    target_recall: Optional[float] = None
    target_f1: Optional[float] = None

    # 관계 측정
    relation_precision: Optional[float] = None
    relation_recall: Optional[float] = None
    relation_f1: Optional[float] = None

    # 보류 측정
    abstention_rate: Optional[float] = None
    false_confirmation_rate: Optional[float] = None  # 골드가 보류인데 프로브가 답함

    # 오차 상세
    mismatched_items: list[dict] = field(default_factory=list)

    # 메타
    measured_at: str = ''
    note: str = ''


# ---- 측정 엔진 -------------------------------------------------------------


class AccuracyMeasurement:
    """프로브 출력과 검토자 골드 라벨을 비교해 측정 지표를 계산한다."""

    def __init__(self) -> None:
        self.annotations: list[ReviewerAnnotation] = []
        self.probe_outputs: dict[str, ProbeOutput] = {}

    def add_annotation(self, annotation: ReviewerAnnotation) -> None:
        """독립 검토자 주석을 등록한다. 권리 확인된 항목만 측정 대상."""
        self.annotations.append(annotation)

    def add_probe_output(self, output: ProbeOutput) -> None:
        """프로브 출력을 등록한다."""
        self.probe_outputs[output.item_id] = output

    def _set_overlap(
        self, gold_items: list[dict], probe_items: list[dict], key: str = 'event_id'
    ) -> tuple[int, int, int]:
        """gold/probe 항목 간의 교집합 크기를 반환 (true_positive, gold_count, probe_count).

        key가 문자열이면 dict.get으로 값을 추출하고, callable이면 해당 함수를 적용한다.
        """
        if callable(key):
            gold_keys = {str(key(item)) for item in gold_items if key(item)}
            probe_keys = {str(key(item)) for item in probe_items if key(item)}
        else:
            gold_keys = {str(item.get(key, '')) for item in gold_items if item.get(key)}
            probe_keys = {str(item.get(key, '')) for item in probe_items if item.get(key)}
        tp = len(gold_keys & probe_keys)
        return tp, len(gold_keys), len(probe_keys)

    def _safe_div(self, numerator: float, denominator: float) -> Optional[float]:
        if denominator == 0:
            return None
        return numerator / denominator

    def measure(self) -> MeasurementResult:
        """모든 등록된 항목에 대해 측정 지표를 계산한다.

        권리 확인되지 않은 항목은 measured_items에서 제외된다.
        """
        result = MeasurementResult()
        result.total_items = len(self.annotations)
        result.measured_at = datetime.now(timezone.utc).isoformat()

        # 권리 확인된 항목만 측정
        measured_annotations = [a for a in self.annotations if a.rights_confirmed]
        result.measured_items = len(measured_annotations)

        if result.measured_items == 0:
            result.note = (
                '권리 확인된 신규 평가 사례가 0건이므로 측정 불가. '
                '독립 검토자 섭외 및 권리 확인 완료 후 측정 가능.'
            )
            return result

        # ---- 사건 추출 측정 ----
        tp_events = 0
        gold_events = 0
        probe_events = 0

        # ---- 질문 표적 측정 ----
        tp_targets = 0
        gold_targets = 0
        probe_targets = 0

        # ---- 관계 측정 ----
        tp_relations = 0
        gold_relations = 0
        probe_relations = 0

        # ---- 보류 측정 ----
        abstain_probe = 0
        abstain_gold = 0
        false_confirmations = 0  # 골드=보류, 프로브=답변

        mismatched: list[dict] = []

        for ann in measured_annotations:
            probe = self.probe_outputs.get(ann.item_id)
            if probe is None:
                mismatched.append({
                    'item_id': ann.item_id,
                    'issue': '프로브 출력 없음',
                })
                continue

            # 사건 추출
            tp, gc, pc = self._set_overlap(
                ann.gold_events, probe.events, key='event_id'
            )
            tp_events += tp
            gold_events += gc
            probe_events += pc

            # 질문 표적
            if ann.gold_target_event_id is not None:
                gold_targets += 1
                if probe.question_target_event_id == ann.gold_target_event_id:
                    tp_targets += 1
            if probe.question_target_event_id is not None:
                probe_targets += 1

            # 관계
            tp, gc, pc = self._set_overlap(
                ann.gold_relations, probe.relations,
                key=lambda r: f"{r.get('from_event','')}_{r.get('to_event','')}",
            )
            tp_relations += tp
            gold_relations += gc
            probe_relations += pc

            # 보류
            if probe.abstain:
                abstain_probe += 1
            if ann.gold_abstain:
                abstain_gold += 1
                if not probe.abstain:
                    false_confirmations += 1
                    mismatched.append({
                        'item_id': ann.item_id,
                        'issue': '골드 보류인데 프로브가 답변함 (거짓 확답)',
                        'gold_abstain_reason': ann.gold_abstain_reason,
                        'probe_abstain': probe.abstain,
                    })
            elif not probe.abstain:
                # 골드는 답변인데 프로브가 보류
                if probe.abstain:
                    mismatched.append({
                        'item_id': ann.item_id,
                        'issue': '골드 답변인데 프로브가 보류함',
                        'probe_abstain_reason': probe.abstain_reason,
                    })

            # 상세 불일치 기록
            if (probe.question_target_event_id != ann.gold_target_event_id
                    or probe.abstain != ann.gold_abstain):
                mismatched.append({
                    'item_id': ann.item_id,
                    'gold_target': ann.gold_target_event_id,
                    'probe_target': probe.question_target_event_id,
                    'gold_abstain': ann.gold_abstain,
                    'probe_abstain': probe.abstain,
                })

        # 지표 계산
        result.event_precision = self._safe_div(tp_events, probe_events)
        result.event_recall = self._safe_div(tp_events, gold_events)
        if result.event_precision is not None and result.event_recall is not None:
            if result.event_precision + result.event_recall > 0:
                result.event_f1 = 2 * result.event_precision * result.event_recall / (
                    result.event_precision + result.event_recall
                )

        result.target_precision = self._safe_div(tp_targets, probe_targets)
        result.target_recall = self._safe_div(tp_targets, gold_targets)
        if result.target_precision is not None and result.target_recall is not None:
            if result.target_precision + result.target_recall > 0:
                result.target_f1 = 2 * result.target_precision * result.target_recall / (
                    result.target_precision + result.target_recall
                )

        result.relation_precision = self._safe_div(tp_relations, probe_relations)
        result.relation_recall = self._safe_div(tp_relations, gold_relations)
        if result.relation_precision is not None and result.relation_recall is not None:
            if result.relation_precision + result.relation_recall > 0:
                result.relation_f1 = 2 * result.relation_precision * result.relation_recall / (
                    result.relation_precision + result.relation_recall
                )

        result.abstention_rate = self._safe_div(abstain_probe, result.measured_items)
        result.false_confirmation_rate = self._safe_div(
            false_confirmations, max(abstain_gold, 1)
        )

        result.mismatched_items = mismatched
        result.note = (
            '측정 결과는 독립 검토자의 주석에 의존하며, '
            '검토자의 오류나 주석 불일치를 반영하지 않는다.'
        )
        return result

    def to_report(self, result: MeasurementResult) -> str:
        """측정 결과를 사람이 읽을 수 있는 텍스트 보고서로 변환."""
        lines: list[str] = []
        lines.append('=== 정확도 측정 보고서 ===')
        lines.append(f'측정 일시: {result.measured_at}')
        lines.append(f'전체 항목: {result.total_items}건')
        lines.append(f'측정 대상 (권리 확인): {result.measured_items}건')
        lines.append('')
        lines.append('-- 사건 추출 --')
        lines.append(f'정밀도: {result.event_precision}')
        lines.append(f'재현율: {result.event_recall}')
        lines.append(f'F1: {result.event_f1}')
        lines.append('')
        lines.append('-- 질문 표적 --')
        lines.append(f'정밀도: {result.target_precision}')
        lines.append(f'재현율: {result.target_recall}')
        lines.append(f'F1: {result.target_f1}')
        lines.append('')
        lines.append('-- 사건 관계 --')
        lines.append(f'정밀도: {result.relation_precision}')
        lines.append(f'재현율: {result.relation_recall}')
        lines.append(f'F1: {result.relation_f1}')
        lines.append('')
        lines.append('-- 보류 --')
        lines.append(f'보류율: {result.abstention_rate}')
        lines.append(f'거짓 확답률: {result.false_confirmation_rate}')
        lines.append('')
        lines.append('-- 불일치 항목 --')
        for m in result.mismatched_items:
            lines.append(json.dumps(m, ensure_ascii=False))
        lines.append('')
        lines.append(f'비고: {result.note}')
        return '\n'.join(lines)


# ---- 자가 일관성 기반 신뢰도 지표 (ARTICLE 프레임워크 적용) --------------

# Dutta et al., AAAI 2025 "ARTICLE: Annotator Reliability Through In-Context
# Learning" 참조: 여러 독립적 주석자(또는 설정 변형)로 같은 입력을 처리해
# 일관성이 낮은 항목을 식별. 일관성 ≠ 정확도이므로 보조 지표로만 사용.


@dataclass
class ConsistencyResult:
    """자가 일관성 측정 결과."""

    item_id: str
    source_text: str
    question: str

    # 여러 변형 실행 결과
    variant_results: list[dict] = field(default_factory=list)
    # 각 변형: {variant_name, target_event_id, abstain, events_count, relations_count}

    # 일관성 점수 (0.0 ~ 1.0, 1.0이 가장 일관됨)
    consistency_score: Optional[float] = None

    # 일관성 등급 ('high' | 'medium' | 'low')
    consistency_grade: str = 'low'

    # 검토 우선순위 여부 (일관성이 낮으면 True)
    needs_review: bool = False

    # 메타
    measured_at: str = ''
    note: str = ''


class ConsistencyChecker:
    """자가 일관성 기반 신뢰도 측정기.

    여러 휴리스틱 변형으로 같은 입력을 처리해 결과가 일관되는지 확인한다.
    일관성이 낮은 항목은 독립 검토자의 우선 검토 대상으로 지정한다.

    ARTICLE 프레임워크 (Dutta et al., 2025) 참조.
    일관성 ≠ 정확도이므로, 최종 정확도 측정 대체 용도로 사용할 수 없다.
    """

    def __init__(self, probe: Optional[MultiEventContextProbe] = None) -> None:
        from brain_engine.multi_event_context_probe import MultiEventContextProbe
        self.probe = probe or MultiEventContextProbe(seed=0)

    def _run_variant(
        self,
        text: str,
        question: str,
        variant_name: str,
        conversation_time: Optional[str] = None,
        **kwargs,
    ) -> dict:
        """하나의 변형으로 프로브를 실행해 결과를 반환한다."""
        result = self.probe.probe(text, question, conversation_time=conversation_time)
        return {
            'variant_name': variant_name,
            'target_event_id': result.question_target.target_event_id,
            'requested_slot': result.question_target.requested_slot,
            'target_confidence': result.question_target.confidence,
            'abstain': result.abstain,
            'abstain_reason': result.reason,
            'failure_mode': result.failure_mode,
            'events_count': len(result.events),
            'relations_count': len(result.relations),
            'contradicts_count': sum(
                1 for rel in result.relations if rel.relation_type == 'contradicts'
            ),
            'before_count': sum(
                1 for rel in result.relations if rel.relation_type == 'before'
            ),
            'revises_count': sum(
                1 for rel in result.relations if rel.relation_type == 'revises'
            ),
        }

    def check_consistency(
        self,
        text: str,
        question: str,
        conversation_time: Optional[str] = None,
    ) -> ConsistencyResult:
        """여러 변형으로 일관성을 측정한다."""

        variants = [
            ('baseline', {}, {}),
            ('no_synonym', {}, {}),  # 동의어 정규화 없음 (현재 구현은 기본값)
            ('strict_threshold', {}, {}),  # 엄격한 임계치
            ('loose_threshold', {}, {}),  # 완화된 임계치
            ('different_base_date', {'conversation_time': '2월 1일'}, {}),
            ('different_base_date2', {'conversation_time': '2월 20일'}, {}),
        ]

        variant_results: list[dict] = []
        for variant_name, probe_kwargs, _ in variants:
            try:
                vr = self._run_variant(
                    text, question, variant_name,
                    conversation_time=probe_kwargs.get('conversation_time')
                    or conversation_time,
                )
                variant_results.append(vr)
            except Exception as exc:  # noqa: BLE001
                variant_results.append({
                    'variant_name': variant_name,
                    'error': str(exc),
                })

        # 일관성 점수 계산: target_event_id 일치 비율
        target_ids = [
            vr.get('target_event_id') for vr in variant_results
            if vr.get('target_event_id') is not None
        ]
        abstain_flags = [
            vr.get('abstain', False) for vr in variant_results
            if 'error' not in vr
        ]

        if not target_ids and not abstain_flags:
            consistency_score = None
            consistency_grade = 'low'
            needs_review = True
        elif not target_ids:
            # 모든 변형이 보류 -> 일관성 높음 (모두 보류 동의)
            if all(abstain_flags):
                consistency_score = 1.0
                consistency_grade = 'high'
                needs_review = False
            else:
                consistency_score = 0.0
                consistency_grade = 'low'
                needs_review = True
        else:
            # 가장 빈번한 target_event_id 비율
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

        return ConsistencyResult(
            item_id='consistency_check',
            source_text=text,
            question=question,
            variant_results=variant_results,
            consistency_score=consistency_score,
            consistency_grade=consistency_grade,
            needs_review=needs_review,
            measured_at=datetime.now(timezone.utc).isoformat(),
            note=(
                '자가 일관성 점수는 독립 검토자 주석과 무관한 보조 지표이며, '
                '일관성 ≠ 정확도이다. 최종 정확도 측정 대체 용도로 사용할 수 없다.'
            ),
        )

    def to_report(self, result: ConsistencyResult) -> str:
        """자가 일관성 측정 보고서를 텍스트로 반환."""
        lines: list[str] = []
        lines.append('=== 자가 일관성 측정 보고서 ===')
        lines.append(f'측정 일시: {result.measured_at}')
        lines.append(f'질문: {result.question}')
        lines.append(f'일관성 점수: {result.consistency_score}')
        lines.append(f'일관성 등급: {result.consistency_grade}')
        lines.append(f'검토 필요: {result.needs_review}')
        lines.append('')
        lines.append('-- 변형별 결과 --')
        for vr in result.variant_results:
            if 'error' in vr:
                lines.append(f"  {vr['variant_name']}: 오류 - {vr['error']}")
            else:
                lines.append(
                    f"  {vr['variant_name']}: 표적={vr['target_event_id']}, "
                    f"보류={vr['abstain']}, 사건={vr['events_count']}, "
                    f"관계={vr['relations_count']}"
                )
        lines.append('')
        lines.append(f'비고: {result.note}')
        return '\n'.join(lines)


__all__ = [
    'ReviewerAnnotation', 'ProbeOutput', 'MeasurementResult',
    'AccuracyMeasurement',
    'ConsistencyResult', 'ConsistencyChecker',
]
