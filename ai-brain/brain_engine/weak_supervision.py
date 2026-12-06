#!/usr/bin/env python3
"""약한 감독 학습(Weak Supervision) 모듈.

설계 원리 (Ratner et al., 2016 "Data Programming: Weak Supervision"):
- 정답 라벨(Gold Label)이 없을 때, 여러 약한 라벨링 함수(LF)로
  잠정 라벨을 생성하고, 다수결(또는 가중 다수결)으로 결합한다.
- 결합 결과는 '참조 라벨 후보'로만 사용하며, 최종 라벨은 독립
  검토자가 제공해야 한다.

구현 라벨링 함수 (총 6개):
1. LF_target_confidence: 표적 신뢰도에 따른 라벨
2. LF_abstention: 보류 여부에 따른 라벨
3. LF_relation_type: 관계 유형에 따른 라벨
4. LF_event_count: 사건 수에 따른 라벨
5. LF_contradiction: 모순 관계 존재 여부에 따른 라벨
6. LF_time_normalized: 시간 정규화 가능 여부에 따른 라벨

결합 방식: 가중 다수결 (각 LF에 신뢰도 가중치 부여)

한계: 약한 감독 학습은 독립 검토자를 대체하지 않는다. 독립 검토자
섭외 전까지는 '참조 라벨 후보'로만 사용하며, 최종 라벨은 독립
검토자가 제공해야 한다.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional

from brain_engine.multi_event_context_probe import MultiEventContextProbe, ProbeResult


@dataclass
class LFResult:
    """단일 라벨링 함수 결과."""

    lf_name: str
    label: str  # 'confirmed' | 'contradicted' | 'abstain' | 'uncertain' | 'unknown'
    weight: float  # 0.0 ~ 1.0 (신뢰도 가중치)
    reason: str


@dataclass
class WeakSupervisionResult:
    """약한 감독 학습 결과."""

    item_id: str
    source_text: str
    question: str

    lf_results: list[LFResult] = field(default_factory=list)

    # 결합 라벨 (다수결 결과)
    combined_label: str = 'unknown'
    combined_confidence: float = 0.0

    # 라벨 분포
    label_distribution: dict[str, int] = field(default_factory=dict)

    measured_at: str = ''
    note: str = ''


class WeakSupervisionLabeler:
    """약한 감독 학습 라벨러."""

    def __init__(self, probe: Optional[MultiEventContextProbe] = None) -> None:
        self.probe = probe or MultiEventContextProbe(seed=0)

    # ---- 라벨링 함수 ----------------------------------------------------

    def _lf_target_confidence(
        self, probe_result: ProbeResult
    ) -> LFResult:
        """LF1: 표적 신뢰도에 따른 라벨."""
        conf = probe_result.question_target.confidence
        if conf == 'high':
            return LFResult('lf_target_confidence', 'confirmed', 0.8,
                            '표적 신뢰도가 high')
        elif conf == 'medium':
            return LFResult('lf_target_confidence', 'uncertain', 0.5,
                            '표적 신뢰도가 medium')
        elif conf == 'low':
            return LFResult('lf_target_confidence', 'uncertain', 0.3,
                            '표적 신뢰도가 low')
        else:
            return LFResult('lf_target_confidence', 'unknown', 0.1,
                            '표적 신뢰도가 none')

    def _lf_abstention(self, probe_result: ProbeResult) -> LFResult:
        """LF2: 보류 여부에 따른 라벨."""
        if probe_result.abstain:
            return LFResult('lf_abstention', 'abstain', 0.9,
                            '보류=true')
        return LFResult('lf_abstention', 'confirmed', 0.4,
                        '보류=false')

    def _lf_relation_type(self, probe_result: ProbeResult) -> LFResult:
        """LF3: 관계 유형에 따른 라벨."""
        if any(r.relation_type == 'contradicts' for r in probe_result.relations):
            return LFResult('lf_relation_type', 'contradicted', 0.7,
                            'contradicts 관계 존재')
        elif any(r.relation_type == 'revises' for r in probe_result.relations):
            return LFResult('lf_relation_type', 'uncertain', 0.4,
                            'revises 관계 존재')
        elif probe_result.relations:
            return LFResult('lf_relation_type', 'uncertain', 0.3,
                            '관계 존재 (contradicts/revises 아님)')
        return LFResult('lf_relation_type', 'unknown', 0.2,
                        '관계 없음')

    def _lf_event_count(self, probe_result: ProbeResult) -> LFResult:
        """LF4: 사건 수에 따른 라벨."""
        count = len(probe_result.events)
        if count >= 2:
            return LFResult('lf_event_count', 'confirmed', 0.5,
                            f'사건 {count}개 추출')
        elif count == 1:
            return LFResult('lf_event_count', 'uncertain', 0.3,
                            f'사건 {count}개 추출')
        return LFResult('lf_event_count', 'abstain', 0.8,
                        '사건 없음')

    def _lf_contradiction(self, probe_result: ProbeResult) -> LFResult:
        """LF5: 모순 관계 존재 여부에 따른 라벨."""
        if any(r.relation_type == 'contradicts' for r in probe_result.relations):
            return LFResult('lf_contradiction', 'contradicted', 0.8,
                            '모순 관계 감지')
        return LFResult('lf_contradiction', 'unknown', 0.2,
                        '모순 관계 없음')

    def _lf_time_normalized(self, probe_result: ProbeResult) -> LFResult:
        """LF6: 시간 정규화 가능 여부에 따른 라벨."""
        normalized_count = sum(
            1 for e in probe_result.events if e.time_normalized is not None
        )
        total_events = len(probe_result.events)
        if total_events == 0:
            return LFResult('lf_time_normalized', 'unknown', 0.3,
                            '사건 없음')
        if normalized_count == total_events:
            return LFResult('lf_time_normalized', 'confirmed', 0.6,
                            '모든 사건 시간 정규화 완료')
        elif normalized_count > 0:
            return LFResult('lf_time_normalize', 'uncertain', 0.4,
                            f'일부 시간 정규화 ({normalized_count}/{total_events})')
        return LFResult('lf_time_normalized', 'uncertain', 0.3,
                        '시간 정규화 없음')

    # ---- 결합 ----------------------------------------------------------

    def _combine_labels(self, lf_results: list[LFResult]) -> tuple[str, float]:
        """가중 다수결로 결합 라벨 결정."""
        if not lf_results:
            return 'unknown', 0.0

        # 라벨별 가중치 합산
        label_weights: dict[str, float] = {}
        total_weight = 0.0
        for lf in lf_results:
            label_weights[lf.label] = label_weights.get(lf.label, 0.0) + lf.weight
            total_weight += lf.weight

        if total_weight == 0:
            return 'unknown', 0.0

        # 최대 가중치 라벨 선택
        best_label = max(label_weights, key=label_weights.get)
        confidence = label_weights[best_label] / total_weight

        return best_label, confidence

    def label(
        self,
        item_id: str,
        text: str,
        question: str,
        conversation_time: Optional[str] = None,
    ) -> WeakSupervisionResult:
        """단일 항목에 약한 감독 학습 라벨을 생성한다."""
        probe_result = self.probe.probe(text, question, conversation_time=conversation_time)

        result = WeakSupervisionResult(
            item_id=item_id,
            source_text=text,
            question=question,
        )

        # 모든 LF 실행
        lf_results: list[LFResult] = [
            self._lf_target_confidence(probe_result),
            self._lf_abstention(probe_result),
            self._lf_relation_type(probe_result),
            self._lf_event_count(probe_result),
            self._lf_contradiction(probe_result),
            self._lf_time_normalized(probe_result),
        ]
        result.lf_results = lf_results

        # 결합
        combined_label, combined_confidence = self._combine_labels(lf_results)
        result.combined_label = combined_label
        result.combined_confidence = combined_confidence

        # 라벨 분포
        from collections import Counter
        result.label_distribution = dict(Counter(lf.label for lf in lf_results))

        result.measured_at = __import__('datetime').datetime.now().isoformat()
        result.note = (
            '약한 감독 학습 결과는 참조 라벨 후보로만 사용 가능하며, '
            '최종 라벨은 독립 검토자가 제공해야 한다.'
        )
        return result

    def label_batch(
        self,
        items: list[tuple[str, str, str]],
        conversation_time: Optional[str] = None,
    ) -> list[WeakSupervisionResult]:
        """복수 항목에 대해 약한 감독 학습 라벨을 생성한다."""
        return [
            self.label(item_id, text, question, conversation_time)
            for item_id, text, question in items
        ]

    def to_report(self, result: WeakSupervisionResult) -> str:
        """약한 감독 학습 결과를 텍스트 보고서로 변환."""
        lines: list[str] = []
        lines.append('=== 약한 감독 학습 라벨링 보고서 ===')
        lines.append(f'측정 일시: {result.measured_at}')
        lines.append(f'항목 ID: {result.item_id}')
        lines.append(f'질문: {result.question}')
        lines.append('')
        lines.append('-- LF 결과 --')
        for lf in result.lf_results:
            lines.append(
                f'  {lf.lf_name}: {lf.label} (가중치={lf.weight}, 이유: {lf.reason})'
            )
        lines.append('')
        lines.append('-- 결합 결과 --')
        lines.append(f'결합 라벨: {result.combined_label}')
        lines.append(f'결합 신뢰도: {result.combined_confidence:.2f}')
        lines.append(f'라벨 분포: {result.label_distribution}')
        lines.append('')
        lines.append(f'비고: {result.note}')
        return '\n'.join(lines)


__all__ = [
    'LFResult', 'WeakSupervisionResult', 'WeakSupervisionLabeler',
]
