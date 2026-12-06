#!/usr/bin/env python3
"""KLUE 참조 골드 데이터와 우리 연구 스키마 간 스키마 매핑 모듈.

KLUE (Park et al., NeurIPS 2021)는 CC BY-SA 4.0 라이선스로 배포되는
한국어 NLU 벤치마크다. KLUE-NLI는 전제(premise)와 가설(hypothesis) 쌍으로
구성되며, 라벨은 entailment/contradiction/neutral이다.

우리 연구 스키마(다중 사건·질문 표적 분리)와 KLUE-NLI 스키마가 다르므로,
직접 평가 데이터로 사용할 수는 없다. 다만 참조 골드로 사용해
스키마 매핑 연구를 수행할 수 있다.

이 모듈은 연구용 참조 자료이며, 실제 정확도 측정에 사용할 수 없다.
운영 승격이나 무환각 입증을 위한 용도로 사용할 수 없다.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional


# KLUE-NLI 라벨 매핑
KLUE_NLI_LABELS = ('entailment', 'contradiction', 'neutral')

# 우리 연구 스키마의 claim_status와 KLUE 라벨 매핑
KLUE_TO_CLAIM_STATUS = {
    'entailment': 'confirmed',   # 전제가 가설을 함의 → 확인됨
    'contradiction': 'contradicted',  # 전제가 가설을 모순 → 모순됨
    'neutral': 'unknown',  # 전제가 가설을 확인도 모순도 하지 않음 → 알 수 없음
}


@dataclass
class KLUE_NLI_Item:
    """KLUE-NLI 단일 항목."""

    premise: str  # 전제 문장
    hypothesis: str  # 가설 문장
    label: str  # entailment | contradiction | neutral
    pair_id: Optional[str] = None


@dataclass
class MappedResearchItem:
    """우리 연구 스키마로 매핑된 항목."""

    klue_pair_id: Optional[str]
    source_text: str  # 매핑된 원문 (전제)
    question: str  # 매핑된 질문 (가설 기반)
    mapped_claim_status: str  # confirmed | contradicted | unknown | abstained
    mapped_abstain: bool
    mapped_abstain_reason: str
    mapping_note: str


class KLUESchemaMapper:
    """KLUE-NLI 항목을 우리 연구 스키마로 매핑한다."""

    def __init__(self) -> None:
        self.mapping_log: list[str] = []

    def map_nli_item(self, item: KLUE_NLI_Item) -> MappedResearchItem:
        """KLUE-NLI 항목을 우리 연구 스키마로 매핑한다.

        KLUE-NLI의 전제는 우리 연구의 '원문'으로, 가설은 '질문'으로
        매핑된다. 라벨은 claim_status로 매핑된다.

        한계: KLUE-NLI는 단일 문장 수준의 추론(task)이며, 우리 연구는
        다중 사건·질문 표적 분리이므로 스키마가 완전히 일치하지 않는다.
        참조 골드로만 사용 가능.
        """
        premise = item.premise.strip()
        hypothesis = item.hypothesis.strip()

        # claim_status 매핑
        mapped_claim_status = KLUE_TO_CLAIM_STATUS.get(item.label, 'unknown')

        # abstain 판단: 중립 라벨은 보류 후보로 간주
        mapped_abstain = (item.label == 'neutral')
        mapped_abstain_reason = (
            'KLUE-NLI 중립 라벨: 전제가 가설을 확인도 모순도 하지 않음'
            if mapped_abstain else ''
        )

        # 매핑 노트
        note_parts = [
            f'KLUE 라벨: {item.label}',
            f'매핑된 claim_status: {mapped_claim_status}',
            '스키마 불일치: KLUE-NLI는 단일 문장 추론, 우리 연구는 다중 사건 분리',
        ]
        mapping_note = ' | '.join(note_parts)

        self.mapping_log.append(
            f'pair_id={item.pair_id}: premise="{premise[:40]}..." → '
            f'hypothesis="{hypothesis[:40]}..." → claim_status={mapped_claim_status}'
        )

        return MappedResearchItem(
            klue_pair_id=item.pair_id,
            source_text=premise,
            question=hypothesis,
            mapped_claim_status=mapped_claim_status,
            mapped_abstain=mapped_abstain,
            mapped_abstain_reason=mapped_abstain_reason,
            mapping_note=mapping_note,
        )

    def map_batch(self, items: list[KLUE_NLI_Item]) -> list[MappedResearchItem]:
        """KLUE-NLI 항목 리스트를 일괄 매핑한다."""
        return [self.map_nli_item(item) for item in items]

    def get_mapping_stats(self, mapped_items: list[MappedResearchItem]) -> dict:
        """매핑 통계를 반환한다."""
        total = len(mapped_items)
        if total == 0:
            return {'total': 0}

        claim_counts: dict[str, int] = {}
        abstain_count = 0
        for item in mapped_items:
            claim_counts[item.mapped_claim_status] = (
                claim_counts.get(item.mapped_claim_status, 0) + 1
            )
            if item.mapped_abstain:
                abstain_count += 1

        return {
            'total': total,
            'claim_status_distribution': claim_counts,
            'abstain_count': abstain_count,
            'abstain_rate': abstain_count / total,
            'mapping_log_count': len(self.mapping_log),
        }

    def to_report(self, mapped_items: list[MappedResearchItem]) -> str:
        """매핑 결과를 텍스트 보고서로 반환."""
        lines: list[str] = []
        lines.append('=== KLUE 참조 골드 데이터 스키마 매핑 보고서 ===')
        lines.append('')
        stats = self.get_mapping_stats(mapped_items)
        lines.append(f'매핑 항목 수: {stats["total"]}건')
        lines.append(f'claim_status 분포: {stats["claim_status_distribution"]}')
        lines.append(f'보류 항목: {stats["abstain_count"]}건 (비율: {stats["abstain_rate"]:.2f})')
        lines.append('')
        lines.append('-- 매핑 로그 (최대 10건) --')
        for log in self.mapping_log[:10]:
            lines.append(f'  {log}')
        lines.append('')
        lines.append('-- 매핑 상세 (최대 5건) --')
        for item in mapped_items[:5]:
            lines.append(
                f'  pair_id={item.klue_pair_id}: '
                f'원문="{item.source_text[:50]}..." | '
                f'질문="{item.question[:50]}..." | '
                f'claim_status={item.mapped_claim_status} | '
                f'보류={item.mapped_abstain}'
            )
        lines.append('')
        lines.append('한계: KLUE-NLI는 단일 문장 수준 추론이며, 우리 연구 스키마(다중 사건·질문 표적 분리)와 완전히 일치하지 않는다. 참조 골드로만 사용 가능.')
        return '\n'.join(lines)


# ---------------------------------------------------------------------------
# KLUE-NNER 개체 타입 ↔ 우리 연구 7개 변수 매핑
# ---------------------------------------------------------------------------

# KLUE-NER가 정의하는 7개 개체 타입 (OG, PS, QT, LC, DT, TI, QN)
KLUE_NER_TYPES = ("OG", "PS", "QT", "LC", "DT", "TI", "QN")

# KLUE-NER 타입 → 우리 연구 변수 (시간, 장소, 행위자, 목적, 수단, 조건, 결과)
# 값: (모델 변수명, 매핑 신뢰도). 조직·호칭은 행위자 유형으로,
# 수량·기타 명사는 수단/결과로 근사 매핑한다(휴리스틱).
KLUE_NER_TO_MODEL_VAR: dict[str, tuple[str, float]] = {
    "DT": ("시간", 1.0),    # 날짜/시간 → 시간
    "LC": ("장소", 1.0),    # 위치 → 장소
    "PS": ("행위자", 1.0),  # 인물 → 행위자
    "OG": ("행위자", 0.9),  # 조직 → 행위자 (주체)
    "TI": ("행위자", 0.85),  # 타이틀/호칭 → 행위자
    "QT": ("수단", 0.6),    # 수량 → 수단 (수단적 역할)
    "QN": ("결과", 0.6),    # 기타 명사 → 결과
}

# 모델 변수 → 해당 KLUE-NER 타입들 (역방향 조회용)
MODEL_VAR_TO_KLUE_NER_TYPES: dict[str, list[str]] = {
    var: [] for var in ("시간", "장소", "행위자", "목적", "수단", "조건", "결과")
}
for _klue_type, (_var, _conf) in KLUE_NER_TO_MODEL_VAR.items():
    MODEL_VAR_TO_KLUE_NER_TYPES[_var].append(_klue_type)


def map_klue_ner_type(klue_type: str) -> tuple[str, float]:
    """KLUE-NER 개체 타입을 우리 연구 변수로 매핑한다.

    Args:
        klue_type: KLUE-NER 태그 (예: 'LC', 'DT')

    Returns:
        (모델 변수명, 매핑 신뢰도). 매핑할 수 없으면 ('결과', 0.0).
    """
    return KLUE_NER_TO_MODEL_VAR.get(klue_type.upper(), ("결과", 0.0))


@dataclass
class MappedKLUENEREntity:
    """매핑된 KLUE-NER 개체."""

    text: str
    klue_type: str
    model_var: str
    mapping_confidence: float


class KLUENERMapper:
    """KLUE-NER 개체를 우리 연구 7개 변수 스키마로 매핑한다."""

    def __init__(self) -> None:
        self.mapping_log: list[str] = []

    def map_entity(self, text: str, klue_type: str) -> MappedKLUENEREntity:
        model_var, confidence = map_klue_ner_type(klue_type)
        self.mapping_log.append(
            f'text="{text[:40]}" klue_type={klue_type} → model_var={model_var} '
            f'(conf={confidence})'
        )
        return MappedKLUENEREntity(
            text=text,
            klue_type=klue_type,
            model_var=model_var,
            mapping_confidence=confidence,
        )

    def map_entities(
        self, entities: list[tuple[str, str]]
    ) -> list[MappedKLUENEREntity]:
        """(텍스트, KLUE 타입) 리스트를 매핑된 엔티티 리스트로 변환한다."""
        return [self.map_entity(text, klue_type) for text, klue_type in entities]

    def map_batch(
        self, samples: list[dict]
    ) -> list[list[MappedKLUENEREntity]]:
        """samples: [{'text': str, 'entities': [(text, type), ...]}, ...]"""
        return [self.map_entities(s.get("entities", [])) for s in samples]

    def get_mapping_stats(
        self, mapped_samples: list[list[MappedKLUENEREntity]]
    ) -> dict:
        total = sum(len(items) for items in mapped_samples)
        if total == 0:
            return {"total": 0}
        var_counts: dict[str, int] = {}
        type_counts: dict[str, int] = {}
        for items in mapped_samples:
            for item in items:
                var_counts[item.model_var] = var_counts.get(item.model_var, 0) + 1
                type_counts[item.klue_type] = type_counts.get(item.klue_type, 0) + 1
        return {
            "total": total,
            "model_var_distribution": var_counts,
            "klue_type_distribution": type_counts,
            "mapping_log_count": len(self.mapping_log),
        }


__all__ = [
    'KLUE_NLI_Item', 'MappedResearchItem', 'KLUESchemaMapper',
    'KLUE_TO_CLAIM_STATUS', 'KLUE_NLI_LABELS',
    'KLUE_NER_TYPES', 'KLUE_NER_TO_MODEL_VAR',
    'MODEL_VAR_TO_KLUE_NER_TYPES', 'map_klue_ner_type',
    'MappedKLUENEREntity', 'KLUENERMapper',
]
