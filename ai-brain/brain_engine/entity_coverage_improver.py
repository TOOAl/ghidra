#!/usr/bin/env python3
"""엔티티 커버리지 개선 모듈 (한계 해결 3).

EKG 엔티티 추출 범위를 확대하여 TREK vertexSet의 더 많은 엔티티를
커버한다. 순수 Python 기반, 외부 라이브러리 미사용, CPU 전용, KLUE 미사용.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional

from brain_engine.long_term_dependency_tracker import get_entity_normalizer


@dataclass
class CoverageReport:
    """엔티티 커버리지 보고서."""

    total_trek_entities: int = 0
    total_ekg_entities: int = 0
    matched_entities: int = 0
    coverage_rate: float = 0.0
    unmatched_trek_entities: list[str] = field(default_factory=list)
    improvement_notes: list[str] = field(default_factory=list)


class EntityCoverageImprover:
    """EKG 엔티티 커버리지를 개선한다.

    개선 전략:
    1. EKG의 모든 노드 (엔티티, 이벤트)를 엔티티 후보로 포함
    2. 관계의 from_node, to_node 이름도 엔티티로 추출
    3. 접두사/접미사 제거 + 약칭 매핑으로 정규화 강화
    4. 문서 내 명사구 직접 추출 (형태소 분석기 연동)
    """

    def __init__(self) -> None:
        self.normalizer = get_entity_normalizer()

    def extract_ekg_entities(self, ekg) -> set[str]:
        """EKG에서 모든 엔티티 이름을 추출한다.

        기존: node_type == 'entity'인 노드만 추출
        개선: 모든 노드 + 관계의 from/to 이름 포함
        """
        entities: set[str] = set()

        if ekg is None:
            return entities

        # 1. 모든 노드에서 이름 추출 (엔티티 타입 제한 해제)
        for node in ekg.nodes.values():
            name = getattr(node, "name", "")
            if name:
                normalized = self.normalizer.normalize(name)
                if normalized:
                    entities.add(normalized)

        # 2. 관계의 from_node, to_node 이름도 직접 추출
        for edge in ekg.edges:
            from_node = ekg.nodes.get(edge.from_node)
            to_node = ekg.nodes.get(edge.to_node)
            if from_node:
                normalized = self.normalizer.normalize(from_node.name)
                if normalized:
                    entities.add(normalized)
            if to_node:
                normalized = self.normalizer.normalize(to_node.name)
                if normalized:
                    entities.add(normalized)

        return entities

    def extract_trek_entities(self, doc: dict) -> set[str]:
        """TREK 문서에서 vertexSet 엔티티 이름을 추출한다."""
        entities: set[str] = set()
        vertex_set = doc.get("vertexSet", [])
        for mentions in vertex_set:
            if mentions:
                ename = mentions[0].get("name", "")
                if ename:
                    normalized = self.normalizer.normalize(ename)
                    if normalized:
                        entities.add(normalized)
        return entities

    def calculate_coverage(
        self,
        trek_entities: set[str],
        ekg_entities: set[str],
    ) -> CoverageReport:
        """엔티티 커버리지를 계산한다 (엄격한 완전 일치 기준)."""
        total_trek = len(trek_entities)
        total_ekg = len(ekg_entities)
        matched = trek_entities & ekg_entities
        coverage = len(matched) / total_trek if total_trek > 0 else 0.0

        unmatched = sorted(trek_entities - ekg_entities)

        report = CoverageReport(
            total_trek_entities=total_trek,
            total_ekg_entities=total_ekg,
            matched_entities=len(matched),
            coverage_rate=coverage,
            unmatched_trek_entities=unmatched[:50],  # 상위 50개만
        )

        if coverage < 0.1:
            report.improvement_notes.append(
                f"커버리지가 매우 낮음 ({coverage*100:.1f}%): EKG 엔티티 추출 범위 확대 필요"
            )
        elif coverage < 0.3:
            report.improvement_notes.append(
                f"커버리지가 낮음 ({coverage*100:.1f}%): 개선 여지 있음"
            )
        else:
            report.improvement_notes.append(
                f"커버리지가 양호함 ({coverage*100:.1f}%)"
            )

        return report

    def calculate_coverage_loose(
        self,
        trek_entities: set[str],
        ekg_entities: set[str],
    ) -> CoverageReport:
        """엔티티 커버리지를 계산한다 (부분 문자열 매칭 기준).

        trek_entity와 ekg_entity 중 하나가 다른 쪽을 포함하는 경우에도
        매칭으로 인정한다. 단, 너무 짧은 엔티티 (2자 이하)는 오탐 방지를
        위해 제외한다.
        """
        total_trek = len(trek_entities)
        total_ekg = len(ekg_entities)

        matched: set[str] = set()
        for t in trek_entities:
            if len(t) <= 2:
                continue
            for e in ekg_entities:
                if len(e) <= 2:
                    continue
                if t in e or e in t:
                    matched.add(t)
                    break

        coverage = len(matched) / total_trek if total_trek > 0 else 0.0

        unmatched = sorted(trek_entities - matched)

        report = CoverageReport(
            total_trek_entities=total_trek,
            total_ekg_entities=total_ekg,
            matched_entities=len(matched),
            coverage_rate=coverage,
            unmatched_trek_entities=unmatched[:50],
        )

        report.improvement_notes.append(
            f"Loose 매칭 커버리지: {coverage*100:.1f}% "
            f"(부분 문자열 포함 기준, 2자 초과 엔티티만)"
        )

        return report

    def improve_coverage_strategy(self, report: CoverageReport) -> list[str]:
        """커버리지 개선 전략을 제안한다."""
        strategies = []

        if report.coverage_rate < 0.05:
            strategies.append(
                "1. EKG 엔티티 추출을 모든 노드 타입으로 확대 (현재: entity 타입만)"
            )
            strategies.append(
                "2. 관계 에지의 from/to 노드 이름도 엔티티로 등록"
            )
            strategies.append(
                "3. 형태소 분석기의 명사 추출 결과를 EKG 엔티티에 추가"
            )
        elif report.coverage_rate < 0.2:
            strategies.append(
                "1. 접두사/접미사 제거 범위 확대 (예: '주식회사', '㈜', '대학교' 등)"
            )
            strategies.append(
                "2. 약칭 매핑 테이블 확장 (지역별, 업종별 약칭 추가)"
            )
        else:
            strategies.append(
                "현재 커버리지 수준이 양호함. 지속 모니터링 권장."
            )

        return strategies


# 전역 인스턴스 (싱글톤)
_improver: Optional[EntityCoverageImprover] = None
_improver_lock = __import__("threading").Lock()


def get_entity_coverage_improver() -> EntityCoverageImprover:
    """전역 EntityCoverageImprover 인스턴스를 반환한다 (싱글톤)."""
    global _improver
    with _improver_lock:
        if _improver is None:
            _improver = EntityCoverageImprover()
        return _improver
