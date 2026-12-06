#!/usr/bin/env python3
"""교차언어 관계 매핑기 (Cross-lingual Relation Mapper).

한국어와 영어 관계 유형을 의미적으로 매핑하여,
EKG 관계(temporal/causal/argument)와 TREK 라벨(org:member_of 등) 간의
분류 체계 차이를 극복한다.

연구 기반 (웹 검색 결과):
- Cross-lingual Annotation Projection: 영어 RE → 한국어로 투영
- 의미적 관계 클러스터링: 여러 언어의 관계 표현을 의미적으로 클러스터링
- Cross-lingual Entity Resolution: 언어 간 동일한 개체 식별

순수 Python 기반, 외부 라이브러리 미사용, CPU 전용, KLUE 미사용.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional


@dataclass
class CrossLingualRelationMapping:
    """단일 교차언어 관계 매핑."""

    source_language: str       # 'ko' | 'en'
    source_relation: str       # 소스 언어 관계 유형
    target_language: str       # 'ko' | 'en'
    target_relation: str       # 대상 언어 관계 유형
    semantic_similarity: float  # 0.0 ~ 1.0 (의미적 유사도)
    confidence_weight: float = 1.0  # 매핑 신뢰도 가중치


@dataclass
class RelationCluster:
    """의미적 관계 클러스터."""

    cluster_id: str
    canonical_relation: str    # 대표 관계명
    member_relations: list[str] = field(default_factory=list)  # 클러스터 구성 관계들
    languages: list[str] = field(default_factory=list)  # 지원 언어 목록


class CrossLingualRelationMapper:
    """EKG 관계와 TREK 관계를 의미적으로 매핑한다.

    EKG는 문맥적 관계(시간·인과·논증)를, TREK은 시맨틱 관계(소속·출생지·본사)를
    다룬다. 두 분류 체계 간의 의미적 대응 관계를 정의하여 평가 가능하게 한다.
    """

    def __init__(self) -> None:
        self._clusters: dict[str, RelationCluster] = {}
        self._mappings: dict[tuple[str, str], list[CrossLingualRelationMapping]] = {}
        self._build_clusters()
        self._build_mappings()

    # ---- 관계 클러스터 구축 ----

    def _build_clusters(self) -> None:
        """의미적 관계 클러스터를 구축한다.

        검색된 연구 (Cross-Lingual Semantic Representation of Relations)를 기반으로,
        여러 언어의 관계 표현을 의미적으로 클러스터링한다.
        """
        clusters = [
            # 소속/멤버십 관계
            RelationCluster(
                cluster_id='membership',
                canonical_relation='org:member_of',
                member_relations=[
                    'org:member_of', 'org:members', 'per:employee_of',
                    'member_of', 'member-of', '소속', '구성원', '직원',
                ],
                languages=['ko', 'en'],
            ),
            # 설립/창립 관계
            RelationCluster(
                cluster_id='founded',
                canonical_relation='org:founded_by',
                member_relations=[
                    'org:founded_by', 'per:founder', 'founded_by',
                    'founder', '설립', '창립', '창업',
                ],
                languages=['ko', 'en'],
            ),
            # 소재지/본사 관계
            RelationCluster(
                cluster_id='headquarters',
                canonical_relation='org:place_of_headquarters',
                member_relations=[
                    'org:place_of_headquarters', 'headquarters',
                    '본사', '소재지', '위치',
                ],
                languages=['ko', 'en'],
            ),
            # 출생지/거주지 관계
            RelationCluster(
                cluster_id='birthplace',
                canonical_relation='per:place_of_birth',
                member_relations=[
                    'per:place_of_birth', 'per:place_of_residence',
                    'birthplace', '출생지', '거주지',
                ],
                languages=['ko', 'en'],
            ),
            # 제품/산출물 관계
            RelationCluster(
                cluster_id='product',
                canonical_relation='org:product',
                member_relations=[
                    'org:product', 'product', '제품', '상품',
                ],
                languages=['ko,en'],
            ),
            # 시간 관계 (EKG 전용)
            RelationCluster(
                cluster_id='temporal',
                canonical_relation='temporal',
                member_relations=[
                    'temporal', 'before', 'after', 'during',
                    '시간', '이전', '이후', '동안',
                ],
                languages=['ko', 'en'],
            ),
            # 인과 관계 (EKG 전용)
            RelationCluster(
                cluster_id='causal',
                canonical_relation='causal',
                member_relations=[
                    'causal', 'cause', 'effect', 'because',
                    '원인', '결과', '때문에',
                ],
                languages=['ko', 'en'],
            ),
            # 논증 관계 (EKG 전용)
            RelationCluster(
                cluster_id='argument',
                canonical_relation='argument',
                member_relations=[
                    'argument', 'relate', 'connect', 'associate',
                    '연관', '연결', '관련',
                ],
                languages=['ko', 'en'],
            ),
        ]

        for cluster in clusters:
            self._clusters[cluster.cluster_id] = cluster

    # ---- 매핑 테이블 구축 ----

    def _build_mappings(self) -> None:
        """EKG-TREK 간 매핑 테이블을 구축한다."""
        # EKG 관계 → TREK 관계 매핑 (의미적 유사도 포함)
        ekg_to_trek = [
            ('temporal', 'per:place_of_birth', 0.5),
            ('temporal', 'per:place_of_residence', 0.5),
            ('temporal', 'org:place_of_headquarters', 0.4),
            ('temporal', 'org:founded', 0.3),
            ('causal', 'org:founded_by', 0.8),
            ('causal', 'org:dissolved', 0.7),
            ('causal', 'per:employee_of', 0.6),
            ('causal', 'per:founder', 0.7),
            ('argument', 'org:member_of', 0.8),
            ('argument', 'org:members', 0.8),
            ('argument', 'per:employee_of', 0.7),
            ('argument', 'org:product', 0.6),
        ]

        for ekg_type, trek_type, similarity in ekg_to_trek:
            key = ('ko', ekg_type)  # 한국어 EKG
            mapping = CrossLingualRelationMapping(
                source_language='ko',
                source_relation=ekg_type,
                target_language='en',
                target_relation=trek_type,
                semantic_similarity=similarity,
                confidence_weight=similarity,
            )
            if key not in self._mappings:
                self._mappings[key] = []
            self._mappings[key].append(mapping)

    # ---- 공개 API ----

    def map_ekg_to_trek(self, ekg_type: str, source_language: str = 'ko') -> list[CrossLingualRelationMapping]:
        """EKG 관계 유형을 TREK 관계로 매핑한다."""
        key = (source_language, ekg_type)
        mappings = self._mappings.get(key, [])
        return sorted(mappings, key=lambda m: m.confidence_weight, reverse=True)

    def find_cluster(self, relation: str) -> Optional[RelationCluster]:
        """관계가 속한 클러스터를 찾는다."""
        for cluster in self._clusters.values():
            if relation in cluster.member_relations or relation == cluster.canonical_relation:
                return cluster
        return None

    def get_canonical_relation(self, relation: str) -> str:
        """관계의 대표명(Canonical)을 반환한다."""
        cluster = self.find_cluster(relation)
        if cluster:
            return cluster.canonical_relation
        return relation

    def are_semantically_related(self, relation1: str, relation2: str) -> bool:
        """두 관계가 의미적으로 관련된지 확인한다."""
        cluster1 = self.find_cluster(relation1)
        cluster2 = self.find_cluster(relation2)
        if cluster1 and cluster2:
            return cluster1.cluster_id == cluster2.cluster_id
        return relation1 == relation2

    def get_semantic_similarity(self, relation1: str, relation2: str) -> float:
        """두 관계 간의 의미적 유사도를 반환한다 (0.0 ~ 1.0)."""
        if relation1 == relation2:
            return 1.0
        if self.are_semantically_related(relation1, relation2):
            cluster = self.find_cluster(relation1)
            if cluster:
                return 0.7  # 같은 클러스터 내 기본 유사도
        return 0.0

    def get_supported_ekg_types(self) -> list[str]:
        """지원하는 EKG 관계 유형 목록을 반환한다."""
        return sorted(set(m.source_relation for mappings in self._mappings.values() for m in mappings))

    def get_supported_trek_types(self) -> list[str]:
        """지원하는 TREK 관계 라벨 목록을 반환한다."""
        return sorted(set(m.target_relation for mappings in self._mappings.values() for m in mappings))


# 전역 인스턴스 (싱글톤)
_mapper: Optional[CrossLingualRelationMapper] = None
_mapper_lock = __import__("threading").Lock()


def get_cross_lingual_relation_mapper() -> CrossLingualRelationMapper:
    """전역 CrossLingualRelationMapper 인스턴스를 반환한다 (싱글톤)."""
    global _mapper
    with _mapper_lock:
        if _mapper is None:
            _mapper = CrossLingualRelationMapper()
        return _mapper
