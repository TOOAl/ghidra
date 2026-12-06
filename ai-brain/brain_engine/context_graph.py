#!/usr/bin/env python3
"""
상황-변수 관계 그래프 (Context Graph).

언어의 전체 맥락을 표현하는 기반 능력.
7개 상황 변수(시간, 장소, 행위자, 목적, 수단, 조건, 결과) 간의
의존성 및 일관성을 모델링하여 맥락 전체를 이해한다.

설계 원리:
- 변수 간 의존성 그래프 구성 (장소→목적, 행위자→결과, 시간→조건 등)
- 맥락 일관성 검증 (예: 장소가 '집'인데 목적이 '회의실 예약'이면 모순)
- 맥락 완전도 계산 (부분 점수 기반)
- 환각 탐지 지원 (맥락과 모순되는 추출값 표시)

순수 Python 구현, 외부 라이브러리 미사용, CPU 전용.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional


# ---------------------------------------------------------------------------
# 변수 간 의존성 규칙 (언어 평가 기관 기준 반영)
# ---------------------------------------------------------------------------

# (선행 변수, 후행 변수, 허용 관계, 설명)
CONTEXT_DEPENDENCY_RULES: list[tuple[str, str, str, str]] = [
    ('시간', '목적', 'temporal', '시간에 따른 목적 타당성 (예: 밤에 수면 목적)'),
    ('장소', '목적', 'spatial', '장소에 따른 목적 타당성 (예: 도서관에서 독서 목적)'),
    ('행위자', '목적', 'agentive', '행위자에 따른 목적 타당성'),
    ('행위자', '결과', 'causal', '행위자에 따른 결과 타당성'),
    ('수단', '목적', 'instrumental', '수단에 따른 목적 타당성 (예: 버스로 이동 목적)'),
    ('조건', '결과', 'conditional', '조건에 따른 결과 타당성'),
    ('목적', '결과', 'teleological', '목적에 따른 결과 타당성'),
]

# 모순 패턴 (맥락과 모순되는 변수 조합)
# (선행 값, 후행 값, 관계 타입, 설명)
CONTEXT_CONTRADICTIONS: list[tuple[str, str, str, str]] = [
    # 장소-목적 모순 (spatial)
    ('집', '회의실 예약', 'spatial', '집에서 회의실 예약 목적은 모순'),
    ('도서관', '수면', 'spatial', '도서관에서 수면 목적은 모순'),
    ('회의실', '수면', 'spatial', '회의실에서 수면 목적은 모순'),
    ('화장실', '식사', 'spatial', '화장실에서 식사 목적은 모순'),
    ('침대', '운동', 'spatial', '침대에서 운동 목적은 모순'),
    # 시간-목적 모순 (temporal)
    ('밤', '회의', 'temporal', '밤에 회의 목적은 의심스러움'),
    ('새벽', '운동', 'temporal', '새벽에 운동 목적은 의심스러움'),
    ('점심', '수면', 'temporal', '점심에 수면 목적은 의심스러움'),
    # 행위자-목적 모순 (agentive)
    ('어린이', '음주', 'agentive', '어린이의 음주 목적은 모순'),
    ('강아지', '운전', 'agentive', '강아지의 운전 목적은 모순'),
    # 수단-목적 모순 (instrumental)
    ('도보', '해외여행', 'instrumental', '도보로 해외여행 목적은 모순'),
    ('자전거', '장거리운송', 'instrumental', '자전거로 장거리운송 목적은 모순'),
    # 조건-결과 모순 (conditional)
    ('비', '야외운동', 'conditional', '비 오는 날 야외운동 결과는 모순'),
    # 목적-결과 모순 (teleological)
    ('수면', '활동', 'teleological', '수면 목적으로 활동 결과는 모순'),
]


@dataclass
class ContextEdge:
    """변수 간 관계 에지."""
    source_var: str
    source_value: str
    target_var: str
    target_value: str
    relation: str
    weight: float  # 0.0 ~ 1.0
    consistent: bool


@dataclass
class ContextGraph:
    """상황-변수 관계 그래프.

    전체 맥락을 표현하는 핵심 자료구조.
    노드: 상황 변수 값, 에지: 변수 간 의존성 관계.
    """

    nodes: dict[str, list[str]] = field(default_factory=dict)  # {변수명: [값1, 값2, ...]}
    edges: list[ContextEdge] = field(default_factory=list)
    consistency_score: float = 1.0  # 0.0 ~ 1.0
    completeness_score: float = 0.0  # 0.0 ~ 1.0

    def add_node(self, var_type: str, value: str) -> None:
        """변수 값 노드를 추가한다."""
        if var_type not in self.nodes:
            self.nodes[var_type] = []
        if value not in self.nodes[var_type]:
            self.nodes[var_type].append(value)

    def add_edge(
        self,
        source_var: str,
        source_value: str,
        target_var: str,
        target_value: str,
        relation: str,
        weight: float = 1.0,
        consistent: bool = True,
    ) -> None:
        """변수 간 관계 에지를 추가한다."""
        edge = ContextEdge(
            source_var=source_var,
            source_value=source_value,
            target_var=target_var,
            target_value=target_value,
            relation=relation,
            weight=weight,
            consistent=consistent,
        )
        self.edges.append(edge)

    def compute_consistency(self) -> float:
        """맥락 일관성 점수를 계산한다 (0.0 ~ 1.0).

        모순 패턴과 일치하는 에지가 있으면 일관성 점수가 하락한다.
        """
        if not self.edges:
            return 1.0

        contradiction_count = 0
        for edge in self.edges:
            for c_source, c_target, c_type, c_desc in CONTEXT_CONTRADICTIONS:
                if (
                    edge.source_value == c_source
                    and edge.target_value == c_target
                    and edge.relation == c_type
                ):
                    contradiction_count += 1
                    break

        if not self.edges:
            self.consistency_score = 1.0
        else:
            self.consistency_score = max(
                0.0, 1.0 - (contradiction_count / len(self.edges))
            )

        return self.consistency_score

    def compute_completeness(
        self,
        variable_weights: Optional[dict[str, float]] = None,
    ) -> float:
        """맥락 완전도 점수를 계산한다 (0.0 ~ 1.0).

        각 변수 유형의 존재 여부를 가중 평균으로 계산한다.
        """
        if variable_weights is None:
            variable_weights = {
                '시간': 1.0,
                '장소': 1.0,
                '행위자': 1.0,
                '목적': 1.2,
                '수단': 0.8,
                '조건': 0.9,
                '결과': 1.2,
            }

        total_weight = sum(variable_weights.values())
        if total_weight == 0:
            self.completeness_score = 0.0
            return 0.0

        present_weight = 0.0
        for var_type, weight in variable_weights.items():
            if var_type in self.nodes and self.nodes[var_type]:
                present_weight += weight

        self.completeness_score = present_weight / total_weight
        return self.completeness_score

    def compute_context_score(self) -> float:
        """종합 맥락 점수를 계산한다.

        완전도와 일관성을 결합하여 전체 맥락 이해도를 측정한다.
        """
        self.compute_consistency()
        self.compute_completeness()
        # 완전도에 일관성을 가중 적용
        return self.completeness_score * (0.7 + 0.3 * self.consistency_score)

    def to_dict(self) -> dict:
        """그래프를 딕셔너리로 변환한다."""
        return {
            'nodes': self.nodes,
            'edges': [
                {
                    'source_var': e.source_var,
                    'source_value': e.source_value,
                    'target_var': e.target_var,
                    'target_value': e.target_value,
                    'relation': e.relation,
                    'weight': e.weight,
                    'consistent': e.consistent,
                }
                for e in self.edges
            ],
            'consistency_score': self.consistency_score,
            'completeness_score': self.completeness_score,
        }


def _is_context_contradiction(
    source_var: str,
    source_value: str,
    target_var: str,
    target_value: str,
    relation: str,
) -> bool:
    """변수 값 조합이 모순 패턴과 일치하는지 확인한다."""
    for c_source, c_target, c_type, _c_desc in CONTEXT_CONTRADICTIONS:
        if (
            source_value == c_source
            and target_value == c_target
            and relation == c_type
        ):
            return True
    return False


def _add_context_edge(
    graph: ContextGraph,
    source_var: str,
    source_value: str,
    target_var: str,
    target_value: str,
    relation: str,
    weight: float = 1.0,
) -> None:
    """모순 검증을 적용하여 컨텍스트 그래프 에지를 추가한다."""
    consistent = not _is_context_contradiction(
        source_var, source_value, target_var, target_value, relation
    )
    graph.add_edge(
        source_var, source_value, target_var, target_value,
        relation, weight=weight, consistent=consistent,
    )


def build_context_graph(
    binding,
    language: str = 'ko',
    variable_weights: Optional[dict[str, float]] = None,
) -> ContextGraph:
    """SituationBinding에서 ContextGraph를 구성한다.

    추출된 상황 변수들 간 관계를 모델링하여 전체 맥락을 표현한다.
    """
    graph = ContextGraph()

    # 노드 추가 (모든 변수 값)
    var_mapping = {
        '시간': getattr(binding, '시간', []),
        '장소': getattr(binding, '장소', []),
        '행위자': getattr(binding, '행위자', []),
        '목적': getattr(binding, '목적', []),
        '수단': getattr(binding, '수단', []),
        '조건': getattr(binding, '조건', []),
        '결과': getattr(binding, '결과', []),
    }

    for var_type, values in var_mapping.items():
        for v in values:
            graph.add_node(var_type, v)

    # 에지 추가 (변수 간 의존성) - 모순 검증 적용
    # 장소 → 목적
    for place in var_mapping['장소']:
        for purpose in var_mapping['목적']:
            _add_context_edge(graph, '장소', place, '목적', purpose, 'spatial', weight=1.0)

    # 행위자 → 목적
    for agent in var_mapping['행위자']:
        for purpose in var_mapping['목적']:
            _add_context_edge(graph, '행위자', agent, '목적', purpose, 'agentive', weight=1.0)

    # 행위자 → 결과
    for agent in var_mapping['행위자']:
        for result in var_mapping['결과']:
            _add_context_edge(graph, '행위자', agent, '결과', result, 'causal', weight=1.0)

    # 시간 → 목적
    for time_val in var_mapping['시간']:
        for purpose in var_mapping['목적']:
            _add_context_edge(graph, '시간', time_val, '목적', purpose, 'temporal', weight=1.0)

    # 목적 → 결과
    for purpose in var_mapping['목적']:
        for result in var_mapping['결과']:
            _add_context_edge(graph, '목적', purpose, '결과', result, 'teleological', weight=1.0)

    # 점수 계산
    graph.compute_consistency()
    graph.compute_completeness(variable_weights)

    return graph


if __name__ == '__main__':
    # 간단한 데모
    class MockBinding:
        시간 = ['오후']
        장소 = ['도서관']
        행위자 = ['민수']
        목적 = ['독서']
        수단 = ['도보']
        조건 = []
        결과 = ['지식 습득']

    graph = build_context_graph(MockBinding(), language='ko')
    print(f"일관성 점수: {graph.consistency_score:.3f}")
    print(f"완전도 점수: {graph.completeness_score:.3f}")
    print(f"종합 맥락 점수: {graph.compute_context_score():.3f}")
    print(f"노드: {graph.nodes}")
    print(f"에지 수: {len(graph.edges)}")
