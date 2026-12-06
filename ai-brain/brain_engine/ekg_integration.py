#!/usr/bin/env python3
"""
EKG (Event Knowledge Graph) 연동 모듈.

문서 간 인과 관계, 시간 관계를 그래프로 표현하여
전체 맥락 표현 능력을 강화한다.

순수 Python 구현, 외부 라이브러리 미사용, CPU 전용.

참고:
- 사건 그래프(Event Graph): 문서 내 사건을 노드로, 인과/시간 관계를 에지로 표현
- 전체 맥락: 개별 문서의 맥락을 그래프로 연결하여 문서 간 연관성 포착
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional


@dataclass
class EKGNode:
    """EKG 노드: 사건 또는 개체."""

    node_id: str
    text: str
    node_type: str  # 'event', 'entity', 'concept'
    confidence: float = 1.0
    metadata: dict = field(default_factory=dict)


@dataclass
class EKGEdge:
    """EKG 에지: 노드 간 관계."""

    source_id: str
    target_id: str
    relation_type: str  # 'causal', 'temporal', 'associative', 'contradicts'
    weight: float = 1.0
    confidence: float = 1.0
    metadata: dict = field(default_factory=dict)


class EKGIntegration:
    """
    이벤트 지식 그래프(EKG) 연동기.

    문서 간 인과 관계, 시간 관계를 추적하여 전체 맥락 표현을 강화한다.
    비감독 평가 인프라와 연동하여, 개별 문서의 사실성을 그래프 전체 맥락에서
    검증한다.
    """

    def __init__(self) -> None:
        self.nodes: dict[str, EKGNode] = {}
        self.edges: list[EKGEdge] = []
        self._node_counter: int = 0
        # 에지 인덱스: (source_id, target_id) -> EKGEdge (O(1) 조회용)
        self._edge_index: dict[tuple[str, str], EKGEdge] = {}
        # 인접 리스트: node_id -> [(neighbor_id, relation_type, confidence, weight), ...]
        self._adjacency_index: dict[str, list[tuple[str, str, float, float]]] = {}
        self._index_dirty: bool = True  # 인덱스 재구축 필요 플래그

    def add_node(
        self,
        text: str,
        node_type: str = 'event',
        confidence: float = 1.0,
        metadata: dict | None = None,
    ) -> str:
        """노드를 추가한다.

        Args:
            text: 노드 텍스트
            node_type: 노드 유형 ('event', 'entity', 'concept')
            confidence: 신뢰도 (0.0~1.0)
            metadata: 추가 메타데이터

        Returns:
            str: 생성된 노드 ID
        """
        self._node_counter += 1
        node_id = f"node_{self._node_counter}"
        self.nodes[node_id] = EKGNode(
            node_id=node_id,
            text=text,
            node_type=node_type,
            confidence=max(0.0, min(1.0, confidence)),
            metadata=metadata or {},
        )
        return node_id

    def add_edge(
        self,
        source_id: str,
        target_id: str,
        relation_type: str = 'associative',
        weight: float = 1.0,
        confidence: float = 1.0,
        metadata: dict | None = None,
    ) -> bool:
        """에지를 추가한다.

        Args:
            source_id: 출발 노드 ID
            target_id: 도착 노드 ID
            relation_type: 관계 유형 ('causal', 'temporal', 'associative', 'contradicts')
            weight: 가중치 (0.0~1.0)
            confidence: 신뢰도 (0.0~1.0)
            metadata: 추가 메타데이터

        Returns:
            bool: 추가 성공 여부
        """
        if source_id not in self.nodes or target_id not in self.nodes:
            return False

        self.edges.append(
            EKGEdge(
                source_id=source_id,
                target_id=target_id,
                relation_type=relation_type,
                weight=max(0.0, min(1.0, weight)),
                confidence=max(0.0, min(1.0, confidence)),
                metadata=metadata or {},
            )
        )
        self._index_dirty = True
        return True

    def _rebuild_index(self) -> None:
        """에지 인덱스와 인접 리스트를 재구축한다.

        O(1) 에지 조회를 위해 (source, target) 키로 에지를 인덱싱하고,
        BFS/경로 탐색 효율을 위해 인접 리스트를 구성한다.
        """
        self._edge_index.clear()
        self._adjacency_index.clear()

        for edge in self.edges:
            # 방향성 에지 인덱스 (양방향 조회 지원)
            key = (edge.source_id, edge.target_id)
            self._edge_index[key] = edge

            # 인접 리스트 (무방향으로 간선 정보 저장)
            if edge.source_id not in self._adjacency_index:
                self._adjacency_index[edge.source_id] = []
            if edge.target_id not in self._adjacency_index:
                self._adjacency_index[edge.target_id] = []

            self._adjacency_index[edge.source_id].append(
                (edge.target_id, edge.relation_type, edge.confidence, edge.weight)
            )
            self._adjacency_index[edge.target_id].append(
                (edge.source_id, edge.relation_type, edge.confidence, edge.weight)
            )

        self._index_dirty = False

    def _get_edge(self, src: str, tgt: str) -> EKGEdge | None:
        """두 노드 간 에지를 O(1)로 조회한다."""
        if self._index_dirty:
            self._rebuild_index()
        # 방향성 고려: (src, tgt) 또는 (tgt, src)
        edge = self._edge_index.get((src, tgt))
        if edge is None:
            edge = self._edge_index.get((tgt, src))
        return edge

    def _get_adjacency(self, node_id: str) -> list[tuple[str, str, float, float]]:
        """노드의 인접 정보를 O(1)로 조회한다."""
        if self._index_dirty:
            self._rebuild_index()
        return self._adjacency_index.get(node_id, [])

    def get_context_coherence(self, node_ids: list[str]) -> float:
        """
        주어진 노드들의 맥락 일관성을 계산한다.

        인과 관계, 시간 관계 등이 잘 연결되어 있을수록 높음.

        Args:
            node_ids: 노드 ID 목록

        Returns:
            float: 맥락 일관성 (0.0~1.0)
        """
        if not node_ids:
            return 0.0

        # 노드 간 에지 수 계산
        edge_count = 0
        total_pairs = 0
        for i, src in enumerate(node_ids):
            for tgt in node_ids[i + 1 :]:
                total_pairs += 1
                for edge in self.edges:
                    if {edge.source_id, edge.target_id} == {src, tgt}:
                        edge_count += 1
                        break

        if total_pairs == 0:
            return 1.0  # 단일 노드는 일관성 1.0

        return edge_count / total_pairs

    def detect_contradiction(self, node_ids: list[str]) -> list[dict]:
        """
        주어진 노드들 간 모순 관계를 탐지한다.

        Args:
            node_ids: 노드 ID 목록

        Returns:
            list[dict]: 모순 관계 목록 [{'source': str, 'target': str, 'confidence': float}]
        """
        contradictions: list[dict] = []
        for edge in self.edges:
            if edge.relation_type == 'contradicts' and edge.source_id in node_ids and edge.target_id in node_ids:
                contradictions.append(
                    {
                        'source': edge.source_id,
                        'target': edge.target_id,
                        'confidence': edge.confidence,
                        'source_text': self.nodes[edge.source_id].text,
                        'target_text': self.nodes[edge.target_id].text,
                    }
                )
        return contradictions

    def get_stats(self) -> dict:
        """EKG 통계를 반환한다."""
        relation_counts: dict[str, int] = {}
        for edge in self.edges:
            relation_counts[edge.relation_type] = relation_counts.get(edge.relation_type, 0) + 1

        return {
            'num_nodes': len(self.nodes),
            'num_edges': len(self.edges),
            'relation_counts': relation_counts,
            'node_types': {
                t: sum(1 for n in self.nodes.values() if n.node_type == t)
                for t in set(n.node_type for n in self.nodes.values())
            },
        }

    # ------------------------------------------------------------------
    # 맥락 일관성 강화 (Phase 2)
    # ------------------------------------------------------------------

    def get_context_coherence_enhanced(
        self, node_ids: list[str], confidence_weight: float = 0.7
    ) -> float:
        """
        강화된 맥락 일관성 계산.

        단순한 엣지 밀도가 아닌, 가중 평균 신뢰도와 관계 유형을 고려한다.
        인과 관계 > 시간 관계 > 연관 관계 > 모순 관계 순으로 가중치를 둔다.

        Args:
            node_ids: 노드 ID 목록
            confidence_weight: 신뢰도 반영 비율 (0.0~1.0)

        Returns:
            float: 맥락 일관성 (0.0~1.0, 높을수록 일관됨)
        """
        if not node_ids:
            return 0.0
        if len(node_ids) == 1:
            return self.nodes[node_ids[0]].confidence if node_ids[0] in self.nodes else 0.0

        # 관계 유형별 가중치
        relation_weights = {
            'causal': 1.0,
            'temporal': 0.8,
            'associative': 0.6,
            'contradicts': -1.0,  # 모순은 일관성을 감소시킴
        }

        total_weight = 0.0
        weighted_sum = 0.0
        node_confidence_sum = 0.0
        valid_nodes = 0

        for nid in node_ids:
            if nid in self.nodes:
                node_confidence_sum += self.nodes[nid].confidence
                valid_nodes += 1

        if valid_nodes == 0:
            return 0.0

        # 노드 신뢰도 평균 (기본 점수)
        avg_node_confidence = node_confidence_sum / valid_nodes

        # 노드 간 관계 평가 (O(1) 에지 조회를 위한 인덱스 사용)
        for i, src in enumerate(node_ids):
            for tgt in node_ids[i + 1 :]:
                # 직접 에지 찾기 (인덱스 기반 O(1) 조회)
                edge = self._get_edge(src, tgt)
                if edge is not None:
                    rw = relation_weights.get(edge.relation_type, 0.5)
                    edge_conf = edge.confidence
                    weighted_sum += rw * edge_conf
                    total_weight += abs(rw)
                else:
                    # 직접 에지가 없으면 간접 경로 확인 (2홉)
                    indirect_conf = self._get_indirect_confidence(src, tgt)
                    if indirect_conf > 0:
                        weighted_sum += indirect_conf * 0.5  # 간접 관계는 가중치 0.5
                        total_weight += 0.5

        if total_weight == 0:
            # 관계가 없으면 노드 신뢰도만 반환
            return round(avg_node_confidence, 4)

        # 관계 기반 일관성 + 노드 신뢰도 결합
        relation_coherence = weighted_sum / total_weight if total_weight > 0 else 0.0
        # 관계 점수를 0~1로 정규화 (contradicts가 -1이므로)
        relation_coherence = (relation_coherence + 1.0) / 2.0

        # 최종: 가중 평균
        final = (
            confidence_weight * relation_coherence
            + (1.0 - confidence_weight) * avg_node_confidence
        )
        return round(max(0.0, min(1.0, final)), 4)

    def _get_indirect_confidence(
        self, src: str, tgt: str, max_hops: int = 2
    ) -> float:
        """
        두 노드 간 간접 경로의 신뢰도를 계산한다.

        BFS 기반으로 max_hops 이내의 경로를 탐색하고,
        경로 상의 에지 신뢰도와 관계 가중치를 곱한다.

        Args:
            src: 출발 노드 ID
            tgt: 도착 노드 ID
            max_hops: 최대 이동 횟수

        Returns:
            float: 간접 경로 신뢰도 (0.0~1.0, 경로가 없으면 0.0)
        """
        if src not in self.nodes or tgt not in self.nodes:
            return 0.0

        # BFS (인덱스 기반 인접 리스트 사용, O(1) 조회)
        from collections import deque

        visited: set[str] = {src}
        queue: deque[tuple[str, float, int]] = deque()
        queue.append((src, 1.0, 0))

        best_confidence = 0.0

        while queue:
            current, path_conf, hops = queue.popleft()

            if current == tgt and hops > 0:
                best_confidence = max(best_confidence, path_conf)
                continue

            if hops >= max_hops:
                continue

            for neighbor, rel_type, edge_conf, _weight in self._get_adjacency(current):
                if neighbor in visited:
                    continue
                # 관계 유형별 감쇠
                rel_weight = {
                    'causal': 0.9,
                    'temporal': 0.8,
                    'associative': 0.7,
                    'contradicts': 0.5,
                }.get(rel_type, 0.6)
                new_conf = path_conf * edge_conf * rel_weight
                visited.add(neighbor)
                queue.append((neighbor, new_conf, hops + 1))

        return best_confidence

    def propagate_confidence(
        self, source_node_id: str, delta: float, decay: float = 0.5
    ) -> dict[str, float]:
        """
        신뢰도 변화를 그래프 전체로 전파한다.

        베이지안 방식의 신뢰도 전파:
        - 소스 노드의 신뢰도가 변하면 연결된 노드에도 영향
        - 거리가 멀수록 영향이 감소 (decay 계수)
        - 모순 관계는 반대 방향으로 영향 (부정적 전파)

        Args:
            source_node_id: 신뢰도 변화가 시작된 노드 ID
            delta: 신뢰도 변화량 (-1.0~1.0)
            decay: 전파 감쇠율 (0.0~1.0, 높을수록 멀리까지 전파)

        Returns:
            dict[str, float]: {노드 ID: 전파된 신뢰도 변화량}
        """
        if source_node_id not in self.nodes:
            return {}

        changes: dict[str, float] = {}
        visited: set[str] = {source_node_id}

        from collections import deque

        queue: deque[tuple[str, float, int]] = deque()
        queue.append((source_node_id, delta, 0))

        while queue:
            current, change, hops = queue.popleft()

            # 현재 노드에 변화 적용
            if current != source_node_id:
                old_conf = self.nodes[current].confidence
                new_conf = max(0.0, min(1.0, old_conf + change))
                self.nodes[current].confidence = new_conf
                changes[current] = new_conf - old_conf

            if hops >= 3:  # 최대 3홉까지 전파
                continue

            for neighbor, rel_type, edge_conf, _weight in self._get_adjacency(current):
                if neighbor in visited:
                    continue

                # 관계 유형별 전파 수정자
                if rel_type == 'contradicts':
                    rel_modifier = -1.0  # 모순은 반대 방향 전파
                elif rel_type == 'causal':
                    rel_modifier = 0.9
                elif rel_type == 'temporal':
                    rel_modifier = 0.8
                else:
                    rel_modifier = 0.7

                next_change = change * decay * rel_modifier * edge_conf
                visited.add(neighbor)
                queue.append((neighbor, next_change, hops + 1))

        return changes

    def infer_indirect_relations(
        self, min_confidence: float = 0.5, max_hops: int = 2
    ) -> list[dict]:
        """
        간접 관계를 추론하여 새로운 에지를 추가한다.

        A→B, B→C 관계가 있으면 A→C 간접 관계를 추론한다.
        추론된 관계의 신뢰도는 경로 상의 에지 신뢰도 곱에 감쇠를 적용한다.

        Args:
            min_confidence: 추론할 최소 신뢰도 (0.0~1.0)
            max_hops: 최대 이동 횟수

        Returns:
            list[dict]: 추론된 관계 목록 [{'source', 'target', 'relation_type', 'confidence'}]
        """
        inferred: list[dict] = []

        # 기존 에지 집합 (중복 방지)
        existing_edges: set[tuple[str, str]] = set()
        for edge in self.edges:
            existing_edges.add((edge.source_id, edge.target_id))

        # 모든 노드 쌍에 대해 간접 경로 탐색 (인덱스 기반 인접 리스트 사용)
        for src in self.nodes:
            # BFS로 max_hops 이내 도달 가능한 노드 찾기
            from collections import deque

            visited: set[str] = {src}
            queue: deque[tuple[str, float, int, str]] = deque()
            queue.append((src, 1.0, 0, ''))

            while queue:
                current, path_conf, hops, path_rel = queue.popleft()

                if current != src and hops > 0:
                    # 기존 에지가 없고, 신뢰도가 임계값 이상이면 추론
                    if (src, current) not in existing_edges and path_conf >= min_confidence:
                        # 경로 상의 주요 관계 유형 결정
                        rel_type = path_rel if path_rel else 'associative'
                        inferred.append(
                            {
                                'source': src,
                                'target': current,
                                'relation_type': rel_type,
                                'confidence': round(path_conf, 4),
                                'hops': hops,
                            }
                        )
                        existing_edges.add((src, current))

                if hops >= max_hops:
                    continue

                for neighbor, rel_type, edge_conf, _weight in self._get_adjacency(current):
                    if neighbor in visited:
                        continue
                    # 관계 유형 결정 (첫 번째 관계 우선)
                    new_path_rel = path_rel if path_rel else rel_type
                    # 신뢰도 곱에 감쇠 적용
                    new_conf = path_conf * edge_conf * 0.85
                    visited.add(neighbor)
                    queue.append((neighbor, new_conf, hops + 1, new_path_rel))

        return inferred

    def get_graph_consistency(self) -> float:
        """
        전체 그래프의 일관성 점수를 계산한다.

        모순 관계의 비율과 신뢰도 가중 평균을 기반으로 한다.
        모순이 많을수록 전체 일관성이 하락한다.

        Returns:
            float: 그래프 전체 일관성 (0.0~1.0)
        """
        if not self.edges:
            return 1.0

        total_conf = 0.0
        contradiction_weight = 0.0
        total_weight = 0.0

        for edge in self.edges:
            total_weight += edge.confidence
            total_conf += edge.confidence
            if edge.relation_type == 'contradicts':
                contradiction_weight += edge.confidence

        if total_weight == 0:
            return 1.0

        # 평균 신뢰도
        avg_confidence = total_conf / len(self.edges)
        # 모순 비율
        contradiction_ratio = contradiction_weight / total_weight

        # 일관성 = 평균 신뢰도 × (1 - 모순 비율)
        consistency = avg_confidence * (1.0 - contradiction_ratio)
        return round(max(0.0, min(1.0, consistency)), 4)

    def find_multi_hop_paths(
        self, source_id: str, target_id: str, max_hops: int = 3
    ) -> list[dict]:
        """
        두 노드 간 모든 다홉 경로를 찾는다.

        Args:
            source_id: 출발 노드 ID
            target_id: 도착 노드 ID
            max_hops: 최대 이동 횟수

        Returns:
            list[dict]: 경로 목록 [{'nodes': [str], 'edges': [str], 'confidence': float, 'hops': int}]
        """
        if source_id not in self.nodes or target_id not in self.nodes:
            return []

        from collections import deque

        paths: list[dict] = []
        queue: deque[tuple[str, list[str], list[str], float, int]] = deque()
        queue.append((source_id, [source_id], [], 1.0, 0))

        while queue:
            current, node_path, edge_path, path_conf, hops = queue.popleft()

            if current == target_id and hops > 0:
                paths.append(
                    {
                        'nodes': list(node_path),
                        'edges': list(edge_path),
                        'confidence': round(path_conf, 4),
                        'hops': hops,
                    }
                )
                continue

            if hops >= max_hops:
                continue

            for neighbor, rel_type, edge_conf, _weight in self._get_adjacency(current):
                if neighbor in node_path:
                    continue

                # 관계 유형별 신뢰도 가중치
                rel_weight = {
                    'causal': 0.9,
                    'temporal': 0.8,
                    'associative': 0.7,
                    'contradicts': 0.5,
                }.get(rel_type, 0.6)

                new_conf = path_conf * edge_conf * rel_weight
                queue.append(
                    (
                        neighbor,
                        node_path + [neighbor],
                        edge_path + [f"{current}->{neighbor}"],
                        new_conf,
                        hops + 1,
                    )
                )

        # 신뢰도 순으로 정렬
        paths.sort(key=lambda p: p['confidence'], reverse=True)
        return paths


# 전역 EKG 인스턴스 (싱글톤)
_ekg: Optional[EKGIntegration] = None


def get_ekg() -> EKGIntegration:
    """전역 EKG 인스턴스를 반환한다 (싱글톤)."""
    global _ekg
    if _ekg is None:
        _ekg = EKGIntegration()
    return _ekg
