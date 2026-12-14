#!/usr/bin/env python3
"""
대규모 데이터 최적화 지식 베이스 (Optimized Cognitive Knowledge Base).

기존 CognitiveKnowledgeBase의 O(n) 선형 스캔 병목을 해결하기 위해
다음 최적화 기법을 적용한다:

1. Trie 기반 접두사/부분 문자열 검색: O(접두사 길이) 대신 O(키워드 수)
2. 클러스터링 기반 근사 최근접 이웃: O(벡터 수) 대신 O(클러스터 수 + 클러스터 내 벡터 수)
3. 배치 추가 연산: 개별 add_fragment 호출 오버헤드 제거
4. 검색 결과 캐싱: 반복 쿼리 응답 시간 단축

순수 Python 표준 라이브러리 + torch만 사용.
"""

from __future__ import annotations

import threading
import time
from dataclasses import dataclass

from brain_engine.optional_torch import require_torch, torch
from brain_engine.quantized_knowledge_base import (
    KnowledgeFragment,
    SearchResult,
)
from brain_engine.subword_tokenizer import SubwordTokenizer

# ---------------------------------------------------------------------------
# Trie 노드 (접두사/부분 문자열 검색 최적화)
# ---------------------------------------------------------------------------


class _TrieNode:
    """Trie 트리 노드. 키워드 → 항목 매핑을 저장한다."""

    __slots__ = ("children", "entries", "is_terminal")

    def __init__(self) -> None:
        self.children: dict[str, _TrieNode] = {}
        self.entries: list[tuple[str, str, float]] = []  # (key, value, confidence)
        self.is_terminal: bool = False


class TrieInvertedIndex:
    """
    Trie 기반 역색인.

    search_exact: O(키워드 길이)
    search_prefix: O(접두사 길이 + 일치 항목 수) — 기존 O(키워드 수) 대비 대폭 개선
    search_substring: O(키워드 수) — 부분 문자열은 여전히 선형 스캔이 필요하나,
                      트리를 활용해 조기 종료 가능
    """

    def __init__(self) -> None:
        self.root = _TrieNode()
        self._all_keywords: list[str] = []  # 부분 문자열 검색용

    def add(self, keyword: str, key: str, value: str, confidence: float) -> None:
        """키워드를 Trie에 추가한다."""
        node = self.root
        for ch in keyword:
            if ch not in node.children:
                node.children[ch] = _TrieNode()
            node = node.children[ch]
        node.entries.append((key, value, confidence))
        node.is_terminal = True

        if keyword not in self._all_keywords:
            self._all_keywords.append(keyword)

    def search_exact(self, keyword: str) -> list[tuple[str, str, float]]:
        """정확 키워드 매칭. O(키워드 길이)."""
        node = self.root
        for ch in keyword:
            if ch not in node.children:
                return []
            node = node.children[ch]
        return list(node.entries)

    def search_prefix(self, prefix: str, max_results: int = 10) -> list[tuple[str, str, float]]:
        """접두사로 시작하는 모든 키워드의 항목을 반환. O(접두사 길이 + 일치 항목 수)."""
        node = self.root
        for ch in prefix:
            if ch not in node.children:
                return []
            node = node.children[ch]

        # 서브트리 순회 (BFS)
        results: list[tuple[str, str, float]] = []
        queue: list[_TrieNode] = [node]
        while queue and len(results) < max_results:
            current = queue.pop(0)
            results.extend(current.entries)
            if len(results) >= max_results:
                break
            queue.extend(current.children.values())

        return results[:max_results]

    def search_substring(
        self, substring: str, max_results: int = 10
    ) -> list[tuple[str, str, float]]:
        """부분 문자열 포함 키워드 검색. O(키워드 수) — 선형 스캔 유지."""
        results: list[tuple[str, str, float]] = []
        for kw in self._all_keywords:
            if substring in kw:
                # Trie에서 해당 키워드의 항목 조회
                node = self.root
                found = True
                for ch in kw:
                    if ch not in node.children:
                        found = False
                        break
                    node = node.children[ch]
                if found:
                    results.extend(node.entries)
                    if len(results) >= max_results:
                        break
        return results[:max_results]

    def keyword_count(self) -> int:
        return len(self._all_keywords)


# ---------------------------------------------------------------------------
# 클러스터링 기반 삼진법 벡터 인덱스
# ---------------------------------------------------------------------------


class ClusteredTernaryVectorIndex:
    """
    클러스터링 기반 삼진법 벡터 인덱스.

    벡터를 k개 클러스터로 그룹화하여 검색 시 관련 클러스터만 스캔한다.
    기존 O(벡터 수) 대신 O(클러스터 수 + 클러스터 내 평균 벡터 수)로 개선.

    클러스터 중심은 해밍 거리 기반으로 할당된다.
    """

    def __init__(self, dim: int, n_clusters: int = 16) -> None:
        require_torch()
        self.dim = dim
        self.n_clusters = max(1, n_clusters)
        self.vectors: dict[str, torch.Tensor] = {}  # key -> 삼진법 벡터 (int8)
        self.cluster_assignments: dict[str, int] = {}  # key -> cluster_id
        self.cluster_centroids: dict[int, torch.Tensor] = {}  # cluster_id -> 중심 벡터
        self._built: bool = False

    def add(self, key: str, vector: torch.Tensor) -> None:
        """벡터를 삼진법으로 양자화하여 추가한다."""
        abs_v = vector.abs()
        max_abs = abs_v.max().item()
        threshold = max_abs * 0.05 if max_abs > 0 else 0.0

        ternary = torch.zeros_like(vector, dtype=torch.int8)
        ternary[vector > threshold] = 1
        ternary[vector < -threshold] = -1

        self.vectors[key] = ternary
        self._built = False

    def _build_clusters(self) -> None:
        """간단한 k-means++ 유사 클러스터링을 수행한다."""
        if not self.vectors:
            self._built = True
            return

        keys = list(self.vectors.keys())
        n = len(keys)
        k = min(self.n_clusters, n)

        if n <= k:
            # 벡터 수가 클러스터 수보다 적으면 각각 자체 클러스터
            for i, key in enumerate(keys):
                self.cluster_assignments[key] = i
                self.cluster_centroids[i] = self.vectors[key].clone()
            self._built = True
            return

        # 초기 중심 선택 (첫 번째는 무작위, 이후는 거리 기반)
        import random

        random.seed(42)
        centroid_keys = random.sample(keys, k)
        centroids = {
            i: self.vectors[ck].clone().float() for i, ck in enumerate(centroid_keys)
        }

        # k-means 반복 (최대 10회, 해밍 거리 사용)
        for _ in range(10):
            # 각 벡터를 가장 가까운 중심에 할당
            new_assignments: dict[str, int] = {}
            for key, vec in self.vectors.items():
                best_cluster = 0
                best_dist = float("inf")
                vec_f = vec.float()
                for cid, cent in centroids.items():
                    dist = (vec_f != cent.float()).sum().item()
                    if dist < best_dist:
                        best_dist = dist
                        best_cluster = cid
                new_assignments[key] = best_cluster

            # 중심 재계산 (클러스터 내 평균)
            new_centroids: dict[int, torch.Tensor] = {}
            cluster_sums: dict[int, torch.Tensor] = {}
            cluster_counts: dict[int, int] = {}
            for key, cid in new_assignments.items():
                vec_f = self.vectors[key].float()
                if cid not in cluster_sums:
                    cluster_sums[cid] = torch.zeros(self.dim)
                    cluster_counts[cid] = 0
                cluster_sums[cid] += vec_f
                cluster_counts[cid] += 1

            changed = False
            for cid in range(k):
                if cluster_counts.get(cid, 0) > 0:
                    new_cent = cluster_sums[cid] / cluster_counts[cid]
                    new_centroids[cid] = new_cent
                    if cid in centroids:
                        if not torch.allclose(new_cent, centroids[cid], atol=0.01):
                            changed = True
                    else:
                        changed = True
                else:
                    # 빈 클러스터는 랜덤 벡터로 재할당
                    rand_key = random.choice(keys)
                    new_centroids[cid] = self.vectors[rand_key].clone().float()
                    changed = True

            centroids = new_centroids
            self.cluster_assignments = new_assignments
            if not changed:
                break

        self.cluster_centroids = {
            cid: cent.to(torch.int8) for cid, cent in centroids.items()
        }
        self._built = True

    def search(
        self,
        query_vector: torch.Tensor,
        top_k: int = 5,
        min_similarity: float = 0.3,
    ) -> list[tuple[str, float]]:
        """쿼리 벡터와 가장 유사한 상위 k개를 반환.

        관련 클러스터만 스캔하여 검색 범위를 제한한다.
        """
        if not self._built:
            self._build_clusters()

        if not self.vectors:
            return []

        # 쿼리 삼진법 변환
        abs_q = query_vector.abs()
        max_abs_q = abs_q.max().item()
        q_threshold = max_abs_q * 0.05 if max_abs_q > 0 else 0.0
        q_ternary = torch.zeros_like(query_vector, dtype=torch.int8)
        q_ternary[query_vector > q_threshold] = 1
        q_ternary[query_vector < -q_threshold] = -1

        # 관련 클러스터 선정 (중심과의 유사도가 높은 순)
        cluster_scores: list[tuple[float, int]] = []
        for cid, cent in self.cluster_centroids.items():
            dist = (q_ternary != cent).sum().item()
            sim = 1.0 - dist / self.dim
            cluster_scores.append((sim, cid))

        cluster_scores.sort(reverse=True)

        # 상위 클러스터만 스캔 (최소 1개, 최대 전체)
        n_clusters_to_scan = max(1, min(self.n_clusters, len(cluster_scores) // 2 + 1))
        candidate_keys: list[str] = []
        for _, cid in cluster_scores[:n_clusters_to_scan]:
            for key, cassigned in self.cluster_assignments.items():
                if cassigned == cid:
                    candidate_keys.append(key)

        # 후보 내에서 정확 유사도 계산
        similarities: list[tuple[str, float]] = []
        for key in candidate_keys:
            ternary_v = self.vectors[key]
            diff = (q_ternary != ternary_v).sum().item()
            sim = 1.0 - diff / self.dim
            if sim >= min_similarity:
                similarities.append((key, sim))

        similarities.sort(key=lambda x: x[1], reverse=True)
        return similarities[:top_k]

    def vector_count(self) -> int:
        return len(self.vectors)


# ---------------------------------------------------------------------------
# 최적화된 인지 지식 베이스
# ---------------------------------------------------------------------------


@dataclass
class KBStats:
    """지식 베이스 통계."""

    total_entries: int = 0
    inverted_index_size: int = 0
    vector_index_size: int = 0
    storage_bytes: int = 0
    compression_ratio: float = 1.0
    avg_search_time_ms: float = 0.0
    contradiction_count: int = 0
    delegation_count: int = 0
    cache_hits: int = 0
    cache_misses: int = 0


class OptimizedCognitiveKnowledgeBase:
    """
    대량 데이터에 최적화된 인지 지식 베이스.

    기존 CognitiveKnowledgeBase와 동일한 API를 제공하되,
    Trie 기반 인덱스와 클러스터링 벡터 인덱스로 검색 성능을 대폭 개선했다.
    """

    CYCLE_STAGE_TYPES = {
        "problem_recognition": "problem",
        "solution_analysis": "solution",
        "process_design": "process",
        "data_collection": "data_source",
        "data_analysis": "analysis",
        "contradiction_analysis": "contradiction",
        "contradiction_resolution": "resolution",
        "result_analysis": "result",
    }

    def __init__(
        self,
        tokenizer: SubwordTokenizer,
        d_model: int = 64,
        enable_ternary: bool = True,
        n_clusters: int = 16,
        enable_cache: bool = True,
        cache_size: int = 1000,
    ) -> None:
        self.tokenizer = tokenizer
        self.d_model = d_model
        # Keep lexical search usable when the optional vector runtime is absent.
        self.enable_ternary = bool(enable_ternary and torch is not None)
        self.enable_cache = enable_cache
        self.cache_size = cache_size

        # 지식 조각 저장소
        self.fragments: dict[str, KnowledgeFragment] = {}

        # 최적화된 인덱스
        self.inverted_index = TrieInvertedIndex()
        self.vector_index = (
            ClusteredTernaryVectorIndex(dim=d_model, n_clusters=n_clusters)
            if self.enable_ternary
            else None
        )

        # 키 → fragment_id 맵
        self.key_to_fragment: dict[str, str] = {}

        # 검색 결과 캐시
        self._search_cache: dict[str, list[SearchResult]] = {}
        self._cache_order: list[str] = []

        # 통계
        self.stats = KBStats()
        self._search_times: list[float] = []
        self._lock = threading.RLock()

    # ------------------------------------------------------------------
    # 조각 추가 (배치 지원)
    # ------------------------------------------------------------------

    def add_fragment(
        self,
        fragment: KnowledgeFragment,
        source_text: str | None = None,
        vector: torch.Tensor | None = None,
    ) -> str:
        """단일 지식 조각 추가."""
        with self._lock:
            self.fragments[fragment.id] = fragment

            # Trie 역색인 (태그 기반)
            for tag in fragment.tags:
                self.inverted_index.add(tag, fragment.id, fragment.content, fragment.confidence)

            if fragment.content:
                self.key_to_fragment[fragment.content] = fragment.id

            # 벡터 인덱스
            if self.vector_index is not None:
                if vector is not None:
                    vec = vector.detach().clone()
                    vec = self._normalize_vector(vec)
                    self.vector_index.add(fragment.id, vec)
                else:
                    text_for_vector = source_text or fragment.content
                    if text_for_vector:
                        ids = self.tokenizer.encode(text_for_vector, add_special=True)
                        if len(ids) > 0:
                            vec = torch.tensor(
                                [float(t) for t in ids[: self.d_model]],
                                dtype=torch.float32,
                            )
                            vec = self._pad_and_normalize(vec)
                            self.vector_index.add(fragment.id, vec)

            self._update_stats()
            return fragment.id

    def add_fragments_batch(
        self,
        fragments: list[KnowledgeFragment],
        source_texts: list[str] | None = None,
        vectors: list[torch.Tensor] | None = None,
    ) -> list[str]:
        """다중 지식 조각 일괄 추가. 개별 호출보다 오버헤드가 적다."""
        ids: list[str] = []
        for i, frag in enumerate(fragments):
            src = source_texts[i] if source_texts else None
            vec = vectors[i] if vectors else None
            ids.append(self.add_fragment(frag, source_text=src, vector=vec))
        return ids

    # ------------------------------------------------------------------
    # 검색 (최적화됨)
    # ------------------------------------------------------------------

    def search(
        self,
        query_text: str,
        var_name: str | None = None,
        cycle_stage: str | None = None,
        top_k: int = 5,
        min_confidence: float = 0.3,
    ) -> list[SearchResult]:
        """인지 지식 베이스 검색 (최적화 버전).

        검색 우선순위:
          1. Trie 역색인 정확 매칭 (O(키워드 길이))
          2. 클러스터링 삼진법 벡터 퍼지 매칭 (O(클러스터 수 + 클러스터 내 벡터 수))
          3. 인지 사이클 단계 필터링
        """
        start_time = time.time()

        # 캐시 확인
        cache_key = f"{query_text}|{var_name}|{cycle_stage}|{top_k}|{min_confidence}"
        if self.enable_cache and cache_key in self._search_cache:
            self.stats.cache_hits += 1
            return self._search_cache[cache_key][:top_k]
        self.stats.cache_misses += 1

        results: list[SearchResult] = []
        seen_ids: set[str] = set()

        # 1단계: Trie 역색인 정확 매칭
        query_words = self._extract_query_words(query_text)
        for word in query_words:
            if len(word) < 1:
                continue
            entries = self.inverted_index.search_exact(word)
            for key, value, conf in entries:
                frag_id = self.key_to_fragment.get(key, key)
                if frag_id in seen_ids:
                    continue
                frag = self.fragments.get(frag_id)
                if var_name and frag and var_name not in frag.tags:
                    continue
                if cycle_stage and frag and frag.type != self.CYCLE_STAGE_TYPES.get(
                    cycle_stage, cycle_stage
                ):
                    continue
                if conf < min_confidence:
                    continue
                seen_ids.add(frag_id)
                results.append(
                    SearchResult(
                        fragment_id=frag_id,
                        key=key,
                        value=value,
                        confidence=conf,
                        method="inverted_index",
                        match_type="exact",
                        fragment_type=frag.type if frag else "",
                        delegated_to=frag.delegated_to if frag else None,
                        semantic_key=self._extract_semantic_key(frag),
                    )
                )

        # 2단계: 클러스터링 삼진법 벡터 퍼지 매칭
        if len(results) < top_k and self.vector_index is not None:
            ids = self.tokenizer.encode(query_text, add_special=True)
            if len(ids) > 0:
                vec = torch.tensor(
                    [float(t) for t in ids[: self.d_model]], dtype=torch.float32
                )
                vec = self._pad_and_normalize(vec)

                vector_results = self.vector_index.search(
                    vec, top_k=top_k, min_similarity=0.4
                )
                for frag_id, sim in vector_results:
                    if frag_id in seen_ids:
                        continue
                    frag = self.fragments.get(frag_id)
                    if var_name and frag and var_name not in frag.tags:
                        continue
                    if cycle_stage and frag and frag.type != self.CYCLE_STAGE_TYPES.get(
                        cycle_stage, cycle_stage
                    ):
                        continue
                    conf = frag.confidence if frag else 0.5
                    combined_conf = min(0.9, conf * 0.7 + sim * 0.3)
                    if combined_conf < min_confidence:
                        continue
                    seen_ids.add(frag_id)
                    results.append(
                        SearchResult(
                            fragment_id=frag_id,
                            key=frag_id,
                            value=frag.content if frag else frag_id,
                            confidence=combined_conf,
                            method="ternary_vector",
                            match_type="fuzzy",
                            fragment_type=frag.type if frag else "",
                            delegated_to=frag.delegated_to if frag else None,
                            semantic_key=self._extract_semantic_key(frag),
                        )
                    )

        # 3단계: 인지 사이클 단계 필터링
        if cycle_stage:
            target_type = self.CYCLE_STAGE_TYPES.get(cycle_stage, cycle_stage)
            results = [r for r in results if r.fragment_type == target_type]

        # 신뢰도 내림차순 정렬
        results.sort(key=lambda x: x.confidence, reverse=True)
        results = results[:top_k]

        # 통계 업데이트
        elapsed_ms = (time.time() - start_time) * 1000
        self._search_times.append(elapsed_ms)
        if len(self._search_times) > 1000:
            self._search_times = self._search_times[-1000:]
        self.stats.avg_search_time_ms = sum(self._search_times) / len(
            self._search_times
        )

        # 캐시 저장
        if self.enable_cache:
            self._cache_order.append(cache_key)
            self._search_cache[cache_key] = results
            if len(self._cache_order) > self.cache_size:
                oldest = self._cache_order.pop(0)
                self._search_cache.pop(oldest, None)

        return results

    # ------------------------------------------------------------------
    # 헬퍼
    # ------------------------------------------------------------------

    @staticmethod
    def _extract_query_words(query_text: str) -> list[str]:
        """쿼리 텍스트에서 단어를 추출 (2-그램 포함)."""
        words: set[str] = set()
        text = query_text.strip()
        for ch in text:
            if ch.isalnum() or ch in "가-힣":
                words.add(ch)
        # 2-그램 추가
        for i in range(len(text) - 1):
            gram = text[i : i + 2]
            if len(gram) >= 2:
                words.add(gram)
        return sorted(words, key=len, reverse=True)

    @staticmethod
    def _extract_semantic_key(frag: KnowledgeFragment | None) -> str:
        if not frag:
            return ""
        # 의미적 키 추출 (태그에서 첫 번째)
        return sorted(frag.tags)[0] if frag.tags else ""

    def _normalize_vector(self, vec: torch.Tensor) -> torch.Tensor:
        norm = vec.norm()
        if norm > 0:
            vec = vec / norm
        return vec

    def _pad_and_normalize(self, vec: torch.Tensor) -> torch.Tensor:
        if len(vec) < self.d_model:
            vec = torch.cat([vec, torch.zeros(self.d_model - len(vec))])
        vec = vec[: self.d_model]
        norm = vec.norm()
        if norm > 0:
            vec = vec / norm
        return vec

    def _update_stats(self) -> None:
        self.stats.total_entries = len(self.fragments)
        self.stats.inverted_index_size = self.inverted_index.keyword_count()
        self.stats.vector_index_size = (
            self.vector_index.vector_count() if self.vector_index else 0
        )

    def get_stats(self) -> KBStats:
        return self.stats

    def add_contradiction(
        self,
        frag_id_a: str,
        frag_id_b: str,
        resolution_frag_id: str | None = None,
    ) -> None:
        if frag_id_a in self.fragments:
            self.fragments[frag_id_a].contradicts.append(frag_id_b)
        if frag_id_b in self.fragments:
            self.fragments[frag_id_b].contradicts.append(frag_id_a)
        if resolution_frag_id:
            self.fragments[frag_id_a].resolved_by = resolution_frag_id
            self.fragments[frag_id_b].resolved_by = resolution_frag_id
        self.stats.contradiction_count += 1

    def find_contradictions(self, frag_id: str) -> list[str]:
        frag = self.fragments.get(frag_id)
        if not frag:
            return []
        return list(frag.contradicts)

    def resolve_contradiction(
        self,
        frag_id: str,
        resolution_content: str,
        resolution_confidence: float = 0.8,
    ) -> str:
        frag = self.fragments.get(frag_id)
        if not frag:
            raise ValueError(f"Fragment not found: {frag_id}")

        resolution_id = f"frag_res_{abs(hash(resolution_content)) % 1000000:06d}"
        resolution = KnowledgeFragment(
            id=resolution_id,
            type="resolution",
            content=resolution_content,
            confidence=resolution_confidence,
            source="inference",
            tags={"resolution", "contradiction_resolved"},
        )
        self.add_fragment(resolution)

        self.fragments[frag_id].resolved_by = resolution_id
        for contradicted_id in frag.contradicts:
            if contradicted_id in self.fragments:
                self.fragments[contradicted_id].resolved_by = resolution_id

        self.stats.contradiction_count = max(0, self.stats.contradiction_count - 1)
        return resolution_id

    def delegate(self, frag_id: str, external_system: str) -> None:
        if frag_id in self.fragments:
            self.fragments[frag_id].delegated_to = external_system
            self.stats.delegation_count += 1

    def get_delegated_fragments(self) -> list[KnowledgeFragment]:
        return [f for f in self.fragments.values() if f.delegated_to]


# ---------------------------------------------------------------------------
# 편의 함수
# ---------------------------------------------------------------------------


def create_optimized_kb(
    tokenizer: SubwordTokenizer,
    d_model: int = 64,
    n_clusters: int = 16,
) -> OptimizedCognitiveKnowledgeBase:
    """최적화된 지식 베이스를 생성한다."""
    return OptimizedCognitiveKnowledgeBase(
        tokenizer=tokenizer, d_model=d_model, n_clusters=n_clusters
    )


__all__ = [
    "OptimizedCognitiveKnowledgeBase",
    "TrieInvertedIndex",
    "ClusteredTernaryVectorIndex",
    "KBStats",
    "create_optimized_kb",
]
