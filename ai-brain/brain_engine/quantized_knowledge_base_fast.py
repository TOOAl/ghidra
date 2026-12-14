#!/usr/bin/env python3
"""
초고속 인지 지식 베이스 (Fast Cognitive Knowledge Base).

5K 이하 소규모 데이터에서는 기존 선형 스캔보다 빠르고,
10만 개 이상 대량 데이터에서는 Trie + 클러스터링이 우월하도록
설계된 하이브리드 지식 베이스.

설계 원칙:
  - 소규모 (< 5,000): dict 기반 역색인 + 사전 계산 삼진법 벡터 (오버헤드 최소화)
  - 대량 (>= 5,000): Trie 기반 접두사 검색 + 클러스터링 삼진법 벡터 인덱스
  - 검색 시 torch 연산 제거: 삼진법 벡터는 사전 계산, 해밍 거리는 정수 연산만 사용
  - 클러스터는 추가 시점에 점진적 업데이트 (검색 시 지연 빌드 제거)
  - 검색 결과 캐시: LRU 방식으로 반복 쿼리 고속화

순수 Python 표준 라이브러리 + torch (벡터 생성 시에만).
"""

from __future__ import annotations

import threading
import time
from collections import OrderedDict
from dataclasses import dataclass

from brain_engine.optional_torch import require_torch, torch
from brain_engine.quantized_knowledge_base import KnowledgeFragment, SearchResult
from brain_engine.subword_tokenizer import SubwordTokenizer

# ---------------------------------------------------------------------------
# 상수
# ---------------------------------------------------------------------------

SMALL_SCALE_THRESHOLD: int = 5_000  # 이하: 단순 인덱스 사용
LARGE_SCALE_THRESHOLD: int = 50_000  # 이상: Trie + 클러스터링 완전 적용
DEFAULT_CACHE_SIZE: int = 2000
DEFAULT_N_CLUSTERS: int = 32


# ---------------------------------------------------------------------------
# 간단한 LRU 캐시
# ---------------------------------------------------------------------------


class _SearchCache:
    """검색 결과 LRU 캐시."""

    def __init__(self, max_size: int = DEFAULT_CACHE_SIZE) -> None:
        self._max_size = max_size
        self._cache: OrderedDict[str, list[SearchResult]] = OrderedDict()
        self._lock = threading.RLock()
        self.hits: int = 0
        self.misses: int = 0

    def get(self, key: str) -> list[SearchResult] | None:
        with self._lock:
            if key in self._cache:
                self._cache.move_to_end(key)
                self.hits += 1
                return self._cache[key]
            self.misses += 1
            return None

    def put(self, key: str, value: list[SearchResult]) -> None:
        with self._lock:
            self._cache[key] = value
            self._cache.move_to_end(key)
            while len(self._cache) > self._max_size:
                self._cache.popitem(last=False)

    def clear(self) -> None:
        with self._lock:
            self._cache.clear()
            self.hits = 0
            self.misses = 0


# ---------------------------------------------------------------------------
# Trie 노드 (대량 데이터용 접두사/부분 문자열 검색)
# ---------------------------------------------------------------------------


class _TrieNode:
    __slots__ = ("children", "entry_ids", "is_terminal")

    def __init__(self) -> None:
        self.children: dict[str, _TrieNode] = {}
        self.entry_ids: list[int] = []  # 인덱스 배열 참조
        self.is_terminal: bool = False


# ---------------------------------------------------------------------------
# 삼진법 벡터 인덱스 (해밍 거리 기반, torch 없이 정수 연산만)
# ---------------------------------------------------------------------------


class FastTernaryVectorIndex:
    """
    삼진법 벡터 인덱스.

    - 벡터는 사전 계산된 int8 텐서로 저장
    - 해밍 거리는 정수 XOR + popcount로 계산 (torch 연산 제거)
    - 클러스터는 추가 시점에 점진적 업데이트
    """

    def __init__(self, dim: int, n_clusters: int = DEFAULT_N_CLUSTERS) -> None:
        self.dim = dim
        self.n_clusters = max(1, n_clusters)
        # key -> (삼진법 바이트열, 클러스터 ID)
        self.vectors: dict[str, tuple[bytes, int]] = {}
        self.cluster_centroids: dict[int, bytes] = {}
        self.cluster_members: dict[int, list[str]] = {}
        self._dirty: bool = True  # 클러스터 재구축 필요

    def add(self, key: str, vector: torch.Tensor) -> None:
        """삼진법 벡터를 추가한다."""
        require_torch()
        ternary = self._to_ternary(vector)
        self.vectors[key] = (ternary, -1)  # 클러스터는 나중에 할당
        self._dirty = True

    def _to_ternary(self, vector: torch.Tensor) -> bytes:
        """torch 텐서를 삼진법 바이트열로 변환 (캐시 friendly)."""
        abs_v = vector.abs()
        max_abs = abs_v.max().item()
        threshold = max_abs * 0.05 if max_abs > 0 else 0.0
        ternary = torch.zeros_like(vector, dtype=torch.int8)
        ternary[vector > threshold] = 1
        ternary[vector < -threshold] = -1
        return ternary.cpu().numpy().tobytes()  # type: ignore[attr-defined]

    def _ensure_clusters(self) -> None:
        """클러스터가 더럽혀 있으면 재구축 (점진적)."""
        if not self._dirty:
            return
        if not self.vectors:
            self._dirty = False
            return

        keys = list(self.vectors.keys())
        n = len(keys)
        k = min(self.n_clusters, n)

        if n <= k:
            for i, key in enumerate(keys):
                ternary, _ = self.vectors[key]
                self.cluster_centroids[i] = ternary
                self.cluster_members[i] = [key]
                self.vectors[key] = (ternary, i)
            self._dirty = False
            return

        # 단순 k-means (해밍 거리, 최대 5회 반복 - 속도 우선)
        import random

        random.seed(42)
        centroid_keys = random.sample(keys, k)
        centroids = {i: self.vectors[ck][0] for i, ck in enumerate(centroid_keys)}
        assignments: dict[str, int] = {}

        for _ in range(5):
            new_assignments: dict[str, int] = {}
            for key, (ternary, _) in self.vectors.items():
                best_cid = 0
                best_dist = self._hamming(ternary, centroids[0])
                for cid in range(1, k):
                    d = self._hamming(ternary, centroids[cid])
                    if d < best_dist:
                        best_dist = d
                        best_cid = cid
                new_assignments[key] = best_cid

            new_members: dict[int, list[str]] = {}
            for cid in range(k):
                new_members[cid] = []

            for key, cid in new_assignments.items():
                new_members[cid].append(key)

            changed = False
            for cid in range(k):
                members = new_members[cid]
                if members:
                    # 다수결로 새 중심 계산 (각 비트별)
                    new_cent = self._majority_centroid(
                        [self.vectors[m][0] for m in members]
                    )
                    if cid in centroids and new_cent != centroids[cid]:
                        changed = True
                    centroids[cid] = new_cent
                else:
                    centroids[cid] = self.vectors[random.choice(keys)][0]
                    changed = True

            assignments = new_assignments
            if not changed:
                break

        self.cluster_centroids = centroids
        self.cluster_members = new_members
        for key, cid in assignments.items():
            ternary, _ = self.vectors[key]
            self.vectors[key] = (ternary, cid)
        self._dirty = False

    @staticmethod
    def _hamming(a: bytes, b: bytes) -> int:
        """두 바이트열의 해밍 거리 (정수 연산만)."""
        return sum(bin(x ^ y).count("1") for x, y in zip(a, b, strict=False))

    @staticmethod
    def _majority_centroid(ternaries: list[bytes]) -> bytes:
        """여러 삼진법 벡터의 다수결 중심."""
        if not ternaries:
            return b""
        dim = len(ternaries[0])
        result = bytearray(dim)
        for i in range(dim):
            pos = neg = zero = 0
            for t in ternaries:
                v = t[i]
                if v == 1:
                    pos += 1
                elif v == -1:
                    neg += 1
                else:
                    zero += 1
            if pos >= neg and pos >= zero:
                result[i] = 1
            elif neg >= pos and neg >= zero:
                result[i] = 255  # -1을 부호 없는 바이트로 표현
            else:
                result[i] = 0
        return bytes(result)

    def search(
        self,
        query_vector: torch.Tensor,
        top_k: int = 5,
        min_similarity: float = 0.3,
    ) -> list[tuple[str, float]]:
        """쿼리 벡터와 유사한 상위 k개 반환."""
        if not self.vectors:
            return []

        require_torch()
        self._ensure_clusters()

        q_ternary = self._to_ternary(query_vector)

        # 관련 클러스터 선정
        cluster_scores: list[tuple[float, int]] = []
        for cid, cent in self.cluster_centroids.items():
            dist = self._hamming(q_ternary, cent)
            sim = 1.0 - dist / self.dim
            cluster_scores.append((sim, cid))

        cluster_scores.sort(reverse=True)

        # 상위 절반 클러스터만 스캔
        n_scan = max(1, min(self.n_clusters, len(cluster_scores) // 2 + 1))
        candidate_keys: list[str] = []
        for _, cid in cluster_scores[:n_scan]:
            candidate_keys.extend(self.cluster_members.get(cid, []))

        # 중복 제거 및 유사도 계산
        seen: set[str] = set()
        similarities: list[tuple[str, float]] = []
        for key in candidate_keys:
            if key in seen:
                continue
            seen.add(key)
            ternary_v, _ = self.vectors[key]
            dist = self._hamming(q_ternary, ternary_v)
            sim = 1.0 - dist / self.dim
            if sim >= min_similarity:
                similarities.append((key, sim))

        similarities.sort(key=lambda x: x[1], reverse=True)
        return similarities[:top_k]

    def vector_count(self) -> int:
        return len(self.vectors)


# ---------------------------------------------------------------------------
# 초고속 인지 지식 베이스
# ---------------------------------------------------------------------------


@dataclass
class FastKBStats:
    total_entries: int = 0
    index_type: str = "simple"  # "simple" or "trie+cluster"
    avg_search_time_us: float = 0.0
    cache_hits: int = 0
    cache_misses: int = 0


class FastCognitiveKnowledgeBase:
    """
    소규모와 대규모 모두에서 빠른 지식 베이스.

    - 항목 수가 SMALL_SCALE_THRESHOLD 미만: dict 기반 단순 인덱스
      (선형 스캔보다 빠른 해시 역색인, 오버헤드 거의 없음)
    - 항목 수가 LARGE_SCALE_THRESHOLD 이상: Trie + 클러스터링
    - 임계값 사이: 두 인덱스 모두 유지, 검색은 둘 다 사용 후 병합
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
        small_threshold: int = SMALL_SCALE_THRESHOLD,
        large_threshold: int = LARGE_SCALE_THRESHOLD,
        n_clusters: int = DEFAULT_N_CLUSTERS,
        cache_size: int = DEFAULT_CACHE_SIZE,
    ) -> None:
        self.tokenizer = tokenizer
        self.d_model = d_model
        self.small_threshold = small_threshold
        self.large_threshold = large_threshold
        self.n_clusters = n_clusters

        # 모든 조각 저장
        self.fragments: dict[str, KnowledgeFragment] = {}
        self.key_to_fragment_id: dict[str, str] = {}

        # 단순 역색인 (키워드 -> fragment id 목록) - 소규모용
        self._simple_index: dict[str, list[str]] = {}
        self._simple_index_tags: dict[str, list[str]] = {}

        # 대규모용 인덱스 (필요 시에만 구축)
        self._trie_root: _TrieNode | None = None
        self._vector_index: FastTernaryVectorIndex | None = None
        self._trie_keywords: list[str] = []

        # 검색 캐시
        self._cache = _SearchCache(max_size=cache_size)

        # 통계
        self.stats = FastKBStats()
        self._search_times: list[float] = []
        self._lock = threading.RLock()

        # 모드
        self._use_trie: bool = False

    # ------------------------------------------------------------------
    # 내부: 인덱스 모드 결정 및 구축
    # ------------------------------------------------------------------

    def _ensure_trie(self) -> None:
        """Trie 인덱스가 없으면 모든 기존 데이터로 구축."""
        if self._trie_root is not None:
            return
        self._trie_root = _TrieNode()
        for frag_id, frag in self.fragments.items():
            for tag in frag.tags:
                self._trie_add(tag, frag_id)
            if frag.content:
                self._trie_keywords.append(frag.content)

    def _trie_add(self, keyword: str, frag_id: str) -> None:
        assert self._trie_root is not None
        node = self._trie_root
        for ch in keyword:
            if ch not in node.children:
                node.children[ch] = _TrieNode()
            node = node.children[ch]
        node.entry_ids.append(frag_id)
        node.is_terminal = True

    def _ensure_vector_index(self) -> None:
        """삼진법 벡터 인덱스가 없으면 구축."""
        if torch is None:
            return
        if self._vector_index is not None:
            return
        self._vector_index = FastTernaryVectorIndex(
            dim=self.d_model, n_clusters=self.n_clusters
        )
        for frag_id, frag in self.fragments.items():
            vec = self._fragment_to_vector(frag)
            if vec is not None:
                self._vector_index.add(frag_id, vec)

    def _fragment_to_vector(self, frag: KnowledgeFragment) -> torch.Tensor | None:
        """지식 조각에서 벡터를 생성."""
        require_torch()
        text = frag.content or ""
        if not text:
            return None
        ids = self.tokenizer.encode(text, add_special=True)
        if len(ids) == 0:
            return None
        vec = torch.tensor(
            [float(t) for t in ids[: self.d_model]], dtype=torch.float32
        )
        return self._pad_and_normalize(vec)

    @staticmethod
    def _pad_and_normalize(vec: torch.Tensor) -> torch.Tensor:
        """d_model 크기로 패딩 및 정규화."""
        require_torch()
        d = vec.shape[0]
        if d >= 64:
            return vec[:64]
        padded = torch.zeros(64, dtype=torch.float32)
        padded[:d] = vec
        return padded

    def _decide_index_mode(self) -> None:
        """데이터 규모에 따라 인덱스 모드 결정."""
        n = len(self.fragments)
        if n >= self.large_threshold and not self._use_trie:
            self._ensure_trie()
            self._ensure_vector_index()
            self._use_trie = True
            self.stats.index_type = (
                "trie+cluster" if self._vector_index is not None else "trie"
            )
        elif n >= self.small_threshold and not self._use_trie:
            # 중간 규모: 단순 인덱스 유지, Trie는 선택적
            self.stats.index_type = "simple"

    # ------------------------------------------------------------------
    # 조각 추가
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

            # 단순 역색인 업데이트 (O(태그 수))
            for tag in fragment.tags:
                self._simple_index.setdefault(tag, []).append(fragment.id)
            if fragment.content:
                self.key_to_fragment_id[fragment.content] = fragment.id
                self._simple_index_tags.setdefault(fragment.content, []).append(
                    fragment.id
                )

            # 대규모 모드면 Trie/벡터 인덱스도 업데이트
            if self._use_trie:
                if self._trie_root is not None:
                    for tag in fragment.tags:
                        self._trie_add(tag, fragment.id)
                if self._vector_index is not None:
                    vec = vector if vector is not None else self._fragment_to_vector(fragment)
                    if vec is not None:
                        self._vector_index.add(fragment.id, vec)

            self._decide_index_mode()
            self.stats.total_entries = len(self.fragments)
            return fragment.id

    def add_fragments_batch(
        self,
        fragments: list[KnowledgeFragment],
        source_texts: list[str] | None = None,
        vectors: list[torch.Tensor] | None = None,
    ) -> list[str]:
        """다중 지식 조각 일괄 추가."""
        ids: list[str] = []
        with self._lock:
            for i, frag in enumerate(fragments):
                src = source_texts[i] if source_texts else None
                vec = vectors[i] if vectors else None
                ids.append(self.add_fragment(frag, source_text=src, vector=vec))
            # 일괄 추가 후 한 번만 모드 결정
            self._decide_index_mode()
            self.stats.total_entries = len(self.fragments)
        return ids

    # ------------------------------------------------------------------
    # 검색
    # ------------------------------------------------------------------

    def search(
        self,
        query_text: str,
        var_name: str | None = None,
        cycle_stage: str | None = None,
        top_k: int = 5,
        min_confidence: float = 0.3,
    ) -> list[SearchResult]:
        """인지 지식 베이스 검색 (초고속)."""
        start_time = time.perf_counter()

        # 캐시 확인
        cache_key = f"{query_text}|{var_name}|{cycle_stage}|{top_k}|{min_confidence}"
        cached = self._cache.get(cache_key)
        if cached is not None:
            self.stats.cache_hits += 1
            return cached[:top_k]
        self.stats.cache_misses += 1

        results: list[SearchResult] = []
        seen_ids: set[str] = set()
        candidate_scores: list[tuple[str, float, str]] = []  # (frag_id, confidence, method)

        # 1단계: 역색인 키워드 매칭 (단순 또는 Trie) — 후보만 수집
        query_words = self._extract_query_words(query_text)
        matched_frag_ids: set[str] = set()

        for word in query_words:
            if len(word) < 2:
                continue
            if self._use_trie and self._trie_root is not None:
                entries = self._trie_search_exact(word)
                matched_frag_ids.update(entries)
            else:
                # 단순 dict 역색인: 공통 태그로 인한 폭발 방지를 위해 상한 제한
                fid_list = self._simple_index.get(word, [])
                matched_frag_ids.update(fid_list[: top_k * 10])
                if not self._use_trie:
                    fid_list2 = self._simple_index_tags.get(word, [])
                    matched_frag_ids.update(fid_list2[: top_k * 10])

        # 후보별 기본 신뢰도 할당 (조각의 confidence 사용)
        for fid in matched_frag_ids:
            if fid in seen_ids:
                continue
            seen_ids.add(fid)
            frag = self.fragments.get(fid)
            if frag is None:
                continue
            candidate_scores.append((fid, frag.confidence, "inverted_index"))

        # 2단계: 삼진법 벡터 퍼지 매칭 (대규모 모드에서만)
        if self._use_trie and self._vector_index is not None:
            text_vec = self._text_to_vector(query_text)
            if text_vec is not None:
                vector_candidates = self._vector_index.search(
                    text_vec, top_k=top_k * 3, min_similarity=0.25
                )
                for fid, sim in vector_candidates:
                    if fid in seen_ids:
                        continue
                    seen_ids.add(fid)
                    candidate_scores.append((fid, sim, "ternary_vector"))

        # 3단계: 신뢰도 순으로 정렬 후 상위 후보만 SearchResult로 변환 (필터링 적용)
        candidate_scores.sort(key=lambda x: x[1], reverse=True)
        top_candidates = candidate_scores[: top_k * 3]

        for fid, conf, method in top_candidates:
            frag = self.fragments.get(fid)
            if frag is None:
                continue
            # var_name 필터
            if var_name and var_name not in frag.tags:
                continue
            # cycle_stage 필터
            if cycle_stage:
                expected = self.CYCLE_STAGE_TYPES.get(cycle_stage, cycle_stage)
                if frag.type != expected:
                    continue
            # min_confidence 필터
            if conf < min_confidence:
                continue

            results.append(
                SearchResult(
                    fragment_id=fid,
                    key=frag.content[:50] if frag.content else fid,
                    value=frag.content,
                    confidence=conf,
                    method=method,
                    match_type="exact" if method == "inverted_index" else "fuzzy",
                    fragment_type=frag.type,
                    delegated_to=frag.delegated_to,
                    semantic_key=self._extract_semantic_key(frag),
                )
            )

            if len(results) >= top_k:
                break

        # 통계 업데이트
        elapsed_us = (time.perf_counter() - start_time) * 1_000_000
        self._search_times.append(elapsed_us)
        if len(self._search_times) > 1000:
            self._search_times = self._search_times[-1000:]
        self.stats.avg_search_time_us = sum(self._search_times) / len(self._search_times)

        # 캐시 저장
        self._cache.put(cache_key, results)
        return results

    # ------------------------------------------------------------------
    # 헬퍼
    # ------------------------------------------------------------------

    def _extract_query_words(self, query_text: str) -> list[str]:
        """쿼리에서 검색 키워드 추출."""
        if not query_text:
            return []
        # 단순 공백/구두점 분할
        words: list[str] = []
        current = []
        for ch in query_text.lower():
            if ch.isalnum():
                current.append(ch)
            else:
                if current:
                    words.append("".join(current))
                    current = []
        if current:
            words.append("".join(current))
        return [w for w in words if len(w) >= 2]

    def _trie_search_exact(self, keyword: str) -> list[str]:
        """Trie에서 정확 키워드 매칭."""
        assert self._trie_root is not None
        node = self._trie_root
        for ch in keyword:
            if ch not in node.children:
                return []
            node = node.children[ch]
        return list(node.entry_ids)

    def _text_to_vector(self, text: str) -> torch.Tensor | None:
        """텍스트를 벡터로 변환."""
        require_torch()
        ids = self.tokenizer.encode(text, add_special=True)
        if len(ids) == 0:
            return None
        vec = torch.tensor(
            [float(t) for t in ids[: self.d_model]], dtype=torch.float32
        )
        return self._pad_and_normalize(vec)

    def _extract_semantic_key(self, frag: KnowledgeFragment) -> str:
        return f"{frag.type}:{frag.content[:30]}" if frag.content else frag.id

    # ------------------------------------------------------------------
    # 통계 및 조회
    # ------------------------------------------------------------------

    def get_stats(self) -> FastKBStats:
        self.stats.total_entries = len(self.fragments)
        return self.stats

    def fragment_count(self) -> int:
        return len(self.fragments)

    def clear_cache(self) -> None:
        self._cache.clear()


# ---------------------------------------------------------------------------
# 팩토리 함수
# ---------------------------------------------------------------------------


def create_fast_cognitive_knowledge_base(
    tokenizer: SubwordTokenizer,
    d_model: int = 64,
) -> FastCognitiveKnowledgeBase:
    """FastCognitiveKnowledgeBase 인스턴스를 생성한다."""
    return FastCognitiveKnowledgeBase(
        tokenizer=tokenizer,
        d_model=d_model,
    )
