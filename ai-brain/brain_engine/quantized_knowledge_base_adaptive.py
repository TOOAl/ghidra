#!/usr/bin/env python3
"""
적응형 지식 베이스 (Adaptive Cognitive Knowledge Base).

데이터 규모에 따라 기존 구현과 최적화 구현을 자동으로 선택한다:

- 소량 데이터 (< 10,000 조각): 기존 CognitiveKnowledgeBase (오버헤드 적음)
- 대량 데이터 (>= 10,000 조각): OptimizedCognitiveKnowledgeBase (Trie + 클러스터링)

태그·키워드 경로는 표준 라이브러리만 사용하며, 의미 벡터 검색에는 PyTorch가 필요합니다.
PyTorch가 없으면 벡터 인덱스를 자동 비활성화합니다.
"""

from __future__ import annotations

from dataclasses import dataclass

from brain_engine.optional_torch import torch
from brain_engine.quantized_knowledge_base import (
    CognitiveKnowledgeBase,
    KnowledgeFragment,
    SearchResult,
)
from brain_engine.quantized_knowledge_base_optimized import (
    OptimizedCognitiveKnowledgeBase,
)
from brain_engine.subword_tokenizer import SubwordTokenizer

# 임계값: 이보다 많은 조각이면 최적화 구현 사용
LARGE_SCALE_THRESHOLD: int = 10_000


@dataclass
class AdaptiveKBStats:
    """적응형 지식 베이스 통합 통계."""

    implementation: str  # "legacy" or "optimized"
    total_entries: int = 0
    avg_search_time_ms: float = 0.0
    threshold: int = LARGE_SCALE_THRESHOLD


class AdaptiveCognitiveKnowledgeBase:
    """
    데이터 규모에 따라 자동으로 구현을 선택하는 지식 베이스 래퍼.

    - 조각 수가 임계값 미만: CognitiveKnowledgeBase (단순, 오버헤드 적음)
    - 조각 수가 임계값 이상: OptimizedCognitiveKnowledgeBase (Trie + 클러스터링)
    """

    def __init__(
        self,
        tokenizer: SubwordTokenizer,
        d_model: int = 64,
        threshold: int = LARGE_SCALE_THRESHOLD,
        n_clusters: int = 16,
    ) -> None:
        self.tokenizer = tokenizer
        self.d_model = d_model
        self.threshold = threshold
        self.n_clusters = n_clusters

        self._legacy: CognitiveKnowledgeBase | None = None
        self._optimized: OptimizedCognitiveKnowledgeBase | None = None
        self._use_optimized: bool = False
        self._total_entries: int = 0
        self._lock = __import__("threading").RLock()

    # ------------------------------------------------------------------
    # 내부: 구현 선택
    # ------------------------------------------------------------------

    def _ensure_legacy(self) -> CognitiveKnowledgeBase:
        if self._legacy is None:
            self._legacy = CognitiveKnowledgeBase(
                tokenizer=self.tokenizer, d_model=self.d_model
            )
        return self._legacy

    def _ensure_optimized(self) -> OptimizedCognitiveKnowledgeBase:
        if self._optimized is None:
            self._optimized = OptimizedCognitiveKnowledgeBase(
                tokenizer=self.tokenizer,
                d_model=self.d_model,
                n_clusters=self.n_clusters,
            )
        return self._optimized

    def _maybe_switch(self) -> None:
        """조각 수에 따라 구현을 전환한다."""
        if self._total_entries >= self.threshold and not self._use_optimized:
            # 기존 데이터가 없더라도 임계값에 처음 도달한 추가를 처리할 구현을 만든다.
            if self._legacy is not None:
                opt = self._ensure_optimized()
                for frag in self._legacy.fragments.values():
                    opt.add_fragment(frag)
                self._legacy = None  # 메모리 해제
            else:
                self._ensure_optimized()
            self._use_optimized = True

    # ------------------------------------------------------------------
    # 공개 API
    # ------------------------------------------------------------------

    @property
    def implementation(self) -> str:
        return "optimized" if self._use_optimized else "legacy"

    @property
    def total_entries(self) -> int:
        return self._total_entries

    def add_fragment(
        self,
        fragment: KnowledgeFragment,
        source_text: str | None = None,
        vector: torch.Tensor | None = None,
    ) -> str:
        """지식 조각 추가. 데이터 규모에 따라 적절한 구현을 사용한다."""
        with self._lock:
            self._total_entries += 1
            self._maybe_switch()

            if self._use_optimized:
                assert self._optimized is not None
                fid = self._optimized.add_fragment(
                    fragment, source_text=source_text, vector=vector
                )
            else:
                legacy = self._ensure_legacy()
                fid = legacy.add_fragment(
                    fragment, source_text=source_text, vector=vector
                )

            return fid

    def add_fragments_batch(
        self,
        fragments: list[KnowledgeFragment],
        source_texts: list[str] | None = None,
        vectors: list[torch.Tensor] | None = None,
    ) -> list[str]:
        """다중 지식 조각 일괄 추가."""
        with self._lock:
            self._total_entries += len(fragments)
            self._maybe_switch()

            if self._use_optimized:
                assert self._optimized is not None
                return self._optimized.add_fragments_batch(
                    fragments, source_texts=source_texts, vectors=vectors
                )
            else:
                legacy = self._ensure_legacy()
                ids: list[str] = []
                for i, frag in enumerate(fragments):
                    src = source_texts[i] if source_texts else None
                    vec = vectors[i] if vectors else None
                    ids.append(legacy.add_fragment(frag, source_text=src, vector=vec))
                self._total_entries += len(fragments)
                return ids

    def search(
        self,
        query_text: str,
        var_name: str | None = None,
        cycle_stage: str | None = None,
        top_k: int = 5,
        min_confidence: float = 0.3,
    ) -> list[SearchResult]:
        """인지 지식 베이스 검색."""
        with self._lock:
            self._maybe_switch()

            if self._use_optimized:
                assert self._optimized is not None
                return self._optimized.search(
                    query_text=query_text,
                    var_name=var_name,
                    cycle_stage=cycle_stage,
                    top_k=top_k,
                    min_confidence=min_confidence,
                )
            else:
                legacy = self._ensure_legacy()
                return legacy.search(
                    query_text=query_text,
                    var_name=var_name,
                    cycle_stage=cycle_stage,
                    top_k=top_k,
                    min_confidence=min_confidence,
                )

    def add_contradiction(
        self,
        frag_id_a: str,
        frag_id_b: str,
        resolution_frag_id: str | None = None,
    ) -> None:
        with self._lock:
            self._maybe_switch()
            if self._use_optimized:
                assert self._optimized is not None
                self._optimized.add_contradiction(
                    frag_id_a, frag_id_b, resolution_frag_id
                )
            else:
                legacy = self._ensure_legacy()
                legacy.add_contradiction(
                    frag_id_a, frag_id_b, resolution_frag_id
                )

    def find_contradictions(self, frag_id: str) -> list[str]:
        with self._lock:
            self._maybe_switch()
            if self._use_optimized:
                assert self._optimized is not None
                return self._optimized.find_contradictions(frag_id)
            else:
                legacy = self._ensure_legacy()
                return legacy.find_contradictions(frag_id)

    def resolve_contradiction(
        self,
        frag_id: str,
        resolution_content: str,
        resolution_confidence: float = 0.8,
    ) -> str:
        with self._lock:
            self._maybe_switch()
            if self._use_optimized:
                assert self._optimized is not None
                return self._optimized.resolve_contradiction(
                    frag_id, resolution_content, resolution_confidence
                )
            else:
                legacy = self._ensure_legacy()
                return legacy.resolve_contradiction(
                    frag_id, resolution_content, resolution_confidence
                )

    def delegate(self, frag_id: str, external_system: str) -> None:
        with self._lock:
            self._maybe_switch()
            if self._use_optimized:
                assert self._optimized is not None
                self._optimized.delegate(frag_id, external_system)
            else:
                legacy = self._ensure_legacy()
                legacy.delegate(frag_id, external_system)

    def get_delegated_fragments(self) -> list[KnowledgeFragment]:
        with self._lock:
            self._maybe_switch()
            if self._use_optimized:
                assert self._optimized is not None
                return self._optimized.get_delegated_fragments()
            else:
                legacy = self._ensure_legacy()
                return legacy.get_delegated_fragments()

    def get_stats(self) -> AdaptiveKBStats:
        with self._lock:
            self._maybe_switch()
            if self._use_optimized:
                assert self._optimized is not None
                s = self._optimized.get_stats()
                return AdaptiveKBStats(
                    implementation="optimized",
                    total_entries=s.total_entries,
                    avg_search_time_ms=s.avg_search_time_ms,
                    threshold=self.threshold,
                )
            else:
                # 구현체에 get_stats가 없을 수 있음
                self._ensure_legacy()
                return AdaptiveKBStats(
                    implementation="legacy",
                    total_entries=self._total_entries,
                    avg_search_time_ms=0.0,
                    threshold=self.threshold,
                )

    def clear(self) -> None:
        with self._lock:
            self._legacy = None
            self._optimized = None
            self._use_optimized = False
            self._total_entries = 0


# ---------------------------------------------------------------------------
# 편의 함수
# ---------------------------------------------------------------------------


def create_adaptive_kb(
    tokenizer: SubwordTokenizer,
    d_model: int = 64,
    threshold: int = LARGE_SCALE_THRESHOLD,
) -> AdaptiveCognitiveKnowledgeBase:
    """적응형 지식 베이스를 생성한다."""
    return AdaptiveCognitiveKnowledgeBase(
        tokenizer=tokenizer, d_model=d_model, threshold=threshold
    )


__all__ = [
    "AdaptiveCognitiveKnowledgeBase",
    "AdaptiveKBStats",
    "LARGE_SCALE_THRESHOLD",
    "create_adaptive_kb",
]
