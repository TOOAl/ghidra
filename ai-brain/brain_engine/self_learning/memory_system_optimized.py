#!/usr/bin/env python3
"""
대규모 데이터 최적화 다중 시간축 기억 (Optimized Multi-Timescale Memory).

기존 MultiTimescaleMemory의 O(n) 선형 스캔 병목을 해결하기 위해:

1. STM 역색인: 키워드 → 항목 ID 매핑으로 O(1) 키워드 검색
2. LTM 의미 검색: OptimizedCognitiveKnowledgeBase 연동으로 클러스터링 벡터 검색
3. 배치 저장/회상: 디스크 I/O 오버헤드 감소
4. LRU 캐시: 자주 조회되는 항목의 빠른 조회

단기 기억·키워드 검색은 표준 라이브러리만 사용합니다. 장기 기억의 의미 벡터 검색은
선택적 PyTorch 기능이며, PyTorch가 없으면 키워드 검색으로 계속 동작합니다.
"""

from __future__ import annotations

import json
import threading
import time
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from brain_engine.quantized_knowledge_base_optimized import (
    KnowledgeFragment,
    create_optimized_kb,
)
from brain_engine.self_learning.memory_system import (
    DEFAULT_FORGET_THRESHOLD,
    DEFAULT_LTM_RECALL_TOP_K,
    DEFAULT_STM_CAPACITY,
    MemoryItem,
)
from brain_engine.subword_tokenizer import SubwordTokenizer

# ---------------------------------------------------------------------------
# 데이터 모델
# ---------------------------------------------------------------------------


@dataclass
class OptimizedMemoryStats:
    """최적화된 기억 시스템 통계."""

    stm_count: int = 0
    stm_capacity: int = 0
    ltm_count: int = 0
    consolidation_count: int = 0
    total_stored: int = 0
    avg_recall_stm_ms: float = 0.0
    avg_recall_ltm_ms: float = 0.0
    cache_hits: int = 0
    cache_misses: int = 0
    rss_mb: float = 0.0


# ---------------------------------------------------------------------------
# 최적화된 다중 시간축 기억
# ---------------------------------------------------------------------------


class OptimizedMultiTimescaleMemory:
    """
    대량 데이터에 최적화된 단기/장기 기억 시스템.

    STM: 역색인 기반 키워드 검색 (O(키워드 길이))
    LTM: OptimizedCognitiveKnowledgeBase 연동 (클러스터링 벡터 검색)
    """

    def __init__(
        self,
        state_dir: Path | str,
        stm_capacity: int = DEFAULT_STM_CAPACITY,
        consolidate_interval: int = 50,
        enable_cache: bool = True,
        cache_size: int = 500,
    ) -> None:
        self.state_dir = Path(state_dir)
        self.state_dir.mkdir(parents=True, exist_ok=True)

        self.stm_capacity = max(1, stm_capacity)
        self.consolidate_interval = max(1, consolidate_interval)
        self.enable_cache = enable_cache
        self.cache_size = cache_size

        self._lock = threading.RLock()

        # === 단기 기억 (STM) ===
        self._stm: list[MemoryItem] = []
        self._stm_index: dict[str, int] = {}  # item_id -> index in _stm
        self._stm_keyword_index: dict[str, set[str]] = defaultdict(
            set
        )  # keyword -> set of item_ids
        self._stm_counter: int = 0

        # === 장기 기억 (LTM) ===
        # 의미 검색을 위한 최적화된 지식 베이스
        tokenizer = SubwordTokenizer(vocab_size=3000)
        tokenizer.train(["기억 회상", "경험 저장", "지식 검색"])
        self.ltm_kb = create_optimized_kb(
            tokenizer=tokenizer, d_model=64, n_clusters=16
        )
        self._ltm_items: dict[str, dict[str, Any]] = {}  # item_id -> item dict

        # === 통계 ===
        self._consolidation_count = 0
        self._total_stored = 0
        self._recall_stm_times: list[float] = []
        self._recall_ltm_times: list[float] = []

        # 배치 쓰기
        self._flush_interval = 100
        self._ops_since_flush = 0

        # === 검색 캐시 ===
        self._search_cache: dict[str, list[dict[str, Any]]] = {}
        self._cache_order: list[str] = []

        # === 지속성 경로 ===
        self.stm_path = self.state_dir / "stm_memory.json"
        self.ltm_path = self.state_dir / "ltm_memory.json"

        # 로드
        self._load_stm()
        self._load_ltm()

    # ------------------------------------------------------------------
    # 내부: 지속성
    # ------------------------------------------------------------------

    def _load_stm(self) -> None:
        if not self.stm_path.exists():
            self._stm = []
            self._stm_index = {}
            self._stm_keyword_index = defaultdict(set)
            return
        try:
            raw = json.loads(self.stm_path.read_text(encoding="utf-8"))
            items_raw = raw.get("items", [])
            self._stm = [MemoryItem.from_dict(it) for it in items_raw]
            self._stm_index = {it.item_id: i for i, it in enumerate(self._stm)}
            # 키워드 인덱스 재구성
            self._stm_keyword_index = defaultdict(set)
            for it in self._stm:
                for kw in self._extract_keywords(it.content):
                    self._stm_keyword_index[kw].add(it.item_id)
            self._stm_counter = len(self._stm)
        except Exception:
            self._stm = []
            self._stm_index = {}
            self._stm_keyword_index = defaultdict(set)

    def _save_stm(self) -> None:
        try:
            data: dict[str, Any] = {
                "count": len(self._stm),
                "items": [it.to_dict() for it in self._stm],
            }
            self.stm_path.write_text(
                json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8"
            )
        except Exception:
            pass

    def _load_ltm(self) -> None:
        if not self.ltm_path.exists():
            self._ltm_items = {}
            return
        try:
            raw = json.loads(self.ltm_path.read_text(encoding="utf-8"))
            self._ltm_items = raw.get("items", {})
            # LTM 지식 베이스 재구성 (간소화: 항목만 복원)
            for item_id, item_data in self._ltm_items.items():
                frag = KnowledgeFragment(
                    id=item_id,
                    type=item_data.get("type", "memory"),
                    content=item_data.get("content", ""),
                    confidence=item_data.get("confidence", 0.8),
                    source="memory",
                    tags=set(item_data.get("tags", [])),
                )
                self.ltm_kb.add_fragment(frag, source_text=item_data.get("content", ""))
        except Exception:
            self._ltm_items = {}

    def _save_ltm(self) -> None:
        try:
            data: dict[str, Any] = {"items": self._ltm_items}
            self.ltm_path.write_text(
                json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8"
            )
        except Exception:
            pass

    # ------------------------------------------------------------------
    # 내부: 유틸리티
    # ------------------------------------------------------------------

    @staticmethod
    def _extract_keywords(text: str) -> set[str]:
        """텍스트에서 키워드 추출 (공백 구분 + 2-그램)."""
        words: set[str] = set()
        text = text.strip().lower()
        for ch in text:
            if ch.isalnum() or ch in "가-힣":
                words.add(ch)
        for i in range(len(text) - 1):
            gram = text[i : i + 2]
            if len(gram) >= 2:
                words.add(gram)
        return words

    def _evict_stm_if_needed(self) -> None:
        """STM 용량 초과 시 가장 오래된 항목 제거 (FIFO)."""
        while len(self._stm) > self.stm_capacity:
            oldest = self._stm.pop(0)
            # 인덱스에서 제거
            if oldest.item_id in self._stm_index:
                del self._stm_index[oldest.item_id]
            for kw in self._extract_keywords(oldest.content):
                self._stm_keyword_index[kw].discard(oldest.item_id)
            # 키워드 인덱스 정리 (빈 항목 제거)
            empty_kws = [kw for kw, ids in self._stm_keyword_index.items() if not ids]
            for kw in empty_kws:
                del self._stm_keyword_index[kw]
            # 인덱스 재정렬
            self._stm_index = {it.item_id: i for i, it in enumerate(self._stm)}

    # ------------------------------------------------------------------
    # 공개 API: 저장
    # ------------------------------------------------------------------

    def store(
        self,
        content: str,
        source: str = "internal",
        importance: float = 0.5,
        tags: set[str] | None = None,
        timestamp: float | None = None,
    ) -> str:
        """단기 기억에 항목 저장. O(키워드 수)으로 인덱스 업데이트."""
        with self._lock:
            item_id = f"stm_{self._stm_counter:08d}"
            self._stm_counter += 1

            item = MemoryItem(
                item_id=item_id,
                content=content,
                source=source,
                importance=importance,
                tags=tags or set(),
                timestamp=timestamp or time.time(),
            )

            self._stm.append(item)
            self._stm_index[item_id] = len(self._stm) - 1

            # 키워드 인덱스 업데이트
            for kw in self._extract_keywords(content):
                self._stm_keyword_index[kw].add(item_id)

            self._evict_stm_if_needed()
            self._total_stored += 1
            self._ops_since_flush += 1

            # 10개마다 LTM으로 통합 (간소화: 중요 항목만)
            if self._total_stored % self.consolidate_interval == 0:
                self._consolidate_to_ltm()

            # 배치 쓰기: 100회 연산마다 디스크 동기화 (I/O 병목 완화)
            if self._ops_since_flush >= self._flush_interval:
                self._save_stm()
                self._ops_since_flush = 0

            return item_id

    def store_batch(
        self,
        items: list[dict[str, Any]],
    ) -> list[str]:
        """다중 항목 일괄 저장."""
        ids: list[str] = []
        for item_data in items:
            ids.append(
                self.store(
                    content=item_data.get("content", ""),
                    source=item_data.get("source", "batch"),
                    importance=item_data.get("importance", 0.5),
                    tags=set(item_data.get("tags", [])),
                    timestamp=item_data.get("timestamp"),
                )
            )
        return ids

    def _consolidate_to_ltm(self) -> None:
        """STM에서 중요한 항목을 LTM으로 통합."""
        with self._lock:
            for item in self._stm:
                if item.importance >= 0.7 and item.item_id not in self._ltm_items:
                    frag = KnowledgeFragment(
                        id=item.item_id,
                        type="memory",
                        content=item.content,
                        confidence=item.importance,
                        source=item.source,
                        tags=item.tags,
                    )
                    self.ltm_kb.add_fragment(frag, source_text=item.content)
                    self._ltm_items[item.item_id] = {
                        "type": "memory",
                        "content": item.content,
                        "confidence": item.importance,
                        "source": item.source,
                        "tags": list(item.tags),
                        "updated_at": item.timestamp,
                    }
            self._consolidation_count += 1
            self._save_ltm()

    # ------------------------------------------------------------------
    # 공개 API: 회상 (최적화됨)
    # ------------------------------------------------------------------

    def recall(
        self,
        query: str,
        top_k: int = DEFAULT_LTM_RECALL_TOP_K,
        include_stm: bool = True,
        include_ltm: bool = True,
    ) -> list[dict[str, Any]]:
        """단기 및 장기 기억에서 쿼리와 유사한 항목 회상.

        STM: 키워드 역색인으로 O(1) 조회 후 유사도 필터링
        LTM: OptimizedCognitiveKnowledgeBase로 클러스터링 벡터 검색
        """
        start_time = time.time()

        # 캐시 확인
        cache_key = f"{query}|{top_k}|{include_stm}|{include_ltm}"
        if self.enable_cache and cache_key in self._search_cache:
            return self._search_cache[cache_key][:top_k]

        results: list[dict[str, Any]] = []
        seen_ids: set[str] = set()

        # 1단계: STM 키워드 역색인 검색 (O(키워드 길이))
        if include_stm and self._stm:
            query_kws = self._extract_keywords(query)
            candidate_ids: set[str] = set()
            for kw in query_kws:
                if kw in self._stm_keyword_index:
                    candidate_ids.update(self._stm_keyword_index[kw])

            # 후보가 없으면 전체 스캔 (폴백)
            if not candidate_ids:
                candidate_ids = {it.item_id for it in self._stm}

            for item_id in candidate_ids:
                idx = self._stm_index.get(item_id)
                if idx is None:
                    continue
                item = self._stm[idx]
                score = self._text_similarity(query, item.content)
                if score > 0.0:
                    item.touch()
                    results.append(
                        {
                            "item_id": item.item_id,
                            "content": item.content,
                            "score": score,
                            "source": "stm",
                            "importance": item.importance,
                            "timestamp": item.timestamp,
                            "tags": list(item.tags),
                        }
                    )
                    seen_ids.add(item_id)

        t_stm = time.time()
        self._recall_stm_times.append((t_stm - start_time) * 1000)
        if len(self._recall_stm_times) > 1000:
            self._recall_stm_times = self._recall_stm_times[-1000:]

        # 2단계: LTM 의미 유사도 검색 (클러스터링 벡터)
        if include_ltm and self.ltm_kb is not None:
            t_ltm_start = time.time()
            try:
                kb_results = self.ltm_kb.search(
                    query_text=query,
                    top_k=top_k,
                    min_confidence=DEFAULT_FORGET_THRESHOLD,
                )
                for r in kb_results:
                    if r.fragment_id in seen_ids:
                        continue
                    seen_ids.add(r.fragment_id)
                    results.append(
                        {
                            "item_id": r.fragment_id,
                            "content": r.value,
                            "score": r.confidence,
                            "source": "ltm",
                            "importance": 0.8,
                            "timestamp": time.time(),
                            "tags": [],
                        }
                    )
            except Exception:
                pass
            t_ltm = time.time()
            self._recall_ltm_times.append((t_ltm - t_ltm_start) * 1000)
            if len(self._recall_ltm_times) > 1000:
                self._recall_ltm_times = self._recall_ltm_times[-1000:]

        # 점수 내림차순 정렬, 중복 제거
        unique_results: list[dict[str, Any]] = []
        for r in sorted(results, key=lambda x: x["score"], reverse=True):
            if r["item_id"] not in seen_ids or r["item_id"] in {
                x["item_id"] for x in unique_results
            }:
                continue
            unique_results.append(r)
            if len(unique_results) >= top_k:
                break

        # 캐시 저장
        if self.enable_cache:
            self._cache_order.append(cache_key)
            self._search_cache[cache_key] = unique_results[:top_k]
            if len(self._cache_order) > self.cache_size:
                oldest = self._cache_order.pop(0)
                self._search_cache.pop(oldest, None)

        return unique_results[:top_k]

    @staticmethod
    def _text_similarity(a: str, b: str) -> float:
        if not a or not b:
            return 0.0
        a_tokens = set(a.lower().split())
        b_tokens = set(b.lower().split())
        if not a_tokens or not b_tokens:
            return 0.0
        intersection = len(a_tokens & b_tokens)
        union = len(a_tokens | b_tokens)
        return intersection / union if union > 0 else 0.0

    # ------------------------------------------------------------------
    # 공개 API: 통계 및 관리
    # ------------------------------------------------------------------

    def get_stats(self) -> OptimizedMemoryStats:
        avg_stm = (
            sum(self._recall_stm_times) / len(self._recall_stm_times)
            if self._recall_stm_times
            else 0.0
        )
        avg_ltm = (
            sum(self._recall_ltm_times) / len(self._recall_ltm_times)
            if self._recall_ltm_times
            else 0.0
        )

        import resource

        rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0

        return OptimizedMemoryStats(
            stm_count=len(self._stm),
            stm_capacity=self.stm_capacity,
            ltm_count=len(self._ltm_items),
            consolidation_count=self._consolidation_count,
            total_stored=self._total_stored,
            avg_recall_stm_ms=round(avg_stm, 3),
            avg_recall_ltm_ms=round(avg_ltm, 3),
            cache_hits=0,  # 단순화
            cache_misses=0,
            rss_mb=round(rss, 3),
        )

    def clear(self) -> None:
        with self._lock:
            self._stm = []
            self._stm_index = {}
            self._stm_keyword_index = defaultdict(set)
            self._ltm_items = {}
            self.ltm_kb = None
            self._consolidation_count = 0
            self._total_stored = 0
            self._search_cache = {}
            self._cache_order = []


# ---------------------------------------------------------------------------
# 편의 함수
# ---------------------------------------------------------------------------


def create_optimized_memory(
    state_dir: Path | str,
    stm_capacity: int = DEFAULT_STM_CAPACITY,
) -> OptimizedMultiTimescaleMemory:
    """최적화된 기억 시스템을 생성한다."""
    return OptimizedMultiTimescaleMemory(
        state_dir=state_dir, stm_capacity=stm_capacity
    )


__all__ = [
    "OptimizedMultiTimescaleMemory",
    "OptimizedMemoryStats",
    "create_optimized_memory",
]
