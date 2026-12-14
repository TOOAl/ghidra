#!/usr/bin/env python3
"""
최적화 전/후 성능 비교 벤치마크 (Before/After Performance Comparison).

기존 모듈과 최적화된 모듈의 처리 시간을 대량 데이터에서 비교한다.

실행 방법:
    python tests/benchmark_optimization_comparison.py
"""

from __future__ import annotations

import json
import shutil
import sys
import time
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

# === 기존 모듈 ===
from brain_engine.quantized_knowledge_base import (  # noqa: E402
    CognitiveKnowledgeBase,
    KnowledgeFragment,
)
from brain_engine.subword_tokenizer import SubwordTokenizer  # noqa: E402

# === 최적화 모듈 ===
from brain_engine.quantized_knowledge_base_optimized import (  # noqa: E402
    OptimizedCognitiveKnowledgeBase,
)


def elapsed_ms(start: float) -> float:
    return (time.perf_counter() - start) * 1000.0


# ---------------------------------------------------------------------------
# KB 추가 성능 비교
# ---------------------------------------------------------------------------


def bench_kb_add(n_items: int) -> dict[str, Any]:
    """지식 조각 추가 성능 비교."""
    results: dict[str, Any] = {"n_items": n_items}

    # --- 기존 ---
    tokenizer = SubwordTokenizer(vocab_size=2000)
    tokenizer.train(["테스트 텍스트"] * 5)
    kb_old = CognitiveKnowledgeBase(tokenizer=tokenizer, d_model=64)

    types = ["problem", "solution", "result", "process"]
    tags_pool = [
        {"교통", "체증"},
        {"대중교통", "확충"},
        {"혼잡세", "저소득층"},
        {"인공지능", "의료"},
    ]

    t0 = time.perf_counter()
    for i in range(n_items):
        frag = KnowledgeFragment(
            id=f"frag_{i:06d}",
            type=types[i % 4],
            content=f"지식 조각 {i} 테스트 콘텐츠",
            confidence=0.7,
            source="bench",
            tags=tags_pool[i % 4],
        )
        kb_old.add_fragment(frag, source_text=frag.content)
    t_old_add = elapsed_ms(t0)

    # --- 최적화 ---
    tokenizer2 = SubwordTokenizer(vocab_size=2000)
    tokenizer2.train(["테스트 텍스트"] * 5)
    kb_new = OptimizedCognitiveKnowledgeBase(tokenizer=tokenizer2, d_model=64, n_clusters=16)

    frags = [
        KnowledgeFragment(
            id=f"frag_{i:06d}",
            type=types[i % 4],
            content=f"지식 조각 {i} 테스트 콘텐츠",
            confidence=0.7,
            source="bench",
            tags=tags_pool[i % 4],
        )
        for i in range(n_items)
    ]
    t0 = time.perf_counter()
    kb_new.add_fragments_batch(frags)
    t_new_add = elapsed_ms(t0)

    results["old_add_ms"] = round(t_old_add, 3)
    results["new_add_ms"] = round(t_new_add, 3)
    results["add_speedup"] = round(t_old_add / t_new_add, 2) if t_new_add > 0 else 0
    results["old_per_item_us"] = round(t_old_add * 1000 / n_items, 3)
    results["new_per_item_us"] = round(t_new_add * 1000 / n_items, 3)

    return results


# ---------------------------------------------------------------------------
# KB 검색 성능 비교
# ---------------------------------------------------------------------------


def bench_kb_search(n_items: int, n_queries: int = 50) -> dict[str, Any]:
    """지식 조각 검색 성능 비교."""
    results: dict[str, Any] = {"n_items": n_items, "n_queries": n_queries}

    types = ["problem", "solution", "result", "process"]
    tags_pool = [
        {"교통", "체증"},
        {"대중교통", "확충"},
        {"혼잡세", "저소득층"},
        {"인공지능", "의료"},
    ]

    queries = ["교통 체증", "인공지능 의료", "대중교통 확충", "혼잡세 저소득층"]

    # --- 기존 ---
    tokenizer = SubwordTokenizer(vocab_size=2000)
    tokenizer.train(["테스트 텍스트"] * 5)
    kb_old = CognitiveKnowledgeBase(tokenizer=tokenizer, d_model=64)

    for i in range(n_items):
        frag = KnowledgeFragment(
            id=f"frag_{i:06d}",
            type=types[i % 4],
            content=f"지식 조각 {i} 테스트 콘텐츠",
            confidence=0.7,
            source="bench",
            tags=tags_pool[i % 4],
        )
        kb_old.add_fragment(frag, source_text=frag.content)

    t0 = time.perf_counter()
    for _ in range(n_queries):
        for q in queries:
            kb_old.search(q, top_k=10, min_confidence=0.3)
    t_old_search = elapsed_ms(t0) / (n_queries * len(queries))

    # --- 최적화 ---
    tokenizer2 = SubwordTokenizer(vocab_size=2000)
    tokenizer2.train(["테스트 텍스트"] * 5)
    kb_new = OptimizedCognitiveKnowledgeBase(tokenizer=tokenizer2, d_model=64, n_clusters=16)

    frags = [
        KnowledgeFragment(
            id=f"frag_{i:06d}",
            type=types[i % 4],
            content=f"지식 조각 {i} 테스트 콘텐츠",
            confidence=0.7,
            source="bench",
            tags=tags_pool[i % 4],
        )
        for i in range(n_items)
    ]
    kb_new.add_fragments_batch(frags)

    t0 = time.perf_counter()
    for _ in range(n_queries):
        for q in queries:
            kb_new.search(q, top_k=10, min_confidence=0.3)
    t_new_search = elapsed_ms(t0) / (n_queries * len(queries))

    results["old_search_avg_ms"] = round(t_old_search, 3)
    results["new_search_avg_ms"] = round(t_new_search, 3)
    results["search_speedup"] = round(t_old_search / t_new_search, 2) if t_new_search > 0 else 0

    return results


# ---------------------------------------------------------------------------
# KB 접두사 검색 성능 비교 (대규모 키워드)
# ---------------------------------------------------------------------------


def bench_kb_prefix_search(n_keywords: int) -> dict[str, Any]:
    """Trie 기반 접두사 검색 성능 비교."""
    from brain_engine.quantized_knowledge_base import InvertedIndex
    from brain_engine.quantized_knowledge_base_optimized import TrieInvertedIndex

    results: dict[str, Any] = {"n_keywords": n_keywords}

    # 키워드 생성 (접두사가 공통인 키워드들)
    keywords = [f"교통_체증_{i:05d}" for i in range(n_keywords)]
    keywords += [f"교통_사고_{i:05d}" for i in range(n_keywords)]
    keywords += [f"교통_신호_{i:05d}" for i in range(n_keywords)]
    keywords += [f"인공지능_의료_{i:05d}" for i in range(n_keywords)]
    keywords += [f"인공지능_자율_{i:05d}" for i in range(n_keywords)]

    total_keywords = len(keywords)

    # --- 기존 ---
    idx_old = InvertedIndex()
    for kw in keywords:
        idx_old.add(kw, kw, kw, 0.8)

    t0 = time.perf_counter()
    for _ in range(100):
        idx_old.search_prefix("교통_체증", max_results=50)
    t_old_prefix = elapsed_ms(t0) / 100

    # --- 최적화 ---
    idx_new = TrieInvertedIndex()
    for kw in keywords:
        idx_new.add(kw, kw, kw, 0.8)

    t0 = time.perf_counter()
    for _ in range(100):
        idx_new.search_prefix("교통_체증", max_results=50)
    t_new_prefix = elapsed_ms(t0) / 100

    results["total_keywords"] = total_keywords
    results["old_prefix_avg_ms"] = round(t_old_prefix, 3)
    results["new_prefix_avg_ms"] = round(t_new_prefix, 3)
    results["prefix_speedup"] = round(t_old_prefix / t_new_prefix, 2) if t_new_prefix > 0 else 0

    return results


# ---------------------------------------------------------------------------
# 메인
# ---------------------------------------------------------------------------


def main() -> None:
    print("=" * 70)
    print("최적화 전/후 성능 비교 벤치마크")
    print("=" * 70)

    all_results: dict[str, Any] = {}

    # 1. KB 추가 (5,000 항목)
    print("\n[1] 지식 조각 추가 (5,000 항목)")
    r1 = bench_kb_add(5_000)
    print(json.dumps(r1, indent=2, ensure_ascii=False))
    all_results["kb_add"] = r1

    # 2. KB 검색 (5,000 항목, 50 쿼리 x 4 질문)
    print("\n[2] 지식 조각 검색 (5,000 항목, 200 쿼리)")
    r2 = bench_kb_search(5_000, n_queries=50)
    print(json.dumps(r2, indent=2, ensure_ascii=False))
    all_results["kb_search"] = r2

    # 3. 접두사 검색 (20,000 키워드)
    print("\n[3] 접두사 검색 (20,000 키워드)")
    r3 = bench_kb_prefix_search(4_000)
    print(json.dumps(r3, indent=2, ensure_ascii=False))
    all_results["kb_prefix_search"] = r3

    # 결과 저장
    out_path = Path("/tmp/optimization_comparison.json")
    out_path.write_text(
        json.dumps(all_results, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(f"\n결과 저장: {out_path}")

    # 요약
    print("\n" + "=" * 70)
    print("성능 개선 요약")
    print("=" * 70)
    print(f"  추가 속도향상: {r1['add_speedup']}x")
    print(f"  검색 속도향상: {r2['search_speedup']}x")
    print(f"  접두사 검색 속도향상: {r3['prefix_speedup']}x")


if __name__ == "__main__":
    main()
