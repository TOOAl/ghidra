#!/usr/bin/env python3
"""
대규모 데이터 성능 벤치마크 (Large-Scale Performance Benchmark).

외장 하드 이식 환경에서 수만~수십만 개 지식 조각, 메모리 항목,
파일 분석 결과 등을 처리할 때의 성능을 측정한다.

CPU-only, 순수 Python, 네트워크 불필요.

실행 방법:
    python tests/benchmark_large_scale.py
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

from brain_engine.quantized_knowledge_base import (  # noqa: E402
    CognitiveKnowledgeBase,
    KnowledgeFragment,
    SearchResult,
)
from brain_engine.subword_tokenizer import SubwordTokenizer  # noqa: E402
from brain_engine.self_learning.memory_system import (  # noqa: E402
    MultiTimescaleMemory,
)
from brain_engine.self_learning.generation_tracker import (  # noqa: E402
    GenerationRecord,
    create_generation_tracker,
)
from brain_engine.ghidra_learning.batch_analyzer import (  # noqa: E402
    BatchAnalyzer,
)


def elapsed_ms(start: float) -> float:
    return (time.perf_counter() - start) * 1000.0


def mem_mb() -> float:
    import resource

    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0


# ---------------------------------------------------------------------------
# 1. CognitiveKnowledgeBase 대량 데이터 검색 벤치마크
# ---------------------------------------------------------------------------


def bench_kb_search(n_fragments: int = 50_000) -> dict[str, Any]:
    """지식 베이스 검색 성능 (역색인 + 삼진법 벡터)."""
    state_dir = Path(f"/tmp/bench_kb_{n_fragments}")
    shutil.rmtree(state_dir, ignore_errors=True)

    tokenizer = SubwordTokenizer(vocab_size=2000)
    sample_texts = [
        "도시 교통 체증을 줄이는 방안을 설계해야 한다.",
        "지민이가 학교에서 점심을 먹었어요.",
        "민수가 도서관에서 책을 읽었어요.",
        "대중교통 확충이 해결책 중 하나다.",
        "혼잡세는 저소득층에게 부담이 될 수 있다.",
        "인공지능이 의료 진단을 돕고 있다.",
        "자율주행차 기술이 발전하고 있다.",
        "기후 변화 대응이 시급한 과제다.",
    ]
    tokenizer.train(sample_texts)

    kb = CognitiveKnowledgeBase(tokenizer=tokenizer, d_model=64)

    # 대량 지식 조각 추가
    tags_pool = [
        {"교통", "체증", "도시", "문제"},
        {"대중교통", "확충", "해결책"},
        {"혼잡세", "저소득층", "부담", "모순"},
        {"인공지능", "의료", "진단"},
        {"자율주행", "기술", "발전"},
        {"기후", "변화", "대응", "과제"},
        {"학교", "점심", "학생"},
        {"도서관", "책", "독서"},
    ]
    types = ["problem", "solution", "contradiction", "resolution", "result", "process"]

    t0 = time.perf_counter()
    for i in range(n_fragments):
        frag = KnowledgeFragment(
            id=f"frag_{i:06d}",
            type=types[i % len(types)],
            content=f"지식 조각 {i}: 테스트 콘텐츠 {i % 100}",
            confidence=0.5 + (i % 5) / 10.0,
            source="observation",
            tags=tags_pool[i % len(tags_pool)],
        )
        kb.add_fragment(frag, source_text=frag.content)
    t_add = elapsed_ms(t0)

    # 검색 벤치마크
    queries = [
        "교통 체증 해결책",
        "인공지능 의료 진단",
        "학교 점심",
        "혼잡세 저소득층",
        "기후 변화 대응",
    ]

    # 1단계: 역색인 정확 매칭
    t0 = time.perf_counter()
    for q in queries:
        kb.search(q, top_k=10, min_confidence=0.3)
    t_search_exact = elapsed_ms(t0) / len(queries)

    # 2단계: 삼진법 벡터 퍼지 매칭 (결과 부족 시)
    t0 = time.perf_counter()
    for q in queries:
        kb.search(q, top_k=20, min_confidence=0.1)
    t_search_fuzzy = elapsed_ms(t0) / len(queries)

    # 통계
    stats = kb.get_stats() if hasattr(kb, "get_stats") else {}

    return {
        "n_fragments": n_fragments,
        "add_ms": round(t_add, 3),
        "add_per_frag_us": round(t_add * 1000 / n_fragments, 3),
        "search_exact_avg_ms": round(t_search_exact, 3),
        "search_fuzzy_avg_ms": round(t_search_fuzzy, 3),
        "total_entries": stats.get("total_entries", 0),
        "inverted_index_keywords": stats.get("inverted_index_keywords", 0),
        "rss_mb": round(mem_mb(), 3),
    }


# ---------------------------------------------------------------------------
# 2. MultiTimescaleMemory 대량 데이터 회상 벤치마크
# ---------------------------------------------------------------------------


def bench_memory_recall(n_items: int = 50_000) -> dict[str, Any]:
    """다중 시간축 기억 회상 성능."""
    state_dir = Path(f"/tmp/bench_mem_{n_items}")
    shutil.rmtree(state_dir, ignore_errors=True)

    mem = MultiTimescaleMemory(state_dir, stm_capacity=1000)

    t0 = time.perf_counter()
    for i in range(n_items):
        mem.store(
            f"경험 {i}: 테스트 내용 {i % 50}",
            source="bench",
            importance=0.5,
            tags=[f"tag{i % 20}"],
        )
    t_store = elapsed_ms(t0)

    # STM 회상 (최근 항목)
    t0 = time.perf_counter()
    for i in range(100):
        mem.recall(f"경험 {i % 1000}", top_k=5, include_stm=True, include_ltm=False)
    t_recall_stm = elapsed_ms(t0) / 100

    # LTM 회상 (의미 유사도 - 모든 노트 순회)
    t0 = time.perf_counter()
    for i in range(100):
        mem.recall(f"경험 {i % 1000}", top_k=5, include_stm=False, include_ltm=True)
    t_recall_ltm = elapsed_ms(t0) / 100

    stats = mem.get_stats()

    return {
        "n_items": n_items,
        "store_ms": round(t_store, 3),
        "store_per_item_us": round(t_store * 1000 / n_items, 3),
        "recall_stm_avg_ms": round(t_recall_stm, 3),
        "recall_ltm_avg_ms": round(t_recall_ltm, 3),
        "stm_count": stats.get("stm_count", 0),
        "ltm_count": stats.get("ltm_count", 0),
        "rss_mb": round(mem_mb(), 3),
    }


# ---------------------------------------------------------------------------
# 3. GenerationTracker 대량 데이터 벤치마크
# ---------------------------------------------------------------------------


def bench_generation_tracker(n_generations: int = 10_000) -> dict[str, Any]:
    """세대 버전 추적 성능."""
    state_dir = Path(f"/tmp/bench_gen_{n_generations}")
    shutil.rmtree(state_dir, ignore_errors=True)

    tracker = create_generation_tracker(state_dir)

    t0 = time.perf_counter()
    for i in range(n_generations):
        tracker.create_generation(
            version=f"v{i // 100}.{i % 100}",
            changes=[f"patch_{j}" for j in range(i % 5 + 1)],
            metrics={"confidence": 0.5 + (i % 5) / 10.0},
            parent=f"v{(i - 1) // 100}.{(i - 1) % 100}" if i > 0 else None,
        )
    t_create = elapsed_ms(t0)

    # 최신 세대 조회
    t0 = time.perf_counter()
    for _ in range(100):
        tracker.get_latest_generation()
    t_get_latest = elapsed_ms(t0) / 100

    # 세대 이력 조회
    t0 = time.perf_counter()
    tracker.get_generation_history(limit=1000)
    t_get_history = elapsed_ms(t0)

    stats = tracker.get_stats()

    return {
        "n_generations": n_generations,
        "create_ms": round(t_create, 3),
        "create_per_gen_us": round(t_create * 1000 / n_generations, 3),
        "get_latest_avg_us": round(t_get_latest * 1000, 3),
        "get_history_1000_ms": round(t_get_history, 3),
        "total_generations": stats.get("total_generations", 0),
        "rss_mb": round(mem_mb(), 3),
    }


# ---------------------------------------------------------------------------
# 4. BatchAnalyzer 대량 파일 벤치마크
# ---------------------------------------------------------------------------


def bench_batch_analyzer(n_files: int = 5_000) -> dict[str, Any]:
    """다중 파일 일괄 분석 성능."""
    state_dir = Path(f"/tmp/bench_batch_{n_files}")
    shutil.rmtree(state_dir, ignore_errors=True)

    analyzer = BatchAnalyzer(state_dir=state_dir)

    # 더미 파일 생성
    file_dir = Path(f"/tmp/bench_batch_files_{n_files}")
    shutil.rmtree(file_dir, ignore_errors=True)
    file_dir.mkdir(parents=True, exist_ok=True)

    dummy_content = b"\x00\x01\x02\x03" * 256  # 1KB dummy binary
    file_paths = []
    for i in range(n_files):
        p = file_dir / f"dummy_{i:06d}.bin"
        p.write_bytes(dummy_content)
        file_paths.append(str(p))

    t0 = time.perf_counter()
    job_id = analyzer.create_job(file_paths)
    t_create = elapsed_ms(t0)

    # 작업 실행 (순수 Python 디스어셈블러 사용)
    t0 = time.perf_counter()
    results = analyzer.run_job(job_id)
    t_run = elapsed_ms(t0)

    # 진행도 조회
    t0 = time.perf_counter()
    for _ in range(100):
        analyzer.get_job_progress(job_id)
    t_progress = elapsed_ms(t0) / 100

    stats = analyzer.get_stats()

    # 정리
    shutil.rmtree(file_dir, ignore_errors=True)

    return {
        "n_files": n_files,
        "create_job_ms": round(t_create, 3),
        "run_job_ms": round(t_run, 3),
        "run_per_file_us": round(t_run * 1000 / n_files, 3) if n_files > 0 else 0,
        "get_progress_avg_us": round(t_progress * 1000, 3),
        "results_count": len(results),
        "stats": stats,
        "rss_mb": round(mem_mb(), 3),
    }


# ---------------------------------------------------------------------------
# 5. 통합 대량 데이터 처리 벤치마크
# ---------------------------------------------------------------------------


def bench_integrated_large_scale(n_items: int = 20_000) -> dict[str, Any]:
    """통합 시스템 대량 데이터 처리 (KB + 메모리 + 세대 추적)."""
    state_dir = Path(f"/tmp/bench_integrated_{n_items}")
    shutil.rmtree(state_dir, ignore_errors=True)

    tokenizer = SubwordTokenizer(vocab_size=2000)
    tokenizer.train(["테스트 텍스트 샘플"] * 10)

    kb = CognitiveKnowledgeBase(tokenizer=tokenizer, d_model=64)
    mem = MultiTimescaleMemory(state_dir / "memory", stm_capacity=500)
    tracker = create_generation_tracker(state_dir / "generations")

    types = ["problem", "solution", "result", "process"]

    t0 = time.perf_counter()
    for i in range(n_items):
        # KB에 지식 조각 추가
        frag = KnowledgeFragment(
            id=f"int_frag_{i:06d}",
            type=types[i % len(types)],
            content=f"통합 테스트 조각 {i}",
            confidence=0.7,
            source="bench",
            tags={"통합", "테스트", f"그룹{i % 10}"},
        )
        kb.add_fragment(frag, source_text=frag.content)

        # 메모리에 경험 저장
        mem.store(f"경험 {i}", source="bench", importance=0.5)

        # 100개마다 세대 생성
        if i % 100 == 0:
            tracker.create_generation(
                version=f"v{i // 100}",
                changes=[f"change_{i}"],
                metrics={"items": i + 1},
            )

    t_total = elapsed_ms(t0)

    # 통합 검색
    t0 = time.perf_counter()
    kb_results = kb.search("통합 테스트", top_k=20, min_confidence=0.5)
    t_kb_search = elapsed_ms(t0)

    t0 = time.perf_counter()
    mem_results = mem.recall("경험", top_k=10, include_stm=True, include_ltm=True)
    t_mem_recall = elapsed_ms(t0)

    return {
        "n_items": n_items,
        "total_process_ms": round(t_total, 3),
        "total_per_item_us": round(t_total * 1000 / n_items, 3),
        "kb_search_ms": round(t_kb_search, 3),
        "kb_result_count": len(kb_results),
        "mem_recall_ms": round(t_mem_recall, 3),
        "mem_result_count": len(mem_results),
        "rss_mb": round(mem_mb(), 3),
    }


# ---------------------------------------------------------------------------
# 메인
# ---------------------------------------------------------------------------


def main() -> None:
    results: dict[str, Any] = {}

    print("=" * 70)
    print("대규모 데이터 성능 벤치마크 (CPU-only, 순수 Python)")
    print("=" * 70)

    # 1. KB 검색
    print("\n[1] CognitiveKnowledgeBase 검색 (50,000 조각)")
    results["kb_search"] = bench_kb_search(50_000)
    print(json.dumps(results["kb_search"], indent=2, ensure_ascii=False))

    # 2. 메모리 회상
    print("\n[2] MultiTimescaleMemory 회상 (50,000 항목)")
    results["memory_recall"] = bench_memory_recall(50_000)
    print(json.dumps(results["memory_recall"], indent=2, ensure_ascii=False))

    # 3. 세대 추적
    print("\n[3] GenerationTracker (10,000 세대)")
    results["generation_tracker"] = bench_generation_tracker(10_000)
    print(json.dumps(results["generation_tracker"], indent=2, ensure_ascii=False))

    # 4. 배치 분석기
    print("\n[4] BatchAnalyzer (5,000 파일)")
    results["batch_analyzer"] = bench_batch_analyzer(5_000)
    print(json.dumps(results["batch_analyzer"], indent=2, ensure_ascii=False))

    # 5. 통합 대량 처리
    print("\n[5] 통합 대량 데이터 처리 (20,000 항목)")
    results["integrated"] = bench_integrated_large_scale(20_000)
    print(json.dumps(results["integrated"], indent=2, ensure_ascii=False))

    # 결과 저장
    out_path = Path("/tmp/large_scale_benchmark.json")
    out_path.write_text(json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\n결과 저장: {out_path}")

    # 성능 임계값 검증 (외장 하드 CPU-only 환경 기준)
    print("\n" + "=" * 70)
    print("성능 임계값 검증 (대규모 데이터)")
    print("=" * 70)

    checks = [
        ("KB add_per_frag_us < 50", results["kb_search"]["add_per_frag_us"] < 50),
        ("KB search_exact_avg_ms < 100", results["kb_search"]["search_exact_avg_ms"] < 100),
        ("KB search_fuzzy_avg_ms < 200", results["kb_search"]["search_fuzzy_avg_ms"] < 200),
        ("Memory store_per_item_us < 50", results["memory_recall"]["store_per_item_us"] < 50),
        ("Memory recall_stm_avg_ms < 50", results["memory_recall"]["recall_stm_avg_ms"] < 50),
        ("GenTracker create_per_gen_us < 100", results["generation_tracker"]["create_per_gen_us"] < 100),
        ("BatchAnalyzer run_per_file_us < 200", results["batch_analyzer"]["run_per_file_us"] < 200),
        ("Integrated total_per_item_us < 200", results["integrated"]["total_per_item_us"] < 200),
        ("RSS memory < 500 MB", results["integrated"]["rss_mb"] < 500),
    ]

    all_pass = True
    for name, ok in checks:
        status = "PASS" if ok else "FAIL"
        if not ok:
            all_pass = False
        print(f"  [{status}] {name}")

    if all_pass:
        print("\n모든 성능 임계값 통과 (대규모 데이터 환경)")
    else:
        print("\n일부 임계값 미달성 - 최적화 필요")


if __name__ == "__main__":
    main()
