#!/usr/bin/env python3
"""
Phase 5 성능 벤치마크 스크립트

외장하드 독립 실행형 .sbrain 추론, Wiki RAG, 피드백 루프의 성능을 측정한다.

측정 항목:
  - 모델 로딩 시간
  - 추론 지연 시간 (감성/실체/자연어추론/전체)
  - Wiki RAG 검색 지연 시간
  - 피드백 제출 지연 시간
  - 모델 파일 크기
  - 초당 추론 처리량 (Throughput)

사용 예:
    python scripts/benchmark_phase5.py
    python scripts/benchmark_phase5.py --model models/core_ability_coding_int4.sbrain --iterations 100
    python scripts/benchmark_phase5.py --json --output benchmark_results.json
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any

# 상위 디렉토리를 sys.path에 추가
_PIPELINE_ROOT = Path(__file__).resolve().parent.parent
if str(_PIPELINE_ROOT) not in sys.path:
    sys.path.insert(0, str(_PIPELINE_ROOT))

from brain_engine.feedback_loop import (  # noqa: E402
    FEEDBACK_CORRECT,
    create_feedback_pipeline,
)
from brain_engine.wiki_rag import (  # noqa: E402
    create_wiki_rag,
)
from scripts.run_sbrain_inference import (  # noqa: E402
    LocalInferenceEngine,
)

# ---------------------------------------------------------------------------
# 벤치마크 유틸리티
# ---------------------------------------------------------------------------


def _measure_latency(func, iterations: int, warmup: int = 3) -> dict[str, float]:
    """함수의 평균/최소/최대 지연 시간을 측정한다.

    Args:
        func: 측정할 함수 (인자 없음)
        iterations: 측정 반복 횟수
        warmup: 워밍업 실행 횟수 (결과에서 제외)

    Returns:
        dict: min_ms, max_ms, avg_ms, total_ms, iterations
    """
    # 워밍업
    for _ in range(warmup):
        func()

    latencies: list[float] = []
    for _ in range(iterations):
        start = time.perf_counter()
        func()
        latencies.append((time.perf_counter() - start) * 1000.0)  # ms

    total_ms = sum(latencies)
    return {
        "min_ms": round(min(latencies), 4),
        "max_ms": round(max(latencies), 4),
        "avg_ms": round(total_ms / len(latencies), 4),
        "total_ms": round(total_ms, 4),
        "iterations": iterations,
    }


def _measure_throughput(func, duration_sec: float = 5.0) -> dict[str, Any]:
    """지정된 시간 동안 함수 호출 횟수를 측정한다.

    Args:
        func: 측정할 함수 (인자 없음)
        duration_sec: 측정 시간 (초)

    Returns:
        dict: count, duration_sec, throughput_per_sec
    """
    start = time.perf_counter()
    count = 0
    while time.perf_counter() - start < duration_sec:
        func()
        count += 1
    actual_duration = time.perf_counter() - start
    return {
        "count": count,
        "duration_sec": round(actual_duration, 4),
        "throughput_per_sec": round(count / actual_duration, 2),
    }


# ---------------------------------------------------------------------------
# 벤치마크 실행
# ---------------------------------------------------------------------------


def benchmark_model_loading(model_path: Path, iterations: int = 5) -> dict[str, Any]:
    """모델 로딩 시간 벤치마크."""

    def load():
        LocalInferenceEngine(model_path=model_path, lang="ko")

    result = _measure_latency(load, iterations)
    result["model_path"] = str(model_path)
    result["file_size_bytes"] = model_path.stat().st_size
    result["file_size_mb"] = round(model_path.stat().st_size / (1024 * 1024), 4)
    return result


def benchmark_inference(
    engine: LocalInferenceEngine,
    iterations: int = 100,
) -> dict[str, Any]:
    """추론 지연 시간 벤치마크."""
    results: dict[str, Any] = {}

    # 감성 분석
    results["sentiment"] = _measure_latency(
        lambda: engine.infer_sentiment("오늘 날씨가 정말 좋네요"),
        iterations,
    )

    # NLI
    results["nli"] = _measure_latency(
        lambda: engine.infer_nli(
            premise="날씨가 맑습니다",
            hypothesis="외출하기 좋은 날입니다",
        ),
        iterations,
    )

    # 엔티티 추출
    results["entity"] = _measure_latency(
        lambda: engine.infer_entity("오늘 도서관에서 공부합니다"),
        iterations,
    )

    # 전체 태스크
    results["all"] = _measure_latency(
        lambda: engine.infer_all(
            text="오늘 날씨가 좋네요",
            premise="날씨가 맑습니다",
            hypothesis="외출하기 좋습니다",
        ),
        iterations,
    )

    # Throughput (감성 분석 기준)
    results["throughput_sentiment_per_sec"] = _measure_throughput(
        lambda: engine.infer_sentiment("처리량 측정 테스트")
    )

    return results


def benchmark_wiki_rag(
    vault_dir: Path,
    state_dir: Path,
    iterations: int = 50,
) -> dict[str, Any]:
    """Wiki RAG 검색 벤치마크."""
    rag = create_wiki_rag(vault_dir=vault_dir, state_dir=state_dir)

    results: dict[str, Any] = {}

    # 의미 검색
    results["search"] = _measure_latency(
        lambda: rag.retrieve("양자화 모델", top_k=5),
        iterations,
    )

    # 통계 조회
    results["stats"] = _measure_latency(
        lambda: rag.get_stats(),
        iterations,
    )

    # 컨텍스트 포맷팅
    search_results = rag.retrieve("양자화", top_k=3)
    results["format_context"] = _measure_latency(
        lambda: rag.format_context(search_results, max_chars=500),
        iterations,
    )

    # 프롬프트 구성
    context_str = rag.format_context(search_results, max_chars=500)
    results["build_prompt"] = _measure_latency(
        lambda: rag.build_prompt(
            user_query="양자화란 무엇인가요?",
            context=context_str,
        ),
        iterations,
    )

    # Vault 통계
    results["vault_stats"] = rag.get_stats()

    return results


def benchmark_feedback_loop(
    state_dir: Path,
    iterations: int = 100,
) -> dict[str, Any]:
    """피드백 루프 벤치마크."""
    store, collector, trigger = create_feedback_pipeline(state_dir=state_dir)

    results: dict[str, Any] = {}

    # 피드백 제출
    results["submit"] = _measure_latency(
        lambda: collector.submit(
            input_text="피드백 벤치마크 입력",
            task="sentiment",
            prediction={"label": "positive", "confidence": 0.85},
            user_feedback=FEEDBACK_CORRECT,
            confidence=0.85,
        ),
        iterations,
    )

    # 통계 조회
    results["stats"] = _measure_latency(
        lambda: collector.get_collector_stats(),
        iterations,
    )

    # 트리거 상태
    results["trigger_status"] = _measure_latency(
        lambda: trigger.get_trigger_status(),
        iterations,
    )

    # 피드백 저장소 통계
    results["store_stats"] = store.get_stats()

    return results


def benchmark_full_pipeline(
    model_path: Path,
    vault_dir: Path,
    state_dir: Path,
    iterations: int = 20,
) -> dict[str, Any]:
    """전체 Phase 5 파이프라인 엔드투엔드 벤치마크."""
    engine = LocalInferenceEngine(model_path=model_path, lang="ko")
    rag = create_wiki_rag(vault_dir=vault_dir, state_dir=state_dir)
    store, collector, trigger = create_feedback_pipeline(state_dir=state_dir)

    def full_pipeline():
        # 1. 추론
        inference_result = engine.infer_sentiment("엔드투엔드 벤치마크 입력")
        # 2. 위키 검색
        wiki_results = rag.retrieve("양자화", top_k=3)
        wiki_context = rag.format_context(wiki_results, max_chars=500)
        # 3. 피드백 제출
        collector.submit(
            input_text="엔드투엔드 벤치마크 입력",
            task="sentiment",
            prediction=inference_result,
            user_feedback=FEEDBACK_CORRECT,
            confidence=inference_result.get("confidence", 0.0),
        )
        return {
            "inference": inference_result,
            "wiki_count": len(wiki_results),
            "context_len": len(wiki_context),
        }

    result = _measure_latency(full_pipeline, iterations)
    result["pipeline_steps"] = ["inference", "wiki_search", "feedback_submit"]
    return result


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def _build_parser() -> Any:
    parser = argparse.ArgumentParser(
        description="Phase 5 성능 벤치마크 스크립트"
    )
    parser.add_argument(
        "--model",
        type=Path,
        default=Path("models/core_ability_coding_int4.sbrain"),
        help=".sbrain 모델 파일 경로",
    )
    parser.add_argument(
        "--vault",
        type=Path,
        default=Path("vault"),
        help="vault 루트 디렉토리",
    )
    parser.add_argument(
        "--state",
        type=Path,
        default=Path("ai-brain/state"),
        help="상태 파일 디렉토리",
    )
    parser.add_argument(
        "--iterations",
        type=int,
        default=100,
        help="측정 반복 횟수 (기본: 100)",
    )
    parser.add_argument(
        "--json",
        action="store_true",
        help="JSON 형식으로 출력",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=None,
        help="결과를 저장할 JSON 파일 경로",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = _build_parser()
    args = parser.parse_args(argv)

    if not args.model.exists():
        print(f"오류: 모델 파일이 존재하지 않습니다: {args.model}", file=sys.stderr)
        return 1

    results: dict[str, Any] = {
        "benchmark_at": time.time(),
        "model": str(args.model),
        "iterations": args.iterations,
    }

    print("=" * 60)
    print("Phase 5 성능 벤치마크 시작")
    print("=" * 60)

    # 1. 모델 로딩
    print("\n[1/5] 모델 로딩 벤치마크...")
    results["model_loading"] = benchmark_model_loading(args.model, args.iterations)
    print(f"  평균 로딩 시간: {results['model_loading']['avg_ms']:.2f} ms")
    print(f"  모델 크기: {results['model_loading']['file_size_mb']:.2f} MB")

    # 2. 추론
    print("\n[2/5] 추론 벤치마크...")
    engine = LocalInferenceEngine(model_path=args.model, lang="ko")
    results["inference"] = benchmark_inference(engine, args.iterations)
    for task, bench in results["inference"].items():
        if task == "throughput_sentiment_per_sec":
            continue
        print(f"  {task}: 평균 {bench['avg_ms']:.2f} ms/회")

    # 3. Wiki RAG
    print("\n[3/5] Wiki RAG 벤치마크...")
    results["wiki_rag"] = benchmark_wiki_rag(
        args.vault, args.state, args.iterations
    )
    for op, bench in results["wiki_rag"].items():
        if op == "vault_stats":
            continue
        print(f"  {op}: 평균 {bench['avg_ms']:.2f} ms/회")

    # 4. 피드백 루프
    print("\n[4/5] 피드백 루프 벤치마크...")
    results["feedback_loop"] = benchmark_feedback_loop(
        args.state, args.iterations
    )
    for op, bench in results["feedback_loop"].items():
        if op == "store_stats":
            continue
        print(f"  {op}: 평균 {bench['avg_ms']:.2f} ms/회")

    # 5. 전체 파이프라인
    print("\n[5/5] 전체 파이프라인 엔드투엔드 벤치마크...")
    results["full_pipeline"] = benchmark_full_pipeline(
        args.model, args.vault, args.state, max(5, args.iterations // 5)
    )
    print(f"  전체 파이프라인: 평균 {results['full_pipeline']['avg_ms']:.2f} ms/회")

    print("\n" + "=" * 60)
    print("벤치마크 완료")
    print("=" * 60)

    # JSON 출력
    if args.json:
        output_text = json.dumps(results, ensure_ascii=False, indent=2)
        if args.output:
            args.output.parent.mkdir(parents=True, exist_ok=True)
            args.output.write_text(output_text, encoding="utf-8")
            print(f"\n결과 저장: {args.output}")
        else:
            print("\n" + output_text)

    return 0


if __name__ == "__main__":
    raise SystemExit(main())

__all__ = [
    "benchmark_model_loading",
    "benchmark_inference",
    "benchmark_wiki_rag",
    "benchmark_feedback_loop",
    "benchmark_full_pipeline",
    "main",
]
