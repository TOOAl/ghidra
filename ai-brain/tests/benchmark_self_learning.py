#!/usr/bin/env python3
"""자기발전형 학습 모듈 CPU-only 프로파일링 / 메모리 사용량 측정.

이 스크립트는 순수 Python 환경에서 각 모듈의 처리 시간과 메모리 사용량을
측정하여 자원 효율성을 검증한다. 서버/외부 API를 사용하지 않으며,
GPU 없이 CPU만으로 실행 가능하다.

실행 방법:
    python tests/benchmark_self_learning.py
"""

from __future__ import annotations

import json
import shutil
import sys
import time
import tracemalloc
from pathlib import Path
from typing import Any

# 프로젝트 루트 경로 추가 (순수 Python import용)
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from brain_engine.self_learning import (  # noqa: E402
    DEFAULT_STM_CAPACITY,
    create_consolidator,
    create_homeostatic_plasticity,
    create_memory_system,
    create_meta_learner,
    create_neurogenesis,
    create_self_evaluator,
)

# ---------------------------------------------------------------------------
# 측정 유틸리티
# ---------------------------------------------------------------------------


def elapsed_ms(start: float) -> float:
    return (time.perf_counter() - start) * 1000.0


def mem_mb() -> float:
    """현재 프로세스 RSS 메모리 (MB)."""
    import resource

    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0


# ---------------------------------------------------------------------------
# 벤치마크: 각 모듈별 측정
# ---------------------------------------------------------------------------


def bench_memory(n_ops: int = 1000) -> dict:
    state_dir = Path("/tmp/bench_memory")

    shutil.rmtree(state_dir, ignore_errors=True)
    mem = create_memory_system(state_dir, stm_capacity=DEFAULT_STM_CAPACITY)

    t0 = time.perf_counter()
    for i in range(n_ops):
        mem.store(f"경험 {i}", source="bench", importance=0.5, tags=["t"])
    t_store = elapsed_ms(t0)

    t0 = time.perf_counter()
    for i in range(min(n_ops, 100)):
        mem.recall(f"경험 {i % 50}", top_k=5)
    t_recall = elapsed_ms(t0)

    t0 = time.perf_counter()
    mem.consolidate()
    t_consolidate = elapsed_ms(t0)

    stats = mem.get_stats()
    return {
        "n_ops": n_ops,
        "store_ms": round(t_store, 3),
        "store_per_op_us": round(t_store * 1000 / n_ops, 3),
        "recall_ms": round(t_recall, 3),
        "consolidate_ms": round(t_consolidate, 3),
        "stm_count": stats["stm_count"],
        "stm_capacity": stats["stm_capacity"],
        "consolidation_count": stats["consolidation_count"],
    }


def bench_consolidator(n_ops: int = 500) -> dict:
    state_dir = Path("/tmp/bench_consolidator")

    shutil.rmtree(state_dir, ignore_errors=True)
    cons = create_consolidator(state_dir, wake_threshold=25)

    t0 = time.perf_counter()
    for i in range(n_ops):
        cons.wake_experience(
            f"경험 {i}", source="bench", importance=0.5 + (i % 10) / 20.0
        )
    t_wake = elapsed_ms(t0)

    status = cons.get_cycle_status()
    return {
        "n_ops": n_ops,
        "wake_ms": round(t_wake, 3),
        "wake_per_op_us": round(t_wake * 1000 / n_ops, 3),
        "total_wake_items": status["total_wake_items"],
        "total_sleep_items": status["total_sleep_items"],
        "cycle_count": status["cycle_count"],
    }


def bench_neurogenesis(n_ops: int = 500) -> dict:
    state_dir = Path("/tmp/bench_neurogenesis")

    shutil.rmtree(state_dir, ignore_errors=True)
    neuro = create_neurogenesis(state_dir, max_cells=50)

    concepts = ["감정", "인식", "판단", "기억", "언어"]
    t0 = time.perf_counter()
    for i in range(n_ops):
        neuro.learn(
            concept_name=concepts[i % len(concepts)],
            input_features={"f1": 0.8, "f2": 0.3},
            outcome="success" if i % 3 != 0 else "failure",
            confidence=0.8,
        )
    t_learn = elapsed_ms(t0)

    t0 = time.perf_counter()
    neuro.ensemble_predict("감정", top_k=3)
    t_predict = elapsed_ms(t0)

    stats = neuro.get_stats()
    return {
        "n_ops": n_ops,
        "learn_ms": round(t_learn, 3),
        "learn_per_op_us": round(t_learn * 1000 / n_ops, 3),
        "predict_ms": round(t_predict, 3),
        "total_cells": stats["total_cells"],
        "frozen_cells": stats["frozen_cells"],
        "avg_confidence": stats["avg_confidence"],
    }


def bench_meta_learner(n_ops: int = 300) -> dict:
    state_dir = Path("/tmp/bench_meta")

    shutil.rmtree(state_dir, ignore_errors=True)
    meta = create_meta_learner(state_dir)

    t0 = time.perf_counter()
    for _i in range(n_ops):
        meta.adapt_few_shot(
            task_type="sentiment",
            support_examples=[
                {"outcome": "success", "confidence": 0.8},
                {"outcome": "failure", "confidence": 0.3},
            ],
            current_params={
                "learning_rate": 0.1,
                "confidence_threshold": 0.5,
                "adaptation_rate": 0.2,
                "memory_weight": 0.5,
                "exploration_rate": 0.1,
            },
        )
    t_adapt = elapsed_ms(t0)

    stats = meta.get_stats()
    return {
        "n_ops": n_ops,
        "adapt_ms": round(t_adapt, 3),
        "adapt_per_op_us": round(t_adapt * 1000 / n_ops, 3),
        "total_adaptations": stats["total_adaptations"],
        "meta_update_count": stats["meta_update_count"],
    }


def bench_self_evaluator(n_ops: int = 500) -> dict:
    state_dir = Path("/tmp/bench_eval")

    shutil.rmtree(state_dir, ignore_errors=True)
    ev = create_self_evaluator(state_dir, performance_window=20)

    t0 = time.perf_counter()
    for i in range(n_ops):
        ev.record_inference(
            confidence=0.5 + (i % 5) / 10.0,
            latency_ms=5.0 + (i % 10),
            error=(i % 7 == 0),
            feedback="correct" if i % 3 != 0 else "incorrect",
        )
    t_record = elapsed_ms(t0)

    t0 = time.perf_counter()
    suggestions = ev.suggest_improvements(
        memory_stats={"stm_count": 90, "stm_capacity": 100}
    )
    t_suggest = elapsed_ms(t0)

    stats = ev.get_stats()
    return {
        "n_ops": n_ops,
        "record_ms": round(t_record, 3),
        "record_per_op_us": round(t_record * 1000 / n_ops, 3),
        "suggest_ms": round(t_suggest, 3),
        "total_inferences": stats["total_inferences"],
        "suggestions": len(suggestions),
    }


def bench_homeostasis(n_ops: int = 500) -> dict:
    state_dir = Path("/tmp/bench_homeo")

    shutil.rmtree(state_dir, ignore_errors=True)
    hp = create_homeostatic_plasticity(state_dir)

    # 시냅스 추가
    for i in range(n_ops // 2):
        hp.add_synapse(
            f"exc_{i % 20}", f"inh_{i % 10}", "excitatory", initial_weight=0.5
        )
        hp.add_synapse(
            f"inh_{i % 10}", f"exc_{i % 20}", "inhibitory", initial_weight=-0.5
        )

    # 뉴런 활동 설정
    for i in range(20):
        hp.set_neuron_activity(f"exc_{i}", 5.0 + (i % 5))
        hp.set_neuron_activity(f"inh_{i}", 10.0 + (i % 3))

    t0 = time.perf_counter()
    for _ in range(n_ops // 2):
        hp.hebbian_update("exc_0", "inh_0")
        hp.homeostatic_adjust()
    t_adjust = elapsed_ms(t0)

    stability = hp.get_network_stability()
    stats = hp.get_stats()
    return {
        "n_ops": n_ops,
        "adjust_ms": round(t_adjust, 3),
        "adjust_per_op_us": round(t_adjust * 1000 / (n_ops // 2), 3),
        "total_synapses": stats["total_synapses"],
        "stability_score": stability["stability_score"],
        "ei_ratio_avg": stats["ei_ratio_avg"],
        "setpoint_adaptations": stats["setpoint_adaptations"],
    }


# ---------------------------------------------------------------------------
# 통합 루프 벤치마크 (5층 아키텍처 연동)
# ---------------------------------------------------------------------------


def bench_integrated_loop(n_ops: int = 1000) -> dict:
    """모든 6개 모듈을 연동한 자기발전형 학습 루프 벤치마크."""
    state_dir = Path("/tmp/bench_integrated")

    shutil.rmtree(state_dir, ignore_errors=True)

    mem = create_memory_system(state_dir)
    cons = create_consolidator(state_dir)
    neuro = create_neurogenesis(state_dir)
    meta = create_meta_learner(state_dir)
    ev = create_self_evaluator(state_dir)
    hp = create_homeostatic_plasticity(state_dir)

    concepts = ["감정", "인식", "판단", "기억", "언어"]
    t0 = time.perf_counter()

    for i in range(n_ops):
        # 1. 기억 저장
        mem.store(
            f"경험 {i}",
            source="integrated",
            importance=0.5 + (i % 5) / 10.0,
            tags=["bench"],
        )

        # 2. 위-수면 통합 (자동)
        cons.wake_experience(
            f"경험 {i}",
            source="integrated",
            importance=0.5 + (i % 5) / 10.0,
        )

        # 3. 개념 세포 학습
        neuro.learn(
            concept_name=concepts[i % len(concepts)],
            input_features={"f": 0.8},
            outcome="success" if i % 4 != 0 else "failure",
            confidence=0.8,
        )

        # 4. 메타학습 (10회마다)
        if i % 10 == 0:
            meta.adapt_few_shot(
                task_type="sentiment",
                support_examples=[{"outcome": "success", "confidence": 0.8}],
                current_params={
                    "learning_rate": 0.1,
                    "confidence_threshold": 0.5,
                    "adaptation_rate": 0.2,
                    "memory_weight": 0.5,
                    "exploration_rate": 0.1,
                },
            )

        # 5. 홈스타시스 (20회마다)
        if i % 20 == 0:
            hp.set_neuron_activity("exc_0", 5.0)
            hp.set_neuron_activity("inh_0", 10.0)
            hp.homeostatic_adjust()

        # 6. 자기 평가 (성능 윈도우마다 자동 스냅샷)
        ev.record_inference(
            confidence=0.6 + (i % 4) / 10.0,
            latency_ms=3.0,
            error=(i % 10 == 0),
            feedback="correct" if i % 3 != 0 else "incorrect",
        )

    t_total = elapsed_ms(t0)

    # 최종 상태 수집
    mem_stats = mem.get_stats()
    cons_status = cons.get_cycle_status()
    neuro_stats = neuro.get_stats()
    meta_stats = meta.get_stats()
    ev_stats = ev.get_stats()
    hp_stats = hp.get_stats()
    stability = hp.get_network_stability()

    return {
        "n_ops": n_ops,
        "total_ms": round(t_total, 3),
        "total_per_op_us": round(t_total * 1000 / n_ops, 3),
        "memory": {
            "stm_count": mem_stats["stm_count"],
            "consolidation_count": mem_stats["consolidation_count"],
        },
        "consolidator": {
            "total_wake_items": cons_status["total_wake_items"],
            "total_sleep_items": cons_status["total_sleep_items"],
        },
        "neurogenesis": {
            "total_cells": neuro_stats["total_cells"],
            "frozen_cells": neuro_stats["frozen_cells"],
        },
        "meta_learner": {
            "total_adaptations": meta_stats["total_adaptations"],
        },
        "self_evaluator": {
            "total_inferences": ev_stats["total_inferences"],
        },
        "homeostasis": {
            "total_synapses": hp_stats["total_synapses"],
            "stability_score": stability["stability_score"],
        },
    }


# ---------------------------------------------------------------------------
# 메모리 사용량 측정 (tracemalloc)
# ---------------------------------------------------------------------------


def measure_memory_integrated(n_ops: int = 2000) -> dict:
    state_dir = Path("/tmp/bench_mem_integrated")

    shutil.rmtree(state_dir, ignore_errors=True)

    tracemalloc.start()
    mem = create_memory_system(state_dir)
    cons = create_consolidator(state_dir)
    neuro = create_neurogenesis(state_dir)
    create_meta_learner(state_dir)
    ev = create_self_evaluator(state_dir)
    hp = create_homeostatic_plasticity(state_dir)

    concepts = ["감정", "인식", "판단", "기억", "언어"]
    for i in range(n_ops):
        mem.store(f"경험 {i}", source="bench", importance=0.5)
        cons.wake_experience(f"경험 {i}", source="bench", importance=0.5)
        neuro.learn(
            concept_name=concepts[i % len(concepts)],
            input_features={"f": 0.8},
            outcome="success",
            confidence=0.8,
        )
        ev.record_inference(confidence=0.7, latency_ms=2.0, feedback="correct")
        if i % 20 == 0:
            hp.homeostatic_adjust()

    current, peak = tracemalloc.get_traced_memory()
    tracemalloc.stop()

    return {
        "n_ops": n_ops,
        "tracemalloc_current_bytes": current,
        "tracemalloc_peak_bytes": peak,
        "tracemalloc_peak_mb": round(peak / 1024 / 1024, 3),
        "rss_mb": round(mem_mb(), 3),
    }


# ---------------------------------------------------------------------------
# 메인
# ---------------------------------------------------------------------------


def main() -> None:
    results: dict[str, Any] = {}

    print("=" * 60)
    print("자기발전형 학습 모듈 CPU-only 프로파일링")
    print("=" * 60)

    print("\n[1] MultiTimescaleMemory (300 ops)")
    results["memory"] = bench_memory(300)
    print(json.dumps(results["memory"], indent=2, ensure_ascii=False))

    print("\n[2] WakeSleepConsolidator (200 ops)")
    results["consolidator"] = bench_consolidator(200)
    print(json.dumps(results["consolidator"], indent=2, ensure_ascii=False))

    print("\n[3] ConceptCellNeurogenesis (200 ops)")
    results["neurogenesis"] = bench_neurogenesis(200)
    print(json.dumps(results["neurogenesis"], indent=2, ensure_ascii=False))

    print("\n[4] MetaLearner (100 ops)")
    results["meta_learner"] = bench_meta_learner(100)
    print(json.dumps(results["meta_learner"], indent=2, ensure_ascii=False))

    print("\n[5] SelfEvaluator (200 ops)")
    results["self_evaluator"] = bench_self_evaluator(200)
    print(json.dumps(results["self_evaluator"], indent=2, ensure_ascii=False))

    print("\n[6] HomeostaticPlasticity (200 ops)")
    results["homeostasis"] = bench_homeostasis(200)
    print(json.dumps(results["homeostasis"], indent=2, ensure_ascii=False))

    print("\n[7] 통합 루프 (300 ops, 6개 모듈 연동)")
    results["integrated"] = bench_integrated_loop(300)
    print(json.dumps(results["integrated"], indent=2, ensure_ascii=False))

    print("\n[8] 메모리 사용량 측정 (500 ops, 통합 루프)")
    results["memory_usage"] = measure_memory_integrated(500)
    print(json.dumps(results["memory_usage"], indent=2, ensure_ascii=False))

    # 결과 파일 저장
    out_path = Path("/tmp/self_learning_benchmark.json")
    out_path.write_text(
        json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(f"\n결과 저장: {out_path}")

    # 성능 임계값 검증 (CPU-only 환경 기준)
    print("\n" + "=" * 60)
    print("성능 임계값 검증")
    print("=" * 60)
    checks = [
        ("memory store_per_op_us < 100", results["memory"]["store_per_op_us"] < 100),
        ("memory recall_ms < 500", results["memory"]["recall_ms"] < 500),
        ("consolidator wake_per_op_us < 200", results["consolidator"]["wake_per_op_us"] < 200),
        ("neurogenesis learn_per_op_us < 200", results["neurogenesis"]["learn_per_op_us"] < 200),
        ("meta_learner adapt_per_op_us < 500", results["meta_learner"]["adapt_per_op_us"] < 500),
        ("self_evaluator record_per_op_us < 100", results["self_evaluator"]["record_per_op_us"] < 100),
        ("homeostasis adjust_per_op_us < 200", results["homeostasis"]["adjust_per_op_us"] < 200),
        ("integrated total_per_op_us < 1000", results["integrated"]["total_per_op_us"] < 1000),
        ("memory peak_mb < 100", results["memory_usage"]["tracemalloc_peak_mb"] < 100),
    ]
    all_pass = True
    for name, ok in checks:
        status = "PASS" if ok else "FAIL"
        if not ok:
            all_pass = False
        print(f"  [{status}] {name}")

    if all_pass:
        print("\n모든 성능 임계값 통과 (CPU-only 환경)")
    else:
        print("\n일부 임계값 미달성 - 최적화 필요")


if __name__ == "__main__":
    from typing import Any

    main()
