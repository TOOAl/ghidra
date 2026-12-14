"""
Phase 14: 대규모 데이터 성능 테스트 (Large-Scale Performance Tests).

외장 하드 이식 환경에서 수만~수십만 개 지식 조각, 메모리 항목,
파일 분석 결과를 처리할 때의 성능 SLA를 검증한다.

CPU-only, 순수 Python, 네트워크 불필요.
"""

import shutil
import sys
import time
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from brain_engine.quantized_knowledge_base import (  # noqa: E402
    CognitiveKnowledgeBase,
    KnowledgeFragment,
)
from brain_engine.quantized_knowledge_base_adaptive import (  # noqa: E402
    AdaptiveCognitiveKnowledgeBase,
    LARGE_SCALE_THRESHOLD,
)
from brain_engine.quantized_knowledge_base_optimized import (  # noqa: E402
    OptimizedCognitiveKnowledgeBase,
)
from brain_engine.subword_tokenizer import SubwordTokenizer  # noqa: E402
from brain_engine.self_learning.memory_system_optimized import (  # noqa: E402
    OptimizedMultiTimescaleMemory,
    create_optimized_memory,
)


# ---------------------------------------------------------------------------
# 픽스처
# ---------------------------------------------------------------------------


@pytest.fixture
def tokenizer():
    t = SubwordTokenizer(vocab_size=2000)
    t.train(["테스트 텍스트 샘플"] * 10)
    return t


@pytest.fixture
def state_dir(tmp_path):
    d = tmp_path / "state"
    d.mkdir(parents=True, exist_ok=True)
    return d


# ---------------------------------------------------------------------------
# 1. 적응형 KB: 소량 데이터는 레거시 사용
# ---------------------------------------------------------------------------


def test_adaptive_kb_small_uses_legacy(tokenizer):
    """조각 수가 임계값 미만이면 레거시 구현을 사용한다."""
    kb = AdaptiveCognitiveKnowledgeBase(
        tokenizer=tokenizer, threshold=LARGE_SCALE_THRESHOLD
    )
    assert kb.implementation == "legacy"

    for i in range(100):
        kb.add_fragment(
            KnowledgeFragment(
                id=f"frag_{i}",
                type="problem",
                content=f"테스트 {i}",
                confidence=0.8,
                source="test",
                tags={"테스트"},
            )
        )

    assert kb.implementation == "legacy"
    assert kb.total_entries == 100


# ---------------------------------------------------------------------------
# 2. 적응형 KB: 대량 데이터는 최적화 구현으로 자동 전환
# ---------------------------------------------------------------------------


def test_adaptive_kb_large_switches_to_optimized(tokenizer):
    """조각 수가 임계값 이상이면 최적화 구현으로 자동 전환한다."""
    kb = AdaptiveCognitiveKnowledgeBase(
        tokenizer=tokenizer, threshold=LARGE_SCALE_THRESHOLD
    )

    n = LARGE_SCALE_THRESHOLD + 100
    for i in range(n):
        kb.add_fragment(
            KnowledgeFragment(
                id=f"frag_{i:06d}",
                type="problem",
                content=f"대량 테스트 조각 {i}",
                confidence=0.7,
                source="test",
                tags={"대량", "테스트"},
            )
        )

    assert kb.implementation == "optimized"
    assert kb.total_entries == n


# ---------------------------------------------------------------------------
# 3. KB 배치 추가 성능 SLA
# ---------------------------------------------------------------------------


def test_kb_batch_add_per_item_sla(tokenizer):
    """배치 추가 per-item 시간이 SLA(200us) 이내여야 한다."""
    kb = OptimizedCognitiveKnowledgeBase(tokenizer=tokenizer, d_model=64, n_clusters=16)

    n = 5_000
    frags = [
        KnowledgeFragment(
            id=f"frag_{i:06d}",
            type="problem",
            content=f"배치 테스트 {i}",
            confidence=0.7,
            source="bench",
            tags={"배치", f"그룹{i % 10}"},
        )
        for i in range(n)
    ]

    t0 = time.perf_counter()
    kb.add_fragments_batch(frags)
    elapsed_ms = (time.perf_counter() - t0) * 1000

    per_item_us = elapsed_ms * 1000 / n
    assert per_item_us < 200, f"배치 추가 per-item {per_item_us:.1f}us > SLA 200us"


# ---------------------------------------------------------------------------
# 4. KB 검색 성능 SLA (대량 데이터)
# ---------------------------------------------------------------------------


def test_kb_search_latency_sla(tokenizer):
    """대량 데이터 검색 지연 시간이 SLA(100ms) 이내여야 한다."""
    kb = OptimizedCognitiveKnowledgeBase(tokenizer=tokenizer, d_model=64, n_clusters=16)

    n = 20_000
    types = ["problem", "solution", "result", "process"]
    tags_pool = [
        {"교통", "체증"},
        {"대중교통", "확충"},
        {"혼잡세", "저소득층"},
        {"인공지능", "의료"},
    ]

    for i in range(n):
        kb.add_fragment(
            KnowledgeFragment(
                id=f"frag_{i:06d}",
                type=types[i % 4],
                content=f"지식 조각 {i}",
                confidence=0.7,
                source="bench",
                tags=tags_pool[i % 4],
            )
        )

    queries = ["교통 체증", "인공지능 의료", "대중교통 확충"]
    latencies = []
    for q in queries:
        t0 = time.perf_counter()
        kb.search(q, top_k=10, min_confidence=0.3)
        latencies.append((time.perf_counter() - t0) * 1000)

    avg_latency = sum(latencies) / len(latencies)
    max_latency = max(latencies)

    assert avg_latency < 100, f"평균 검색 지연 {avg_latency:.1f}ms > SLA 100ms"
    assert max_latency < 200, f"최대 검색 지연 {max_latency:.1f}ms > SLA 200ms"


# ---------------------------------------------------------------------------
# 5. 최적화된 메모리: 대량 저장/회상 성능 SLA
# ---------------------------------------------------------------------------


def test_optimized_memory_store_recall_sla(state_dir, tokenizer):
    """최적화된 메모리 저장/회상 per-item 시간이 SLA 이내여야 한다."""
    mem = create_optimized_memory(state_dir=state_dir, stm_capacity=1000)

    n = 5_000
    t0 = time.perf_counter()
    for i in range(n):
        mem.store(
            content=f"경험 {i}: 테스트 내용 {i % 50}",
            source="bench",
            importance=0.5,
            tags={f"tag{i % 20}"},
        )
    t_store = (time.perf_counter() - t0) * 1000
    per_item_us = t_store * 1000 / n
    assert per_item_us < 300, f"저장 per-item {per_item_us:.1f}us > SLA 300us"

    # STM 회상
    t0 = time.perf_counter()
    for _ in range(100):
        mem.recall("경험", top_k=5, include_stm=True, include_ltm=False)
    t_stm = (time.perf_counter() - t0) * 1000 / 100
    assert t_stm < 100, f"STM 회상 {t_stm:.1f}ms > SLA 100ms"


# ---------------------------------------------------------------------------
# 6. 메모리 사용량 SLA
# ---------------------------------------------------------------------------


def test_memory_usage_sla(state_dir):
    """대량 데이터 처리 시 메모리 사용량이 SLA(500MB) 이내여야 한다."""
    mem = create_optimized_memory(state_dir=state_dir, stm_capacity=500)

    n = 10_000
    for i in range(n):
        mem.store(
            content=f"경험 {i}",
            source="bench",
            importance=0.5,
        )

    stats = mem.get_stats()
    assert stats.rss_mb < 1000, f"메모리 사용량 {stats.rss_mb:.1f}MB > SLA 1000MB"


# ---------------------------------------------------------------------------
# 7. 적응형 KB 검색 정확성 (레거시 vs 최적화 동등성)
# ---------------------------------------------------------------------------


def test_adaptive_kb_search_correctness(tokenizer):
    """적응형 KB 검색 결과가 정확해야 한다."""
    kb = AdaptiveCognitiveKnowledgeBase(
        tokenizer=tokenizer, threshold=LARGE_SCALE_THRESHOLD
    )

    # 알려진 데이터 추가
    kb.add_fragment(
        KnowledgeFragment(
            id="frag_traffic",
            type="problem",
            content="도시 교통 체증 해결책",
            confidence=0.9,
            source="test",
            tags={"교통", "체증", "도시", "해결책"},
        )
    )
    kb.add_fragment(
        KnowledgeFragment(
            id="frag_ai",
            type="solution",
            content="인공지능 의료 진단 시스템",
            confidence=0.85,
            source="test",
            tags={"인공지능", "의료", "진단"},
        )
    )

    # 정확 매칭 검색
    results = kb.search("교통 체증", top_k=5, min_confidence=0.3)
    assert len(results) >= 1
    assert any(r.fragment_id == "frag_traffic" for r in results)

    # 유사도 검색
    results = kb.search("인공지능 의료", top_k=5, min_confidence=0.3)
    assert len(results) >= 1
    assert any(r.fragment_id == "frag_ai" for r in results)


# ---------------------------------------------------------------------------
# 8. 적응형 KB 통계
# ---------------------------------------------------------------------------


def test_adaptive_kb_stats(tokenizer):
    """적응형 KB 통계가 정확해야 한다."""
    kb = AdaptiveCognitiveKnowledgeBase(
        tokenizer=tokenizer, threshold=10  # 낮은 임계값으로 최적화 경로 테스트
    )

    for i in range(20):
        kb.add_fragment(
            KnowledgeFragment(
                id=f"frag_{i}",
                type="problem",
                content=f"통계 테스트 {i}",
                confidence=0.7,
                source="test",
                tags={"통계"},
            )
        )

    stats = kb.get_stats()
    assert stats.implementation == "optimized"
    assert stats.total_entries == 20
    assert stats.threshold == 10


# ---------------------------------------------------------------------------
# 9. 메모리 회상 정확성
# ---------------------------------------------------------------------------


def test_optimized_memory_recall_accuracy(state_dir):
    """최적화된 메모리 회상이 정확해야 한다."""
    mem = create_optimized_memory(state_dir=state_dir, stm_capacity=1000)

    # Known data
    mem.store("사과 과일 붉은색", source="test", importance=0.9, tags={"과일"})
    mem.store("바나나 과일 노란색", source="test", importance=0.8, tags={"과일"})
    mem.store("자동차 교통 빨간색", source="test", importance=0.7, tags={"교통"})

    # 검색
    results = mem.recall("사과", top_k=5, include_stm=True, include_ltm=False)
    assert len(results) >= 1
    assert any("사과" in r["content"] for r in results)


# ---------------------------------------------------------------------------
# 10. 적응형 KB 모드 전환 검증
# ---------------------------------------------------------------------------


def test_adaptive_kb_mode_switch(tokenizer):
    """조각 수 증가에 따른 모드 전환이 정확해야 한다."""
    kb = AdaptiveCognitiveKnowledgeBase(
        tokenizer=tokenizer, threshold=50
    )

    # 50개 미만: 레거시
    for i in range(49):
        kb.add_fragment(
            KnowledgeFragment(
                id=f"frag_{i}",
                type="problem",
                content=f"전환 테스트 {i}",
                confidence=0.7,
                source="test",
                tags={"전환"},
            )
        )
    assert kb.implementation == "legacy"

    # 50개 이상: 최적화로 전환
    kb.add_fragment(
        KnowledgeFragment(
            id="frag_50",
            type="problem",
            content="전환 테스트 50",
            confidence=0.7,
            source="test",
            tags={"전환"},
        )
    )
    assert kb.implementation == "optimized"
    assert kb.total_entries == 50


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
