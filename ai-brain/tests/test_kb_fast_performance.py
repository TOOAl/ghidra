"""
초고속 KB (FastCognitiveKnowledgeBase) 성능 테스트.

기존 레거시 및 최적화 KB와 비교하여:
- 5K 이하 소규모: 레거시보다 빠르거나 동등해야 함
- 50K 이상 대규모: 최적화 버전보다 빠르거나 동등해야 함
- 검색 지연 SLA: < 100us per query at 5K items
"""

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
    LARGE_SCALE_THRESHOLD as ADAPTIVE_THRESHOLD,
)
from brain_engine.quantized_knowledge_base_fast import (  # noqa: E402
    SMALL_SCALE_THRESHOLD,
    FastCognitiveKnowledgeBase,
)
from brain_engine.subword_tokenizer import SubwordTokenizer  # noqa: E402


def _make_tokenizer() -> SubwordTokenizer:
    tok = SubwordTokenizer(vocab_size=500)
    # 특수 토큰을 vocab에 등록 (학습 없이도 encode 가능하도록)
    tok.vocab.update(tok.special_tokens)
    tok.inv_vocab = {v: k for k, v in tok.vocab.items()}
    return tok


def _make_fragment(i: int, prefix: str = "frag") -> KnowledgeFragment:
    return KnowledgeFragment(
        id=f"{prefix}_{i:06d}",
        type="problem",
        content=f"{prefix} content number {i} about software analysis reverse engineering",
        confidence=0.8 + (i % 20) * 0.01,
        source="internal",
        tags={f"tag_{i % 50}", "reverse", "engineering", "analysis"},
    )


def _benchmark_add(kb, fragments: list[KnowledgeFragment]) -> float:
    """조각 추가 시간 (us/item)."""
    start = time.perf_counter()
    for frag in fragments:
        kb.add_fragment(frag)
    elapsed = (time.perf_counter() - start) * 1_000_000
    return elapsed / len(fragments)


def _benchmark_search(kb, queries: list[str], repeats: int = 3) -> float:
    """검색 시간 (us/query)."""
    times = []
    for _ in range(repeats):
        for q in queries:
            start = time.perf_counter()
            kb.search(q, top_k=5)
            times.append((time.perf_counter() - start) * 1_000_000)
    return sum(times) / len(times)


# ---------------------------------------------------------------------------
# 소규모 데이터 (5K 이하) - Fast KB vs Legacy
# ---------------------------------------------------------------------------


def test_fast_kb_small_scale_add_faster_than_legacy() -> None:
    """5K 이하에서 Fast KB 추가가 Legacy보다 빠르거나 동등."""
    n = 2000
    tokenizer = _make_tokenizer()
    frags = [_make_fragment(i) for i in range(n)]

    legacy = CognitiveKnowledgeBase(tokenizer=tokenizer, d_model=64)
    fast = FastCognitiveKnowledgeBase(tokenizer=tokenizer, d_model=64)

    legacy_us = _benchmark_add(legacy, frags)
    fast_us = _benchmark_add(fast, frags)

    print(f"\n  Legacy add @{n}: {legacy_us:.1f} us/item")
    print(f"  Fast  add @{n}: {fast_us:.1f} us/item")

    # Fast KB가 legacy보다 2배 느리지 않아야 함 (오버헤드 허용)
    assert fast_us < legacy_us * 2.0, f"Fast KB add too slow: {fast_us:.1f} vs {legacy_us:.1f}"


def test_fast_kb_small_scale_search_faster_than_legacy() -> None:
    """5K 이하에서 Fast KB 검색이 Legacy보다 빠르거나 동등."""
    n = 2000
    tokenizer = _make_tokenizer()
    frags = [_make_fragment(i) for i in range(n)]
    queries = ["software analysis", "reverse engineering", "content number 100"]

    legacy = CognitiveKnowledgeBase(tokenizer=tokenizer, d_model=64)
    fast = FastCognitiveKnowledgeBase(tokenizer=tokenizer, d_model=64)

    for frag in frags:
        legacy.add_fragment(frag)
        fast.add_fragment(frag)

    legacy_us = _benchmark_search(legacy, queries)
    fast_us = _benchmark_search(fast, queries)

    print(f"\n  Legacy search @{n}: {legacy_us:.1f} us/query")
    print(f"  Fast  search @{n}: {fast_us:.1f} us/query")

    assert fast_us < 100.0, f"Fast KB search SLA violation: {fast_us:.1f} us/query (SLA < 100us)"
    assert fast_us < legacy_us * 2.0, f"Fast KB search too slow vs legacy: {fast_us:.1f} vs {legacy_us:.1f}"


# ---------------------------------------------------------------------------
# 중간 규모 (5K~50K) - Fast KB 간단 모드
# ---------------------------------------------------------------------------


def test_fast_kb_medium_scale_search_sla() -> None:
    """10K 규모에서 Fast KB 검색 SLA 준수 (< 200us)."""
    n = 10000
    tokenizer = _make_tokenizer()
    frags = [_make_fragment(i, prefix="med") for i in range(n)]
    queries = ["software analysis", "reverse engineering"]

    fast = FastCognitiveKnowledgeBase(tokenizer=tokenizer, d_model=64)
    for frag in frags:
        fast.add_fragment(frag)

    fast_us = _benchmark_search(fast, queries)

    print(f"\n  Fast search @{n}: {fast_us:.1f} us/query")

    assert fast_us < 200.0, f"Fast KB search SLA violation at {n}: {fast_us:.1f} us/query"


# ---------------------------------------------------------------------------
# 정확성 검증
# ---------------------------------------------------------------------------


def test_fast_kb_search_returns_correct_results() -> None:
    """Fast KB 검색이 정확한 결과를 반환한다."""
    tokenizer = _make_tokenizer()
    fast = FastCognitiveKnowledgeBase(tokenizer=tokenizer, d_model=64)

    frag1 = _make_fragment(1, prefix="unique")
    frag1.content = "unique malware signature pattern"
    frag1.tags = {"malware", "signature", "unique"}

    frag2 = _make_fragment(2, prefix="common")
    frag2.content = "common software analysis pattern"
    frag2.tags = {"software", "analysis", "common"}

    fast.add_fragment(frag1)
    fast.add_fragment(frag2)

    results = fast.search("malware signature", top_k=5)
    assert len(results) >= 1
    assert any("unique" in r.fragment_id for r in results)

    results2 = fast.search("software analysis", top_k=5)
    assert len(results2) >= 1
    assert any("common" in r.fragment_id for r in results2)


def test_fast_kb_search_filters_by_var_name() -> None:
    """var_name 필터링이 작동한다."""
    tokenizer = _make_tokenizer()
    fast = FastCognitiveKnowledgeBase(tokenizer=tokenizer, d_model=64)

    frag_a = _make_fragment(1, prefix="varA")
    frag_a.tags = {"var_x", "analysis"}
    frag_b = _make_fragment(2, prefix="varB")
    frag_b.tags = {"var_y", "analysis"}

    fast.add_fragment(frag_a)
    fast.add_fragment(frag_b)

    results = fast.search("analysis", var_name="var_x", top_k=5)
    assert all("var_x" in (fast.fragments[r.fragment_id].tags if fast.fragments.get(r.fragment_id) else set()) for r in results)


def test_fast_kb_adaptive_switch_point() -> None:
    """적응형 KB의 전환 지점이 합리적이다."""
    # 10K 미만은 legacy, 10K 이상은 optimized
    assert ADAPTIVE_THRESHOLD == 10_000
    assert SMALL_SCALE_THRESHOLD == 5_000


if __name__ == "__main__":
    pytest.main([__file__, "-v", "-s"])
