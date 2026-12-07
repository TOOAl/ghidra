#!/usr/bin/env python3
"""
Phase 5 최종 통합 테스트

외장하드 독립 실행형 .sbrain 추론, Wiki RAG 연동, 온라인 학습 + 피드백 루프를
하나의 파이프라인으로 통합 검증한다.

테스트 시나리오:
  1. .sbrain 모델 로딩 (3개 모델 모두)
  2. LocalInferenceEngine 추론 (감성/실체/자연어추론/전체)
  3. Wiki RAG 검색 및 컨텍스트 주입
  4. 피드백 수집 및 온라인 학습 트리거
  5. 엔드투엔드: 추론 → 위키 컨텍스트 → 피드백 → 재학습

순수 Python, CPU-only, 외부 네트워크 호출 없음.
"""

from __future__ import annotations

import time
from pathlib import Path

import pytest

# 상위 디렉토리를 sys.path에 추가
_PIPELINE_ROOT = Path(__file__).resolve().parent.parent
if str(_PIPELINE_ROOT) not in __import__("sys").path:
    __import__("sys").path.insert(0, str(_PIPELINE_ROOT))

from brain_engine.feedback_loop import (  # noqa: E402
    FEEDBACK_CORRECT,
    FeedbackStore,
    create_feedback_pipeline,
)
from brain_engine.wiki_rag import (  # noqa: E402
    WikiRAG,
    create_wiki_rag,
)
from scripts.run_sbrain_inference import (  # noqa: E402
    LocalInferenceEngine,
    format_result,
)

# ---------------------------------------------------------------------------
# 픽스처
# ---------------------------------------------------------------------------


@pytest.fixture
def sbrain_model_paths() -> list[Path]:
    """테스트용 .sbrain 모델 경로 목록을 반환한다."""
    models_dir = Path("models")
    return sorted(models_dir.glob("*.sbrain"))


@pytest.fixture
def vault_dir() -> Path:
    """vault 디렉토리 경로를 반환한다."""
    return Path("vault")


@pytest.fixture
def state_dir(tmp_path: Path) -> Path:
    """임시 상태 디렉토리를 반환한다."""
    d = tmp_path / "state"
    d.mkdir(parents=True, exist_ok=True)
    return d


@pytest.fixture
def inference_engine(sbrain_model_paths: list[Path]) -> LocalInferenceEngine:
    """첫 번째 .sbrain 모델로 초기화된 추론 엔진을 반환한다."""
    assert sbrain_model_paths, "테스트용 .sbrain 모델이 없습니다."
    return LocalInferenceEngine(model_path=sbrain_model_paths[0], lang="ko")


@pytest.fixture
def wiki_rag(vault_dir: Path, state_dir: Path) -> WikiRAG:
    """WikiRAG 인스턴스를 반환한다."""
    return create_wiki_rag(vault_dir=vault_dir, state_dir=state_dir)


@pytest.fixture
def feedback_pipeline(state_dir: Path):
    """피드백 루프 파이프라인을 반환한다."""
    return create_feedback_pipeline(state_dir=state_dir)


# ---------------------------------------------------------------------------
# 1. .sbrain 모델 로딩 테스트
# ---------------------------------------------------------------------------


def test_sbrain_models_loadable(sbrain_model_paths: list[Path]) -> None:
    """모든 .sbrain 모델이 로드 가능해야 한다."""
    assert len(sbrain_model_paths) >= 1, ".sbrain 모델이 하나도 없습니다."
    for model_path in sbrain_model_paths:
        engine = LocalInferenceEngine(model_path=model_path, lang="ko")
        assert engine.model_path == model_path
        assert engine.lang == "ko"
        assert engine.bits in (4, 8)
        assert engine.model_name
        assert engine.model_type


def test_sbrain_model_metadata(sbrain_model_paths: list[Path]) -> None:
    """.sbrain 모델 메타데이터가 필수 필드를 포함해야 한다."""
    for model_path in sbrain_model_paths:
        engine = LocalInferenceEngine(model_path=model_path, lang="ko")
        info = engine.get_model_info()
        assert "format" in info
        assert "bits" in info
        assert "model_name" in info
        assert info["bits"] > 0


# ---------------------------------------------------------------------------
# 2. LocalInferenceEngine 추론 테스트
# ---------------------------------------------------------------------------


def test_inference_sentiment(inference_engine: LocalInferenceEngine) -> None:
    """감성 분석 추론이 정상 작동해야 한다."""
    result = inference_engine.infer_sentiment("오늘 날씨가 정말 좋네요")
    assert "label" in result
    assert result["label"] in ("positive", "negative", "neutral")
    assert "confidence" in result
    assert 0.0 <= result["confidence"] <= 1.0
    assert result["lang"] == "ko"


def test_inference_sentiment_english(inference_engine: LocalInferenceEngine) -> None:
    """영어 감성 분석이 정상 작동해야 한다."""
    engine = LocalInferenceEngine(
        model_path=inference_engine.model_path, lang="en"
    )
    result = engine.infer_sentiment("I am very happy today")
    assert result["label"] in ("positive", "negative", "neutral")
    assert result["lang"] == "en"


def test_inference_nli(inference_engine: LocalInferenceEngine) -> None:
    """NLI 추론이 정상 작동해야 한다."""
    result = inference_engine.infer_nli(
        premise="날씨가 맑습니다",
        hypothesis="외출하기 좋은 날입니다",
    )
    assert result["label"] in ("entailment", "contradiction", "neutral")
    assert "confidence" in result
    assert "similarity" in result


def test_inference_entity(inference_engine: LocalInferenceEngine) -> None:
    """엔티티 추출이 정상 작동해야 한다."""
    result = inference_engine.infer_entity("오늘 도서관에서 공부합니다")
    assert "entities" in result
    assert isinstance(result["entities"], dict)


def test_inference_all(inference_engine: LocalInferenceEngine) -> None:
    """전체 태스크 추론이 정상 작동해야 한다."""
    result = inference_engine.infer_all(
        text="오늘 날씨가 좋네요",
        premise="날씨가 맑습니다",
        hypothesis="외출하기 좋습니다",
    )
    assert "sentiment" in result
    assert "nli" in result
    assert "entity" in result
    assert "model" in result
    assert "bits" in result


def test_format_result(inference_engine: LocalInferenceEngine) -> None:
    """결과 포맷터가 정상 작동해야 한다."""
    sentiment_result = inference_engine.infer_sentiment("테스트 텍스트")
    result = {"sentiment": sentiment_result}
    formatted = format_result(result, verbose=True)
    assert "감성 분석" in formatted
    assert "중립" in formatted or "neutral" in formatted
    assert "모델" in formatted


# ---------------------------------------------------------------------------
# 3. Wiki RAG 연동 테스트
# ---------------------------------------------------------------------------


def test_wiki_rag_loads_notes(wiki_rag: WikiRAG) -> None:
    """WikiRAG이 위키 노트를 로드해야 한다."""
    stats = wiki_rag.get_stats()
    assert stats["total_notes"] >= 1, "위키 노트가 로드되지 않았습니다."
    assert stats["total_words"] >= 1


def test_wiki_rag_retrieve(wiki_rag: WikiRAG) -> None:
    """의미 기반 위키 검색이 정상 작동해야 한다."""
    results = wiki_rag.retrieve("양자화 모델 크기", top_k=3)
    assert isinstance(results, list)
    assert len(results) <= 3
    if results:
        assert "title" in results[0]
        assert "final_score" in results[0]
        assert "similarity_score" in results[0]


def test_wiki_rag_format_context(wiki_rag: WikiRAG) -> None:
    """컨텍스트 포맷팅이 정상 작동해야 한다."""
    results = wiki_rag.retrieve("양자화", top_k=2)
    context = wiki_rag.format_context(results, max_chars=500)
    assert isinstance(context, str)
    if results:
        assert "[관련 위키 지식]" in context
        assert "[/관련 위키 지식]" in context
    else:
        assert "찾을 수 없습니다" in context


def test_wiki_rag_build_prompt(wiki_rag: WikiRAG) -> None:
    """프롬프트 구성이 정상 작동해야 한다."""
    results = wiki_rag.retrieve("양자화", top_k=2)
    context = wiki_rag.format_context(results, max_chars=500)
    prompt = wiki_rag.build_prompt(
        user_query="양자화란 무엇인가요?",
        context=context,
    )
    assert isinstance(prompt, str)
    assert "양자화" in prompt
    assert "질문:" in prompt


# ---------------------------------------------------------------------------
# 4. 피드백 루프 통합 테스트
# ---------------------------------------------------------------------------


def test_feedback_collect_submit_and_stats(
    feedback_pipeline: tuple,
) -> None:
    """피드백 제출과 통계 조회가 정상 작동해야 한다."""
    store, collector, trigger = feedback_pipeline
    record = collector.submit(
        input_text="테스트 입력",
        task="sentiment",
        prediction={"label": "positive", "confidence": 0.85},
        user_feedback=FEEDBACK_CORRECT,
        confidence=0.85,
    )
    assert record.user_feedback == FEEDBACK_CORRECT
    assert record.reward() == 1.0

    stats = collector.get_collector_stats()
    assert stats["feedback"]["total"] == 1
    assert stats["learner"]["total_updates"] == 1


def test_feedback_store_persistence(
    feedback_pipeline: tuple, state_dir: Path
) -> None:
    """피드백이 디스크에 영구 저장되어야 한다."""
    store, collector, trigger = feedback_pipeline
    collector.submit(
        input_text="지속성 테스트",
        task="nli",
        prediction={"label": "entailment"},
        user_feedback=FEEDBACK_CORRECT,
        confidence=0.9,
    )

    # 새로 인스턴스화해도 데이터 유지
    store2 = FeedbackStore(state_dir)
    assert len(store2.get_all()) == 1
    assert store2.get_all()[0].input_text == "지속성 테스트"


def test_feedback_trigger_status(
    feedback_pipeline: tuple,
) -> None:
    """트리거 상태 조회가 정상 작동해야 한다."""
    store, collector, trigger = feedback_pipeline
    status = trigger.get_trigger_status()
    assert "total_feedback" in status
    assert "threshold" in status
    assert "should_trigger" in status
    assert "reason" in status


# ---------------------------------------------------------------------------
# 5. 엔드투엔드 통합 테스트
# ---------------------------------------------------------------------------


def test_endtoend_inference_with_wiki(
    inference_engine: LocalInferenceEngine,
    wiki_rag: WikiRAG,
) -> None:
    """추론 결과에 위키 컨텍스트를 주입하는 엔드투엔드 흐름이 정상 작동해야 한다."""
    input_text = "양자화 모델"

    # 1. 기본 추론
    result = inference_engine.infer_sentiment(input_text)
    assert "label" in result

    # 2. 위키 검색
    wiki_results = wiki_rag.retrieve(input_text, top_k=3)
    wiki_context = wiki_rag.format_context(wiki_results, max_chars=500)

    # 3. 결과에 위키 컨텍스트 주입
    result["wiki_context"] = wiki_context
    result["wiki_results_count"] = len(wiki_results)
    assert "wiki_context" in result
    assert isinstance(result["wiki_results_count"], int)


def test_endtoend_feedback_loop(
    inference_engine: LocalInferenceEngine,
    wiki_rag: WikiRAG,
    feedback_pipeline: tuple,
) -> None:
    """추론 → 피드백 → 온라인 학습 트리거 엔드투엔드 흐름이 정상 작동해야 한다."""
    store, collector, trigger = feedback_pipeline
    input_text = "엔드투엔드 테스트 입력"

    # 1. 추론 수행
    result = inference_engine.infer_sentiment(input_text)

    # 2. 사용자 피드백 제출 (부정적)
    collector.submit(
        input_text=input_text,
        task="sentiment",
        prediction=result,
        user_feedback="incorrect",
        confidence=result.get("confidence", 0.0),
        context={"source": "e2e_test"},
    )

    # 3. 피드백 누적 확인
    stats = collector.get_collector_stats()
    assert stats["feedback"]["total"] == 1

    # 4. 트리거 상태 확인
    trigger_status = trigger.get_trigger_status()
    assert trigger_status["total_feedback"] >= 1


def test_full_phase5_pipeline(
    sbrain_model_paths: list[Path],
    vault_dir: Path,
    state_dir: Path,
) -> None:
    """Phase 5 전체 파이프라인을 엔드투엔드로 검증한다."""
    assert sbrain_model_paths, ".sbrain 모델이 필요합니다."

    # 1. 모델 로드
    engine = LocalInferenceEngine(
        model_path=sbrain_model_paths[0], lang="ko"
    )

    # 2. Wiki RAG 초기화
    rag = create_wiki_rag(vault_dir=vault_dir, state_dir=state_dir)
    wiki_stats = rag.get_stats()
    assert wiki_stats["total_notes"] >= 1

    # 3. 피드백 파이프라인 초기화
    store, collector, trigger = create_feedback_pipeline(state_dir=state_dir)

    # 4. 추론 수행
    input_text = "모델 양자화 기법"
    inference_result = engine.infer_sentiment(input_text)

    # 5. 위키 검색 및 컨텍스트 주입
    wiki_results = rag.retrieve(input_text, top_k=3)
    wiki_context = rag.format_context(wiki_results, max_chars=500)
    assert isinstance(wiki_context, str)

    # 6. 피드백 제출
    collector.submit(
        input_text=input_text,
        task="sentiment",
        prediction=inference_result,
        user_feedback=FEEDBACK_CORRECT,
        confidence=inference_result.get("confidence", 0.0),
    )

    # 7. 전체 결과 검증
    feedback_stats = collector.get_collector_stats()
    assert feedback_stats["feedback"]["total"] == 1

    # 8. 트리거 상태
    trigger_status = trigger.get_trigger_status()
    assert "should_trigger" in trigger_status


# ---------------------------------------------------------------------------
# 성능 기준 (리гре션 방지)
# ---------------------------------------------------------------------------


def test_inference_latency_regression(inference_engine: LocalInferenceEngine) -> None:
    """추론 지연 시간이 임계값 이내여야 한다 (리гре션 방지)."""
    iterations = 20
    start = time.perf_counter()
    for _ in range(iterations):
        inference_engine.infer_sentiment("지연 시간 테스트 입력입니다")
    elapsed = time.perf_counter() - start
    avg_latency_ms = (elapsed / iterations) * 1000

    # CPU-only 환경에서 20회 추론이 5초 이내여야 함 (매우 관대한 기준)
    assert elapsed < 5.0, f"추론 지연이 너무 큼: {elapsed:.3f}초 ({iterations}회)"
    print(f"\n  [벤치마크] 평균 추론 지연: {avg_latency_ms:.2f} ms/회")


def test_wiki_search_latency_regression(wiki_rag: WikiRAG) -> None:
    """위키 검색 지연 시간이 임계값 이내여야 한다 (리гре션 방지)."""
    iterations = 10
    start = time.perf_counter()
    for _ in range(iterations):
        wiki_rag.retrieve("양자화", top_k=5)
    elapsed = time.perf_counter() - start
    avg_latency_ms = (elapsed / iterations) * 1000

    assert elapsed < 5.0, f"위키 검색 지연이 너무 큼: {elapsed:.3f}초"
    print(f"\n  [벤치마크] 평균 위키 검색 지연: {avg_latency_ms:.2f} ms/회")


def test_feedback_submit_latency_regression(
    feedback_pipeline: tuple,
) -> None:
    """피드백 제출 지연 시간이 임계값 이내여야 한다 (리гре션 방지)."""
    store, collector, trigger = feedback_pipeline
    iterations = 50
    start = time.perf_counter()
    for i in range(iterations):
        collector.submit(
            input_text=f"피드백 지연 테스트 {i}",
            task="sentiment",
            prediction={"label": "positive"},
            user_feedback=FEEDBACK_CORRECT,
            confidence=0.8,
        )
    elapsed = time.perf_counter() - start
    avg_latency_ms = (elapsed / iterations) * 1000

    assert elapsed < 5.0, f"피드백 제출 지연이 너무 큼: {elapsed:.3f}초"
    print(f"\n  [벤치마크] 평균 피드백 제출 지연: {avg_latency_ms:.2f} ms/회")


def test_model_file_sizes(sbrain_model_paths: list[Path]) -> None:
    """.sbrain 모델 파일 크기가 합리적이어야 한다."""
    for model_path in sbrain_model_paths:
        size_bytes = model_path.stat().st_size
        size_mb = size_bytes / (1024 * 1024)
        # 모델 파일은 50MB 이하여야 함 (외장하드 포터빌리티)
        assert size_mb < 50, f"모델 파일이 너무 큼: {model_path.name} ({size_mb:.2f} MB)"
        print(f"\n  [벤치마크] 모델 크기: {model_path.name} = {size_mb:.2f} MB")

