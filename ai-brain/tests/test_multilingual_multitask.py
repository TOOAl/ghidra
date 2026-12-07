#!/usr/bin/env python3
"""
다언어(ko/en/zh/ja/ru) × 다중 태스크(sentiment/nli/entity/all) 검증 테스트

5개 언어로 4개 태스크를 오류 없이 수행하는지 검증한다.
순수 Python, CPU-only, 외부 네트워크 호출 없음.
"""

from __future__ import annotations

import sys
import time
from pathlib import Path

import pytest

# 상위 디렉토리를 sys.path에 추가
_PIPELINE_ROOT = Path(__file__).resolve().parent.parent
if str(_PIPELINE_ROOT) not in sys.path:
    sys.path.insert(0, str(_PIPELINE_ROOT))

from scripts.run_sbrain_inference import (  # noqa: E402
    SUPPORTED_LANGS,
    LocalInferenceEngine,
)
from scripts.validate_multilingual import (  # noqa: E402
    NLI_LABELS,
    SAMPLE_TEXTS,
    SENTIMENT_LABELS,
    TASKS,
    validate_all_languages_tasks,
    validate_language_task,
)

# ---------------------------------------------------------------------------
# 픽스처
# ---------------------------------------------------------------------------


@pytest.fixture
def model_path() -> Path:
    """테스트용 .sbrain 모델 경로를 반환한다."""
    path = Path("models/core_ability_coding_int4.sbrain")
    assert path.exists(), f".sbrain 모델이 존재하지 않습니다: {path}"
    return path


@pytest.fixture
def engine(model_path: Path) -> LocalInferenceEngine:
    """추론 엔진 인스턴스를 반환한다."""
    return LocalInferenceEngine(model_path=model_path, lang="ko")


# ---------------------------------------------------------------------------
# 지원 언어 테스트
# ---------------------------------------------------------------------------


def test_supported_languages() -> None:
    """지원 언어가 5개(ko/en/zh/ja/ru)이어야 한다."""
    assert SUPPORTED_LANGS == ["ko", "en", "zh", "ja", "ru"]


def test_sample_texts_all_languages() -> None:
    """모든 지원 언어에 대한 샘플 텍스트가 있어야 한다."""
    for lang in SUPPORTED_LANGS:
        assert lang in SAMPLE_TEXTS
        # sentiment, entity, all은 직접 키로, nli는 premise/hypothesis 키로 저장
        assert "sentiment" in SAMPLE_TEXTS[lang], f"{lang}/sentiment 샘플 텍스트 누락"
        assert "entity" in SAMPLE_TEXTS[lang], f"{lang}/entity 샘플 텍스트 누락"
        assert "all" in SAMPLE_TEXTS[lang], f"{lang}/all 샘플 텍스트 누락"
        assert "nli_premise" in SAMPLE_TEXTS[lang], f"{lang}/nli_premise 샘플 텍스트 누락"
        assert "nli_hypothesis" in SAMPLE_TEXTS[lang], f"{lang}/nli_hypothesis 샘플 텍스트 누락"


# ---------------------------------------------------------------------------
# 단일 언어-태스크 검증
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("lang", SUPPORTED_LANGS)
def test_sentiment_all_languages(engine: LocalInferenceEngine, lang: str) -> None:
    """모든 언어에 대해 감성 분석이 오류 없이 실행되어야 한다."""
    lang_engine = LocalInferenceEngine(
        model_path=engine.model_path, lang=lang
    )
    result = validate_language_task(lang_engine, lang, "sentiment")
    assert result["passed"] is True
    assert result["errors"] == []
    assert result["result"].get("lang") == lang


@pytest.mark.parametrize("lang", SUPPORTED_LANGS)
def test_nli_all_languages(engine: LocalInferenceEngine, lang: str) -> None:
    """모든 언어에 대해 NLI가 오류 없이 실행되어야 한다."""
    lang_engine = LocalInferenceEngine(
        model_path=engine.model_path, lang=lang
    )
    result = validate_language_task(lang_engine, lang, "nli")
    assert result["passed"] is True
    assert result["errors"] == []
    assert result["result"].get("lang") == lang


@pytest.mark.parametrize("lang", SUPPORTED_LANGS)
def test_entity_all_languages(engine: LocalInferenceEngine, lang: str) -> None:
    """모든 언어에 대해 엔티티 추출이 오류 없이 실행되어야 한다."""
    lang_engine = LocalInferenceEngine(
        model_path=engine.model_path, lang=lang
    )
    result = validate_language_task(lang_engine, lang, "entity")
    assert result["passed"] is True
    assert result["errors"] == []
    assert result["result"].get("lang") == lang


@pytest.mark.parametrize("lang", SUPPORTED_LANGS)
def test_all_tasks_all_languages(engine: LocalInferenceEngine, lang: str) -> None:
    """모든 언어에 대해 전체 태스크가 오류 없이 실행되어야 한다."""
    lang_engine = LocalInferenceEngine(
        model_path=engine.model_path, lang=lang
    )
    result = validate_language_task(lang_engine, lang, "all")
    assert result["passed"] is True
    assert result["errors"] == []
    assert result["result"].get("lang") == lang


# ---------------------------------------------------------------------------
# 결과 구조 검증
# ---------------------------------------------------------------------------


def test_sentiment_result_structure(engine: LocalInferenceEngine) -> None:
    """감성 분석 결과 구조가 유효해야 한다."""
    for lang in SUPPORTED_LANGS:
        lang_engine = LocalInferenceEngine(
            model_path=engine.model_path, lang=lang
        )
        result = lang_engine.infer_sentiment(SAMPLE_TEXTS[lang]["sentiment"])
        assert "label" in result
        assert result["label"] in SENTIMENT_LABELS
        assert "confidence" in result
        assert 0.0 <= result["confidence"] <= 1.0
        assert result["lang"] == lang


def test_nli_result_structure(engine: LocalInferenceEngine) -> None:
    """NLI 결과 구조가 유효해야 한다."""
    for lang in SUPPORTED_LANGS:
        lang_engine = LocalInferenceEngine(
            model_path=engine.model_path, lang=lang
        )
        result = lang_engine.infer_nli(
            SAMPLE_TEXTS[lang]["nli_premise"],
            SAMPLE_TEXTS[lang]["nli_hypothesis"],
        )
        assert "label" in result
        assert result["label"] in NLI_LABELS
        assert "confidence" in result
        assert 0.0 <= result["confidence"] <= 1.0
        assert "similarity" in result
        assert 0.0 <= result["similarity"] <= 1.0
        assert result["lang"] == lang


def test_entity_result_structure(engine: LocalInferenceEngine) -> None:
    """엔티티 추출 결과 구조가 유효해야 한다."""
    for lang in SUPPORTED_LANGS:
        lang_engine = LocalInferenceEngine(
            model_path=engine.model_path, lang=lang
        )
        result = lang_engine.infer_entity(SAMPLE_TEXTS[lang]["entity"])
        assert "entities" in result
        assert isinstance(result["entities"], dict)
        assert result["lang"] == lang


def test_all_result_structure(engine: LocalInferenceEngine) -> None:
    """전체 태스크 결과 구조가 유효해야 한다."""
    for lang in SUPPORTED_LANGS:
        lang_engine = LocalInferenceEngine(
            model_path=engine.model_path, lang=lang
        )
        result = lang_engine.infer_all(
            text=SAMPLE_TEXTS[lang]["all"],
            premise=SAMPLE_TEXTS[lang]["nli_premise"],
            hypothesis=SAMPLE_TEXTS[lang]["nli_hypothesis"],
        )
        assert "sentiment" in result
        assert "nli" in result
        assert "entity" in result
        assert "model" in result
        assert "bits" in result
        assert result["lang"] == lang


# ---------------------------------------------------------------------------
# 전체 검증
# ---------------------------------------------------------------------------


def test_validate_all_languages_tasks(model_path: Path) -> None:
    """모든 언어-태스크 조합 검증이 통과해야 한다."""
    summary = validate_all_languages_tasks(model_path=model_path)
    total = summary["total_combinations"]
    assert total == len(SUPPORTED_LANGS) * len(TASKS)  # 5 × 4 = 20
    assert summary["passed"] == total
    assert summary["failed"] == 0
    assert summary["pass_rate"] == 1.0


def test_language_summary_all_pass(model_path: Path) -> None:
    """모든 언어의 요약이 통과해야 한다."""
    summary = validate_all_languages_tasks(model_path=model_path)
    for lang, stats in summary["language_summary"].items():
        assert stats["failed"] == 0, f"{lang} 언어 검증 실패"
        assert stats["passed"] == len(TASKS)
        assert stats["total"] == len(TASKS)


def test_task_summary_all_pass(model_path: Path) -> None:
    """모든 태스크의 요약이 통과해야 한다."""
    summary = validate_all_languages_tasks(model_path=model_path)
    for task, stats in summary["task_summary"].items():
        assert stats["failed"] == 0, f"{task} 태스크 검증 실패"
        assert stats["passed"] == len(SUPPORTED_LANGS)
        assert stats["total"] == len(SUPPORTED_LANGS)


# ---------------------------------------------------------------------------
# 성능 지연 시간 테스트
# ---------------------------------------------------------------------------


def test_multilingual_latency_regression(model_path: Path) -> None:
    """다언어 추론 지연 시간이 임계값 이내여야 한다."""
    iterations = 10
    start = time.perf_counter()
    for lang in SUPPORTED_LANGS:
        lang_engine = LocalInferenceEngine(
            model_path=model_path, lang=lang
        )
        for _ in range(iterations):
            lang_engine.infer_sentiment(SAMPLE_TEXTS[lang]["sentiment"])
    elapsed = time.perf_counter() - start
    total_calls = len(SUPPORTED_LANGS) * iterations
    # 5개 언어 × 10회 = 50회 추론이 5초 이내여야 함
    assert elapsed < 5.0, f"다언어 추론 지연이 너무 큼: {elapsed:.3f}초 ({total_calls}회)"
    avg_ms = (elapsed / total_calls) * 1000
    print(f"\n  [벤치마크] 다언어 평균 추론 지연: {avg_ms:.2f} ms/회")


def test_language_switch_overhead(model_path: Path) -> None:
    """언어 전환 오버헤드가 임계값 이내여야 한다."""
    start = time.perf_counter()
    for lang in SUPPORTED_LANGS:
        LocalInferenceEngine(model_path=model_path, lang=lang)
    elapsed = time.perf_counter() - start
    # 5회 엔진 생성 및 언어 전환이 2초 이내여야 함
    assert elapsed < 2.0, f"언어 전환 오버헤드가 너무 큼: {elapsed:.3f}초"
    print(f"\n  [벤치마크] 언어 엔진 생성+전환: {elapsed:.3f}초 ({len(SUPPORTED_LANGS)}회)")
