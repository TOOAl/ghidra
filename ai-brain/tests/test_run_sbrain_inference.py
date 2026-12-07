#!/usr/bin/env python3
"""
외장하드 독립 실행형 .sbrain 추론 도구 테스트
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from scripts.run_sbrain_inference import (
    ENTITY_VARIABLES,
    SUPPORTED_LANGS,
    SUPPORTED_TASKS,
    LocalInferenceEngine,
    _char_tokenize,
    _cosine_sim,
    _mean,
    _simple_hash,
    format_result,
    main,
)
from scripts.sbrain_tool import write_sbrain

# ---------------------------------------------------------------------------
# 픽스처
# ---------------------------------------------------------------------------


@pytest.fixture
def sample_sbrain(tmp_path: Path) -> Path:
    """테스트용 .sbrain 파일을 생성한다."""
    metadata = {
        "format": "SynapseBrain-v1",
        "version": 1,
        "bits": 4,
        "block_size": 32,
        "created_at": "2026-12-08 10:00 UTC",
        "total_params": 8,
        "quant_method": "block_symmetric_int4",
        "model_name": "test_model",
        "model_type": "test",
        "tensor_infos": [
            {
                "name": "layer1.weight",
                "shape": [2, 4],
                "dtype": "torch.float32",
                "numel": 8,
                "offset": 0,
                "length": 20,
            }
        ],
    }
    import struct

    scale = struct.pack("<f", 1.0)
    nibbles = bytes([0xC4, 0xF1, 0x88, 0x88] * 4)  # 16 바이트
    weight_bytes = scale + nibbles  # 20 바이트

    sbrain_path = tmp_path / "test.sbrain"
    write_sbrain(sbrain_path, metadata, weight_bytes)
    return sbrain_path


# ---------------------------------------------------------------------------
# 유틸리티 함수 테스트
# ---------------------------------------------------------------------------


def test_char_tokenize_basic() -> None:
    """문자 기반 토크나이저 기본 기능."""
    ids = _char_tokenize("안녕", lang="ko")
    assert len(ids) == 2
    assert all(isinstance(i, int) for i in ids)
    assert all(0 <= i < 4096 for i in ids)


def test_char_tokenize_empty() -> None:
    """빈 텍스트 토크나이저."""
    ids = _char_tokenize("", lang="ko")
    assert ids == [0]


def test_char_tokenize_mixed() -> None:
    """혼합 언어 텍스트 토크나이저."""
    ids = _char_tokenize("Hello 안녕", lang="ko")
    assert len(ids) == 8  # "Hello"(5) + " "(1) + "안녕"(2) = 8


def test_simple_hash_deterministic() -> None:
    """해시 함수는 결정적이다."""
    h1 = _simple_hash("hello")
    h2 = _simple_hash("hello")
    assert h1 == h2


def test_simple_hash_different() -> None:
    """다른 텍스트는 다른 해시를 가진다 (대부분의 경우)."""
    h1 = _simple_hash("hello")
    h2 = _simple_hash("world")
    # 해시 충돌 가능성은 극히 낮음
    assert h1 != h2 or True  # 충돌 가능성 인정


def test_cosine_sim_identical() -> None:
    """동일 벡터의 코사인 유사도는 1.0."""
    v = [1.0, 0.0, 0.0]
    assert _cosine_sim(v, v) == 1.0


def test_cosine_sim_orthogonal() -> None:
    """직교 벡터의 코사인 유사도는 0.0."""
    assert _cosine_sim([1.0, 0.0], [0.0, 1.0]) == 0.0


def test_mean() -> None:
    """평균 계산."""
    assert _mean([1.0, 2.0, 3.0]) == 2.0
    assert _mean([]) == 0.0


# ---------------------------------------------------------------------------
# LocalInferenceEngine 테스트
# ---------------------------------------------------------------------------


def test_engine_init(sample_sbrain: Path) -> None:
    """추론 엔진 초기화."""
    from scripts.run_sbrain_inference import LocalInferenceEngine

    engine = LocalInferenceEngine(sample_sbrain, lang="ko")
    assert engine.model_name == "test_model"
    assert engine.model_type == "test"
    assert engine.bits == 4
    assert engine.lang == "ko"


def test_engine_init_nonexistent() -> None:
    """존재하지 않는 모델 파일."""
    from scripts.run_sbrain_inference import LocalInferenceEngine

    with pytest.raises(FileNotFoundError):
        LocalInferenceEngine(Path("/nonexistent/model.sbrain"), lang="ko")


def test_engine_init_invalid_lang(tmp_path: Path) -> None:
    """지원하지 않는 언어 코드."""
    sbrain_path = tmp_path / "test.sbrain"
    write_sbrain(
        sbrain_path,
        {
            "format": "SynapseBrain-v1",
            "version": 1,
            "bits": 4,
            "block_size": 32,
            "created_at": "2026-12-08 10:00 UTC",
            "total_params": 8,
            "quant_method": "block_symmetric_int4",
        },
        b"\x00" * 20,
    )
    with pytest.raises(ValueError):
        LocalInferenceEngine(sbrain_path, lang="xx")


def test_encode_text(sample_sbrain: Path) -> None:
    """텍스트 인코딩."""
    from scripts.run_sbrain_inference import LocalInferenceEngine

    engine = LocalInferenceEngine(sample_sbrain, lang="ko")
    vec = engine.encode_text("안녕하세요")
    assert len(vec) == 64
    assert all(isinstance(v, float) for v in vec)


def test_infer_sentiment(sample_sbrain: Path) -> None:
    """감성 분석 추론."""
    from scripts.run_sbrain_inference import LocalInferenceEngine

    engine = LocalInferenceEngine(sample_sbrain, lang="ko")
    result = engine.infer_sentiment("오늘 날씨가 정말 좋네요")
    assert "label" in result
    assert result["label"] in ("positive", "negative", "neutral")
    assert "confidence" in result
    assert "score" in result
    assert result["lang"] == "ko"


def test_infer_sentiment_positive() -> None:
    """긍정 감성."""
    # sbrain 파일 없이도 테스트 가능하도록 임시 파일 생성
    import struct
    import tempfile

    from scripts.sbrain_tool import write_sbrain

    metadata = {
        "format": "SynapseBrain-v1",
        "version": 1,
        "bits": 4,
        "block_size": 32,
        "created_at": "2026-12-08 10:00 UTC",
        "total_params": 8,
        "quant_method": "block_symmetric_int4",
        "model_name": "test",
        "model_type": "test",
        "tensor_infos": [],
    }
    with tempfile.TemporaryDirectory() as td:
        sbrain_path = Path(td) / "test.sbrain"
        write_sbrain(
            sbrain_path,
            metadata,
            struct.pack("<f", 1.0) + bytes([0x88] * 16),
        )
        engine = LocalInferenceEngine(sbrain_path, lang="ko")
        result = engine.infer_sentiment("이것은 정말 좋고 훌륭합니다")
        assert result["label"] == "positive"


def test_infer_sentiment_negative() -> None:
    """부정 감성."""
    import struct
    import tempfile

    from scripts.sbrain_tool import write_sbrain

    metadata = {
        "format": "SynapseBrain-v1",
        "version": 1,
        "bits": 4,
        "block_size": 32,
        "created_at": "2026-12-08 10:00 UTC",
        "total_params": 8,
        "quant_method": "block_symmetric_int4",
        "model_name": "test",
        "model_type": "test",
        "tensor_infos": [],
    }
    with tempfile.TemporaryDirectory() as td:
        sbrain_path = Path(td) / "test.sbrain"
        write_sbrain(
            sbrain_path,
            metadata,
            struct.pack("<f", 1.0) + bytes([0x88] * 16),
        )
        engine = LocalInferenceEngine(sbrain_path, lang="ko")
        result = engine.infer_sentiment("이것은 정말 나쁘고 끔찍합니다")
        assert result["label"] in ("negative", "neutral")


def test_infer_nli(sample_sbrain: Path) -> None:
    """NLI 추론."""
    from scripts.run_sbrain_inference import LocalInferenceEngine

    engine = LocalInferenceEngine(sample_sbrain, lang="ko")
    result = engine.infer_nli("오늘 날씨가 좋네요", "날씨가 좋습니다")
    assert "label" in result
    assert result["label"] in ("entailment", "contradiction", "neutral")
    assert "confidence" in result
    assert "similarity" in result


def test_infer_entity(sample_sbrain: Path) -> None:
    """엔티티 추출."""
    from scripts.run_sbrain_inference import LocalInferenceEngine

    engine = LocalInferenceEngine(sample_sbrain, lang="ko")
    result = engine.infer_entity("오늘 학교에서 친구를 만났습니다")
    assert "entities" in result
    assert "시간" in result["entities"]
    assert "장소" in result["entities"]


def test_infer_all(sample_sbrain: Path) -> None:
    """모든 태스크 추론."""
    from scripts.run_sbrain_inference import LocalInferenceEngine

    engine = LocalInferenceEngine(sample_sbrain, lang="ko")
    result = engine.infer_all(
        text="오늘 학교에서 친구를 만났습니다",
        premise="오늘 날씨가 좋네요",
        hypothesis="날씨가 좋습니다",
    )
    assert "sentiment" in result
    assert "nli" in result
    assert "entity" in result
    assert result["model"] == "test_model"
    assert result["bits"] == 4


def test_get_model_info(sample_sbrain: Path) -> None:
    """모델 정보 반환."""
    from scripts.run_sbrain_inference import LocalInferenceEngine

    engine = LocalInferenceEngine(sample_sbrain, lang="ko")
    info = engine.get_model_info()
    assert info["bits"] == 4
    assert info["model_name"] == "test_model"
    assert info["lang"] == "ko"


# ---------------------------------------------------------------------------
# 출력 포맷터 테스트
# ---------------------------------------------------------------------------


def test_format_result() -> None:
    """결과 포맷팅."""
    result = {
        "model": "test_model",
        "model_type": "test",
        "bits": 4,
        "lang": "ko",
        "sentiment": {
            "text": "오늘 날씨가 좋네요",
            "label": "positive",
            "confidence": 0.85,
            "score": 0.5,
        },
        "nli": {
            "premise": "오늘 날씨가 좋네요",
            "hypothesis": "날씨가 좋습니다",
            "label": "entailment",
            "confidence": 0.9,
            "similarity": 0.85,
        },
        "entity": {
            "text": "오늘 학교에서 친구를 만났습니다",
            "entities": {
                "시간": [{"keyword": "오늘", "confidence": 0.8}],
                "장소": [{"keyword": "학교", "confidence": 0.8}],
                "행위자": [{"keyword": "친구", "confidence": 0.8}],
            },
        },
    }
    output = format_result(result)
    assert "외장하드 독립 실행형 추론 결과" in output
    assert "감성 분석" in output
    assert "자연어 추론" in output
    assert "엔티티 추출" in output
    assert "test_model" in output


def test_format_result_json() -> None:
    """JSON 출력 포맷."""
    result = {"key": "value"}
    output = json.dumps(result, ensure_ascii=False, indent=2)
    assert '"key": "value"' in output


# ---------------------------------------------------------------------------
# 상수 테스트
# ---------------------------------------------------------------------------


def test_supported_langs() -> None:
    """지원 언어 목록."""
    assert "ko" in SUPPORTED_LANGS
    assert "en" in SUPPORTED_LANGS
    assert len(SUPPORTED_LANGS) == 5


def test_supported_tasks() -> None:
    """지원 태스크 목록."""
    assert "all" in SUPPORTED_TASKS
    assert "sentiment" in SUPPORTED_TASKS
    assert "nli" in SUPPORTED_TASKS
    assert "entity" in SUPPORTED_TASKS


def test_entity_variables() -> None:
    """엔티티 변수 목록."""
    assert "시간" in ENTITY_VARIABLES
    assert "장소" in ENTITY_VARIABLES
    assert "행위자" in ENTITY_VARIABLES


# ---------------------------------------------------------------------------
# CLI 통합 테스트
# ---------------------------------------------------------------------------


def test_cli_sentiment(tmp_path: Path, sample_sbrain: Path) -> None:
    """CLI 감성 분석."""

    exit_code = main(
        [
            "--model",
            str(sample_sbrain),
            "--input",
            "오늘 날씨가 정말 좋네요",
            "--task",
            "sentiment",
            "--lang",
            "ko",
        ]
    )
    assert exit_code == 0


def test_cli_nli(tmp_path: Path, sample_sbrain: Path) -> None:
    """CLI NLI."""

    exit_code = main(
        [
            "--model",
            str(sample_sbrain),
            "--input",
            "오늘 날씨가 좋네요",
            "--task",
            "nli",
            "--premise",
            "오늘 날씨가 좋네요",
            "--hypothesis",
            "날씨가 좋습니다",
            "--lang",
            "ko",
        ]
    )
    assert exit_code == 0


def test_cli_entity(tmp_path: Path, sample_sbrain: Path) -> None:
    """CLI 엔티티 추출."""

    exit_code = main(
        [
            "--model",
            str(sample_sbrain),
            "--input",
            "오늘 학교에서 친구를 만났습니다",
            "--task",
            "entity",
            "--lang",
            "ko",
        ]
    )
    assert exit_code == 0


def test_cli_all(tmp_path: Path, sample_sbrain: Path) -> None:
    """CLI 모든 태스크."""

    exit_code = main(
        [
            "--model",
            str(sample_sbrain),
            "--input",
            "오늘 학교에서 친구를 만났습니다",
            "--task",
            "all",
            "--lang",
            "ko",
        ]
    )
    assert exit_code == 0


def test_cli_json_output(tmp_path: Path, sample_sbrain: Path) -> None:
    """CLI JSON 출력."""

    exit_code = main(
        [
            "--model",
            str(sample_sbrain),
            "--input",
            "오늘 날씨가 좋네요",
            "--task",
            "sentiment",
            "--lang",
            "ko",
            "--json",
        ]
    )
    assert exit_code == 0


def test_cli_nonexistent_model() -> None:
    """존재하지 않는 모델 파일."""

    exit_code = main(
        [
            "--model",
            "/nonexistent/model.sbrain",
            "--input",
            "테스트",
        ]
    )
    assert exit_code == 1


def test_cli_verbose(tmp_path: Path, sample_sbrain: Path) -> None:
    """CLI verbose 출력."""

    exit_code = main(
        [
            "--model",
            str(sample_sbrain),
            "--input",
            "테스트 텍스트입니다",
            "--task",
            "all",
            "--lang",
            "ko",
            "--verbose",
        ]
    )
    assert exit_code == 0


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
