#!/usr/bin/env python3
"""
슬라이스 평가 스크립트 테스트
"""

from __future__ import annotations

import json
import tempfile
from pathlib import Path

import pytest

from scripts.slice_evaluation import (
    SLICE_FUNCTIONS,
    _compute_classification_metrics,
    _safe_divide,
    evaluate_multiple_slices,
    evaluate_slices,
    slice_by_domain,
    slice_by_hash_bucket,
    slice_by_label,
    slice_by_language,
    slice_by_text_length,
)

# ---------------------------------------------------------------------------
# 유틸리티 함수 테스트
# ---------------------------------------------------------------------------

def test_safe_divide():
    """안전한 나눗셈."""
    assert _safe_divide(10, 2) == 5.0
    assert _safe_divide(10, 0) == 0.0
    assert _safe_divide(0, 5) == 0.0


def test_compute_classification_metrics_perfect():
    """완벽한 예측."""
    y_true = [0, 1, 0, 1]
    y_pred = [0, 1, 0, 1]
    metrics = _compute_classification_metrics(y_true, y_pred)
    assert metrics["accuracy"] == 1.0
    assert metrics["precision"] == 1.0
    assert metrics["recall"] == 1.0
    assert metrics["f1"] == 1.0
    assert metrics["support"] == 4


def test_compute_classification_metrics_wrong():
    """완전히 틀린 예측."""
    y_true = [0, 0, 0, 0]
    y_pred = [1, 1, 1, 1]
    metrics = _compute_classification_metrics(y_true, y_pred)
    assert metrics["accuracy"] == 0.0
    assert metrics["f1"] == 0.0


def test_compute_classification_metrics_empty():
    """빈 입력."""
    metrics = _compute_classification_metrics([], [])
    assert metrics["accuracy"] == 0.0
    assert metrics["support"] == 0


def test_compute_classification_metrics_multi_class():
    """다중 클래스."""
    y_true = [0, 1, 2, 0, 1, 2]
    y_pred = [0, 1, 2, 0, 1, 1]  # 마지막 하나만 틀림
    metrics = _compute_classification_metrics(y_true, y_pred)
    assert metrics["accuracy"] == round(5 / 6, 4)
    assert "0" in metrics["per_class"]
    assert "1" in metrics["per_class"]
    assert "2" in metrics["per_class"]


# ---------------------------------------------------------------------------
# 슬라이스 함수 테스트
# ---------------------------------------------------------------------------

def test_slice_by_language():
    """언어별 슬라이스."""
    assert slice_by_language({"language": "ko"}) == "ko"
    assert slice_by_language({"language": "en"}) == "en"
    assert slice_by_language({}) is None


def test_slice_by_label():
    """라벨별 슬라이스."""
    assert slice_by_label({"label": "positive"}) == "positive"
    assert slice_by_label({"label": 0}) == "0"
    assert slice_by_label({}) is None


def test_slice_by_text_length():
    """텍스트 길이별 슬라이스."""
    assert slice_by_text_length({"text": "짧음"}) == "short"
    assert slice_by_text_length({"text": "중간 길이의 텍스트입니다 지금 작성 중이에요"}) == "medium"
    assert (
        slice_by_text_length(
            {
                "text": "이것은 매우 긴 텍스트입니다. 이 문장은 텍스트 길이 슬라이스 테스트를 위해 필요한 만큼 길게 작성되었습니다. short_threshold는 20이고 long_threshold는 100이므로 이 텍스트는 100자를 넘어야 long 슬라이스에 속합니다."
            }
        )
        == "long"
    )


def test_slice_by_domain():
    """도메인별 슬라이스."""
    assert slice_by_domain({"text": "대통령이 국회에서 연설했어요"}) == "정치"
    assert slice_by_domain({"text": "주식 시장이 올랐어요"}) == "경제"
    assert slice_by_domain({"text": "인공지능 기술이 발전했어요"}) == "기술"
    assert slice_by_domain({"text": "완전히 unrelated 내용입니다"}) == "기타"


def test_slice_by_hash_bucket():
    """해시 버킷별 슬라이스."""
    result = slice_by_hash_bucket({"text": "hello world"})
    assert result is not None
    assert result.startswith("bucket_")
    assert int(result.split("_")[1]) >= 0


def test_slice_functions_registry():
    """SLICE_FUNCTIONS 레지스트리."""
    assert "language" in SLICE_FUNCTIONS
    assert "label" in SLICE_FUNCTIONS
    assert "text_length" in SLICE_FUNCTIONS
    assert "domain" in SLICE_FUNCTIONS
    assert "hash_bucket" in SLICE_FUNCTIONS


# ---------------------------------------------------------------------------
# 슬라이스 평가 테스트
# ---------------------------------------------------------------------------

def test_evaluate_slices_basic():
    """기본 슬라이스 평가."""
    records = [
        {"language": "ko", "label": 0, "prediction": 0, "text": "안녕하세요"},
        {"language": "ko", "label": 1, "prediction": 1, "text": "반갑습니다"},
        {"language": "en", "label": 0, "prediction": 1, "text": "hello"},
        {"language": "en", "label": 1, "prediction": 1, "text": "world"},
    ]
    result = evaluate_slices(
        records=records,
        slice_func=slice_by_language,
    )
    assert result["total_records"] == 4
    assert result["num_slices"] == 2  # ko, en
    assert "ko" in result["slices"]
    assert "en" in result["slices"]
    assert result["slices"]["ko"]["size"] == 2
    assert result["slices"]["en"]["size"] == 2
    assert result["slices"]["ko"]["metrics"]["accuracy"] == 1.0
    assert result["slices"]["en"]["metrics"]["accuracy"] == 0.5


def test_evaluate_slices_min_size():
    """최소 슬라이스 크기 필터링."""
    records = [
        {"language": "ko", "label": 0, "prediction": 0, "text": "a"},
        {"language": "ko", "label": 1, "prediction": 1, "text": "b"},
        {"language": "en", "label": 0, "prediction": 0, "text": "c"},
        {"language": "en", "label": 1, "prediction": 1, "text": "d"},
        {"language": "ja", "label": 0, "prediction": 0, "text": "e"},
    ]
    result = evaluate_slices(
        records=records,
        slice_func=slice_by_language,
        min_slice_size=2,
    )
    # ja는 1개이므로 제외, ko와 en은 각각 2개이므로 포함
    assert "ja" not in result["slices"]
    assert result["num_slices"] == 2  # ko, en만
    assert result["slices"]["ko"]["size"] == 2
    assert result["slices"]["en"]["size"] == 2


def test_evaluate_slices_best_worst():
    """최고/최악 슬라이스."""
    records = [
        {"language": "ko", "label": 0, "prediction": 0, "text": "a"},
        {"language": "ko", "label": 1, "prediction": 1, "text": "b"},
        {"language": "en", "label": 0, "prediction": 1, "text": "c"},
        {"language": "en", "label": 1, "prediction": 1, "text": "d"},
    ]
    result = evaluate_slices(
        records=records,
        slice_func=slice_by_language,
    )
    assert result["best_slices"][0]["name"] == "ko"
    assert result["best_slices"][0]["f1"] == 1.0
    assert result["worst_slices"][-1]["name"] == "en"
    assert result["worst_slices"][-1]["f1"] < 1.0
    assert result["performance_gap"] > 0


def test_evaluate_slices_performance_tier():
    """성능 등급."""
    records = [
        {"language": "ko", "label": 0, "prediction": 0, "text": "a" * 30},
        {"language": "ko", "label": 1, "prediction": 1, "text": "b" * 30},
        {"language": "ko", "label": 0, "prediction": 0, "text": "c" * 30},
        {"language": "ko", "label": 1, "prediction": 1, "text": "d" * 30},
    ]
    result = evaluate_slices(
        records=records,
        slice_func=slice_by_language,
    )
    assert result["slices"]["ko"]["performance_tier"] == "good"


def test_evaluate_slices_no_predictions():
    """예측 필드가 없는 레코드."""
    records = [
        {"language": "ko", "label": 0, "text": "a"},
    ]
    result = evaluate_slices(
        records=records,
        slice_func=slice_by_language,
    )
    assert result["num_slices"] == 0  # 예측 필드가 없어서 평가 불가


def test_evaluate_multiple_slices():
    """다중 슬라이스 평가."""
    records = [
        {"language": "ko", "label": 0, "prediction": 0, "text": "안녕하세요"},
        {"language": "en", "label": 1, "prediction": 1, "text": "hello"},
        {"language": "ko", "label": 1, "prediction": 1, "text": "반갑습니다"},
    ]
    result = evaluate_multiple_slices(
        records=records,
        slice_names=["language", "label"],
    )
    assert "language" in result["slice_results"]
    assert "label" in result["slice_results"]
    assert "summary" in result


def test_evaluate_multiple_slices_unknown():
    """알려지지 않은 슬라이스 함수."""
    result = evaluate_multiple_slices(
        records=[],
        slice_names=["unknown_slice"],
    )
    assert "error" in result["slice_results"]["unknown_slice"]


# ---------------------------------------------------------------------------
# CLI 테스트
# ---------------------------------------------------------------------------

def test_cli_writes_report():
    """CLI가 보고서 JSON 파일을 생성한다."""
    with tempfile.TemporaryDirectory() as td:
        td = Path(td)
        pred_path = td / "predictions.jsonl"
        output_path = td / "report.json"

        with pred_path.open("w", encoding="utf-8") as f:
            f.write(json.dumps({"language": "ko", "label": 0, "prediction": 0, "text": "안녕하세요"}) + "\n")
            f.write(json.dumps({"language": "en", "label": 1, "prediction": 1, "text": "hello"}) + "\n")

        from scripts.slice_evaluation import main

        exit_code = main(
            [
                "--predictions",
                str(pred_path),
                "--slice",
                "language",
                "--output",
                str(output_path),
            ]
        )

        assert exit_code == 0
        assert output_path.exists()

        report = json.loads(output_path.read_text(encoding="utf-8"))
        assert report["total_records"] == 2
        assert "slices" in report
        assert "overall_metrics" in report


def test_cli_missing_file():
    """존재하지 않는 예측 파일."""
    from scripts.slice_evaluation import main

    exit_code = main(
        [
            "--predictions",
            "/nonexistent/predictions.jsonl",
        ]
    )
    assert exit_code == 1


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
