#!/usr/bin/env python3
"""
Baseline 비교 스크립트 테스트
"""

from __future__ import annotations

import json
import tempfile
from pathlib import Path

import pytest

from scripts.baseline_comparison import (
    _constant_baseline_mae,
    _constant_baseline_rmse,
    _improvement,
    _majority_class_accuracy,
    _random_baseline_accuracy,
    _relative_improvement,
    compare_classification_baseline,
    compare_regression_baseline,
    extract_model_performance_from_results,
    run_baseline_comparison,
)

# ---------------------------------------------------------------------------
# 유틸리티 함수 테스트
# ---------------------------------------------------------------------------

def test_majority_class_accuracy():
    """Majority Class Baseline 정확도."""
    labels = [0, 0, 0, 1, 1]  # 0이 3개, 1이 2개
    acc = _majority_class_accuracy(labels)
    assert acc == 0.6  # 3/5


def test_majority_class_accuracy_empty():
    """빈 라벨."""
    assert _majority_class_accuracy([]) == 0.0


def test_majority_class_accuracy_single_class():
    """단일 클래스."""
    labels = [1, 1, 1, 1]
    assert _majority_class_accuracy(labels) == 1.0


def test_random_baseline_accuracy():
    """Random Baseline 정확도."""
    assert _random_baseline_accuracy(2) == 0.5
    assert _random_baseline_accuracy(3) == round(1 / 3, 4)
    assert _random_baseline_accuracy(10) == 0.1


def test_random_baseline_accuracy_zero_classes():
    """클래스 0개."""
    assert _random_baseline_accuracy(0) == 0.0


def test_improvement():
    """개선도 계산."""
    assert _improvement(0.8, 0.5) == 0.3
    assert _improvement(0.5, 0.8) == -0.3
    assert _improvement(0.5, 0.5) == 0.0


def test_relative_improvement():
    """상대적 개선률."""
    # (0.8 - 0.5) / (1.0 - 0.5) = 0.3 / 0.5 = 0.6
    assert _relative_improvement(0.8, 0.5) == 0.6
    # 모델이 baseline보다 나쁨
    assert _relative_improvement(0.4, 0.5) == -0.2
    # baseline이 1.0이면 분모가 0
    assert _relative_improvement(1.0, 1.0) == 0.0


def test_constant_baseline_mae():
    """Constant Baseline MAE."""
    values = [1.0, 2.0, 3.0, 4.0, 5.0]
    mae = _constant_baseline_mae(values, 3.0)
    # |1-3|+|2-3|+|3-3|+|4-3|+|5-3| = 2+1+0+1+2 = 6, /5 = 1.2
    assert mae == 1.2


def test_constant_baseline_mae_empty():
    """빈 값."""
    assert _constant_baseline_mae([], 0.0) == 0.0


def test_constant_baseline_rmse():
    """Constant Baseline RMSE."""
    values = [1.0, 2.0, 3.0]
    rmse = _constant_baseline_rmse(values, 2.0)
    # ((1-2)^2 + (2-2)^2 + (3-2)^2) / 3 = (1+0+1)/3 = 2/3, sqrt = 0.8165
    assert rmse == round((2 / 3) ** 0.5, 4)


# ---------------------------------------------------------------------------
# 분류 Baseline 비교 테스트
# ---------------------------------------------------------------------------

def test_compare_classification_baseline_beats_both():
    """모델이 두 Baseline을 모두 이기는 경우."""
    result = compare_classification_baseline(
        model_accuracy=0.8,
        labels=[0, 0, 0, 1, 1],  # majority = 0.6
        task_name="test_task",
    )
    assert result["model_accuracy"] == 0.8
    assert result["num_classes"] == 2
    assert result["beats_majority"] is True
    assert result["beats_random"] is True
    assert result["baselines"]["majority_class"]["accuracy"] == 0.6
    assert result["baselines"]["majority_class"]["improvement"] == 0.2
    assert result["baselines"]["random"]["accuracy"] == 0.5
    assert result["baselines"]["random"]["improvement"] == 0.3


def test_compare_classification_baseline_loses_to_majority():
    """모델이 Majority Baseline에 지는 경우."""
    result = compare_classification_baseline(
        model_accuracy=0.5,
        labels=[0, 0, 0, 1, 1],  # majority = 0.6
        task_name="test_task",
    )
    assert result["beats_majority"] is False
    assert result["baselines"]["majority_class"]["improvement"] == -0.1


def test_compare_classification_baseline_empty_labels():
    """빈 라벨."""
    result = compare_classification_baseline(
        model_accuracy=0.5,
        labels=[],
        task_name="empty",
    )
    assert result["num_classes"] == 0
    assert result["baselines"]["majority_class"]["accuracy"] == 0.0
    assert result["baselines"]["random"]["accuracy"] == 0.0


def test_compare_classification_baseline_three_classes():
    """3개 클래스."""
    labels = [0, 0, 1, 1, 2, 2]  # 각 클래스 2개씩, majority = 2/6 = 0.3333
    result = compare_classification_baseline(
        model_accuracy=0.6,
        labels=labels,
        task_name="three_class",
    )
    assert result["num_classes"] == 3
    assert result["baselines"]["majority_class"]["accuracy"] == round(2 / 6, 4)
    assert result["baselines"]["random"]["accuracy"] == round(1 / 3, 4)


# ---------------------------------------------------------------------------
# 회귀 Baseline 비교 테스트
# ---------------------------------------------------------------------------

def test_compare_regression_baseline_beats_mean():
    """모델이 Constant Mean Baseline을 이기는 경우."""
    values = [1.0, 2.0, 3.0, 4.0, 5.0]  # mean = 3.0
    # mean에 대한 MAE = 1.2, 모델 MAE = 0.5 (더 나음)
    result = compare_regression_baseline(
        model_mae=0.5,
        model_rmse=0.6,
        values=values,
        task_name="regression_task",
    )
    assert result["model_mae"] == 0.5
    assert result["baselines"]["constant_mean"]["mae"] == 1.2
    assert result["baselines"]["constant_mean"]["mae_improvement"] == 0.7  # 1.2 - 0.5
    assert result["beats_mean_mae"] is True


def test_compare_regression_baseline_loses_to_mean():
    """모델이 Constant Mean Baseline에 지는 경우."""
    values = [1.0, 2.0, 3.0, 4.0, 5.0]
    result = compare_regression_baseline(
        model_mae=2.0,
        model_rmse=2.5,
        values=values,
        task_name="regression_task",
    )
    assert result["beats_mean_mae"] is False  # 2.0 > 1.2


def test_compare_regression_baseline_empty():
    """빈 값."""
    result = compare_regression_baseline(
        model_mae=0.5,
        model_rmse=0.6,
        values=[],
        task_name="empty",
    )
    assert result["baselines"] == {}


# ---------------------------------------------------------------------------
# 추출 함수 테스트
# ---------------------------------------------------------------------------

def test_extract_model_performance_from_results():
    """평가 결과 디렉토리에서 모델 성능 추출."""
    with tempfile.TemporaryDirectory() as td:
        td = Path(td)
        results_dir = td / "results"
        results_dir.mkdir()

        # 효율적 학습 결과
        (results_dir / "efficient_train_result.json").write_text(
            json.dumps({
                "task": "korean_encoder_efficient_training",
                "model_type": "student_low_rank",
                "final_val_acc": 0.29,
                "final_train_acc": 0.3467,
                "train_samples": 900,
                "val_samples": 100,
                "epochs": 3,
            }),
            encoding="utf-8",
        )
        # NSMC 결과
        (results_dir / "nsmc_train_result.json").write_text(
            json.dumps({
                "task": "nsmc_sentiment_pretraining",
                "test_acc": 0.75,
                "final_val_acc": 0.792,
                "final_train_acc": 0.8306,
                "train_samples": 10000,
                "val_samples": 1000,
                "test_samples": 2000,
                "epochs": 5,
            }),
            encoding="utf-8",
        )

        performance = extract_model_performance_from_results(results_dir)
        assert "efficient_train_result" in performance
        assert "nsmc_train_result" in performance
        assert performance["efficient_train_result"]["val_accuracy"] == 0.29
        # NSMC에는 final_val_acc도 있으므로 val_accuracy로 추출됨
        assert performance["nsmc_train_result"]["val_accuracy"] == 0.792


def test_extract_model_performance_empty_dir():
    """빈 디렉토리."""
    with tempfile.TemporaryDirectory() as td:
        td = Path(td)
        results_dir = td / "empty_results"
        results_dir.mkdir()
        performance = extract_model_performance_from_results(results_dir)
        assert performance == {}


# ---------------------------------------------------------------------------
# 통합 비교 테스트
# ---------------------------------------------------------------------------

def test_run_baseline_comparison_classification():
    """분류 태스크 Baseline 비교."""
    with tempfile.TemporaryDirectory() as td:
        td = Path(td)
        results_dir = td / "results"
        results_dir.mkdir()
        labels_path = td / "labels.json"

        # 결과 파일
        (results_dir / "efficient_train_result.json").write_text(
            json.dumps({
                "task": "korean_encoder_efficient_training",
                "final_val_acc": 0.5,
                "final_train_acc": 0.6,
                "train_samples": 900,
                "val_samples": 100,
                "epochs": 3,
            }),
            encoding="utf-8",
        )

        # 라벨 데이터 (majority = 0.6)
        labels_data = {
            "korean_encoder_efficient_training": [0, 0, 0, 1, 1],
        }
        labels_path.write_text(json.dumps(labels_data), encoding="utf-8")

        result = run_baseline_comparison(
            results_dir=results_dir,
            labels_data=labels_data,
        )

        assert result["summary"]["total_models"] == 1
        assert result["summary"]["beats_majority_count"] == 0  # 0.5 < 0.6
        assert result["summary"]["beats_random_count"] == 0  # 0.5 > 0.5 is False

        comparison = result["model_comparisons"]["efficient_train_result"]
        assert comparison["comparison_type"] == "classification"
        bc = comparison["baseline_comparison"]
        assert bc["beats_majority"] is False
        assert bc["beats_random"] is False  # 0.5 > 0.5 is False


def test_run_baseline_comparison_no_labels():
    """라벨 데이터가 없는 경우."""
    with tempfile.TemporaryDirectory() as td:
        td = Path(td)
        results_dir = td / "results"
        results_dir.mkdir()

        (results_dir / "efficient_train_result.json").write_text(
            json.dumps({
                "task": "test_task",
                "final_val_acc": 0.5,
            }),
            encoding="utf-8",
        )

        result = run_baseline_comparison(results_dir=results_dir)
        comparison = result["model_comparisons"]["efficient_train_result"]
        assert comparison["comparison_type"] == "unknown"
        assert "note" in comparison["baseline_comparison"]


def test_run_baseline_comparison_empty_dir():
    """빈 결과 디렉토리."""
    with tempfile.TemporaryDirectory() as td:
        td = Path(td)
        results_dir = td / "empty"
        results_dir.mkdir()

        result = run_baseline_comparison(results_dir=results_dir)
        assert result["summary"]["total_models"] == 0
        assert result["summary"]["majority_win_rate"] == 0.0


def test_cli_writes_report():
    """CLI가 보고서 JSON 파일을 생성한다."""
    with tempfile.TemporaryDirectory() as td:
        td = Path(td)
        results_dir = td / "results"
        results_dir.mkdir()
        labels_path = td / "labels.json"
        output_path = td / "report.json"

        (results_dir / "model_a.json").write_text(
            json.dumps({
                "task": "task_a",
                "final_val_acc": 0.8,
            }),
            encoding="utf-8",
        )

        labels_data = {
            "task_a": [0, 0, 1, 1],  # majority = 0.5, random = 0.5
        }
        labels_path.write_text(json.dumps(labels_data), encoding="utf-8")

        from scripts.baseline_comparison import main

        exit_code = main(
            [
                "--results",
                str(results_dir),
                "--labels",
                str(labels_path),
                "--output",
                str(output_path),
            ]
        )

        assert exit_code == 0
        assert output_path.exists()

        report = json.loads(output_path.read_text(encoding="utf-8"))
        assert report["summary"]["total_models"] == 1
        assert "model_comparisons" in report


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
