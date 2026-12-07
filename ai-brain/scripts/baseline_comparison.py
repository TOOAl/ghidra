#!/usr/bin/env python3
"""
Baseline 비교 스크립트 (Baseline Comparison)

현재 모델 성능을 다양한 Baseline과 비교한다.
비교 대상 Baseline:
  1. Majority Class Baseline: 항상 가장 빈번한 클래스를 예측
  2. Random Baseline: 클래스 균등 분포에서 랜덤 예측
  3. Constant Baseline: 항상 특정 값(중간값 등) 예측 (회귀 태스크용)

비교 지표:
  - 정확도 (분류 태스크)
  - 개선도: 모델 성능 - Baseline 성능
  - 상대적 개선률: (모델 성능 - Baseline 성능) / (1.0 - Baseline 성능)

순수 Python 표준 라이브러리만 사용한다.

사용 예:
    python scripts/baseline_comparison.py --results data/evaluation/results/ --output baseline_report.json
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from pathlib import Path

# ---------------------------------------------------------------------------
# 유틸리티
# ---------------------------------------------------------------------------


def _load_json(path: Path) -> dict:
    """JSON 파일을 로드한다."""
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)


def _save_json(path: Path, data: dict) -> None:
    """딕셔너리를 JSON 파일로 저장한다."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=2)


def _majority_class_accuracy(labels: list) -> float:
    """Majority Class Baseline 정확도를 계산한다.

    항상 가장 빈번한 클래스를 예측했을 때의 정확도.
    """
    if not labels:
        return 0.0
    counter = Counter(labels)
    majority_count = counter.most_common(1)[0][1]
    return round(majority_count / len(labels), 4)


def _random_baseline_accuracy(num_classes: int) -> float:
    """Random Baseline 정확도를 계산한다.

    클래스 수에 따라 균등 랜덤 예측 시 기대 정확도 = 1 / num_classes.
    """
    if num_classes <= 0:
        return 0.0
    return round(1.0 / num_classes, 4)


def _constant_baseline_mae(values: list[float], constant: float) -> float:
    """Constant Baseline의 MAE(평균 절대 오차)를 계산한다."""
    if not values:
        return 0.0
    total_error = sum(abs(v - constant) for v in values)
    return round(total_error / len(values), 4)


def _constant_baseline_rmse(values: list[float], constant: float) -> float:
    """Constant Baseline의 RMSE(제곱 평균 제곱근 오차)를 계산한다."""
    if not values:
        return 0.0
    total_squared_error = sum((v - constant) ** 2 for v in values)
    return round((total_squared_error / len(values)) ** 0.5, 4)


def _improvement(model_score: float, baseline_score: float) -> float:
    """모델 성능과 Baseline 성능의 차이(개선도)를 계산한다."""
    return round(model_score - baseline_score, 4)


def _relative_improvement(model_score: float, baseline_score: float) -> float:
    """상대적 개선률을 계산한다.

    (모델 - Baseline) / (1.0 - Baseline)
    Baseline이 1.0이면 분모가 0이 되므로 0.0 반환.
    """
    denominator = 1.0 - baseline_score
    if abs(denominator) < 1e-10:
        return 0.0
    return round((model_score - baseline_score) / denominator, 4)


# ---------------------------------------------------------------------------
# Baseline 비교 함수들
# ---------------------------------------------------------------------------


def compare_classification_baseline(
    model_accuracy: float,
    labels: list,
    task_name: str = "classification",
) -> dict:
    """분류 태스크에서 Baseline과 비교한다.

    Args:
        model_accuracy: 현재 모델의 정확도
        labels: 실제 라벨 리스트 (Baseline 계산용)
        task_name: 태스크 이름

    Returns:
        {
            "task_name": str,
            "model_accuracy": float,
            "baselines": {
                "majority_class": {"accuracy": float, "improvement": float, "relative_improvement": float},
                "random": {"accuracy": float, "improvement": float, "relative_improvement": float},
            },
            "num_classes": int,
            "label_distribution": dict,
            "beats_majority": bool,
            "beats_random": bool,
        }
    """
    num_classes = len(set(labels)) if labels else 0
    label_distribution = dict(Counter(labels))

    majority_acc = _majority_class_accuracy(labels)
    random_acc = _random_baseline_accuracy(num_classes)

    majority_improvement = _improvement(model_accuracy, majority_acc)
    majority_relative = _relative_improvement(model_accuracy, majority_acc)
    random_improvement = _improvement(model_accuracy, random_acc)
    random_relative = _relative_improvement(model_accuracy, random_acc)

    return {
        "task_name": task_name,
        "model_accuracy": model_accuracy,
        "num_classes": num_classes,
        "label_distribution": label_distribution,
        "baselines": {
            "majority_class": {
                "accuracy": majority_acc,
                "improvement": majority_improvement,
                "relative_improvement": majority_relative,
            },
            "random": {
                "accuracy": random_acc,
                "improvement": random_improvement,
                "relative_improvement": random_relative,
            },
        },
        "beats_majority": model_accuracy > majority_acc,
        "beats_random": model_accuracy > random_acc,
    }


def compare_regression_baseline(
    model_mae: float,
    model_rmse: float,
    values: list[float],
    task_name: str = "regression",
) -> dict:
    """회귀 태스크에서 Baseline과 비교한다.

    Args:
        model_mae: 현재 모델의 MAE
        model_rmse: 현재 모델의 RMSE
        values: 실제 타겟 값 리스트 (Constant Baseline 계산용)
        task_name: 태스크 이름

    Returns:
        {
            "task_name": str,
            "model_mae": float,
            "model_rmse": float,
            "baselines": {
                "constant_mean": {"mae": float, "rmse": float, "mae_improvement": float, "rmse_improvement": float},
                "constant_median": {"mae": float, "rmse": float, "mae_improvement": float, "rmse_improvement": float},
            },
            "beats_mean_mae": bool,
            "beats_mean_rmse": bool,
        }
    """
    if not values:
        return {
            "task_name": task_name,
            "model_mae": model_mae,
            "model_rmse": model_rmse,
            "baselines": {},
            "beats_mean_mae": False,
            "beats_mean_rmse": False,
        }

    mean_val = round(sum(values) / len(values), 4)
    sorted_values = sorted(values)
    median_val = sorted_values[len(values) // 2]

    mean_mae = _constant_baseline_mae(values, mean_val)
    mean_rmse = _constant_baseline_rmse(values, mean_val)
    median_mae = _constant_baseline_mae(values, median_val)
    median_rmse = _constant_baseline_rmse(values, median_val)

    # MAE/RMSE는 낮을수록 좋으므로 improvement는 음수일수록 좋음
    mean_mae_improvement = round(mean_mae - model_mae, 4)  # 양수면 모델이 더 나음
    mean_rmse_improvement = round(mean_rmse - model_rmse, 4)
    median_mae_improvement = round(median_mae - model_mae, 4)
    median_rmse_improvement = round(median_rmse - model_rmse, 4)

    return {
        "task_name": task_name,
        "model_mae": model_mae,
        "model_rmse": model_rmse,
        "target_mean": mean_val,
        "target_median": median_val,
        "baselines": {
            "constant_mean": {
                "mae": mean_mae,
                "rmse": mean_rmse,
                "mae_improvement": mean_mae_improvement,
                "rmse_improvement": mean_rmse_improvement,
            },
            "constant_median": {
                "mae": median_mae,
                "rmse": median_rmse,
                "mae_improvement": median_mae_improvement,
                "rmse_improvement": median_rmse_improvement,
            },
        },
        "beats_mean_mae": model_mae < mean_mae,
        "beats_mean_rmse": model_rmse < mean_rmse,
    }


# ---------------------------------------------------------------------------
# 기존 평가 결과 파일에서 모델 성능 추출
# ---------------------------------------------------------------------------


def extract_model_performance_from_results(results_dir: Path) -> dict:
    """data/evaluation/results/ 디렉토리에서 모델 성능을 추출한다.

    Returns:
        {
            "efficient_training": {...},
            "nli_finetuning": {...},
            "nsmc_sentiment": {...},
            ...
        }
    """
    performance: dict = {}

    if not results_dir.exists():
        return performance

    for json_file in sorted(results_dir.glob("*.json")):
        try:
            data = _load_json(json_file)
        except (json.JSONDecodeError, OSError):
            continue

        task = data.get("task", json_file.stem)
        model_name = json_file.stem

        # 정확도 기반 결과
        if "final_val_acc" in data:
            performance[model_name] = {
                "task": task,
                "model_type": data.get("model_type", "unknown"),
                "val_accuracy": data.get("final_val_acc", 0.0),
                "train_accuracy": data.get("final_train_acc", 0.0),
                "train_samples": data.get("train_samples", 0),
                "val_samples": data.get("val_samples", 0),
                "epochs": data.get("epochs", 0),
                "source_file": json_file.name,
            }
        # 테스트 정확도 기반 결과 (NSMC 등)
        elif "test_acc" in data:
            performance[model_name] = {
                "task": task,
                "model_type": data.get("model_type", "unknown"),
                "test_accuracy": data.get("test_acc", 0.0),
                "train_accuracy": data.get("final_train_acc", 0.0),
                "val_accuracy": data.get("final_val_acc", 0.0),
                "train_samples": data.get("train_samples", 0),
                "val_samples": data.get("val_samples", 0),
                "test_samples": data.get("test_samples", 0),
                "epochs": data.get("epochs", 0),
                "source_file": json_file.name,
            }

    return performance


# ---------------------------------------------------------------------------
# 통합 Baseline 비교
# ---------------------------------------------------------------------------


def run_baseline_comparison(
    results_dir: Path,
    labels_data: dict[str, list] | None = None,
    regression_data: dict[str, list[float]] | None = None,
) -> dict:
    """모든 평가 결과에 대해 Baseline 비교를 실행한다.

    Args:
        results_dir: 평가 결과 JSON 파일 디렉토리
        labels_data: {태스크명: [라벨 리스트]} 형태의 분류 라벨 데이터
        regression_data: {태스크명: [타겟 값 리스트]} 형태의 회귀 타겟 데이터

    Returns:
        전체 비교 결과 딕셔너리
    """
    model_performance = extract_model_performance_from_results(results_dir)

    comparison_results: dict = {}
    total_models = 0
    beats_majority_count = 0
    beats_random_count = 0

    for model_name, perf in model_performance.items():
        task = perf.get("task", model_name)
        total_models += 1

        # 분류 태스크 비교
        val_acc = perf.get("val_accuracy")
        test_acc = perf.get("test_accuracy")
        accuracy = val_acc if val_acc is not None else test_acc

        if accuracy is not None and labels_data and task in labels_data:
            labels = labels_data[task]
            classification_result = compare_classification_baseline(
                model_accuracy=accuracy,
                labels=labels,
                task_name=task,
            )
            comparison_results[model_name] = {
                **perf,
                "comparison_type": "classification",
                "baseline_comparison": classification_result,
            }
            if classification_result["beats_majority"]:
                beats_majority_count += 1
            if classification_result["beats_random"]:
                beats_random_count += 1

        # 회귀 태스크 비교
        elif regression_data and task in regression_data:
            # MAE/RMSE가 없으면 더미 값으로 비교 스킵
            comparison_results[model_name] = {
                **perf,
                "comparison_type": "regression",
                "baseline_comparison": {
                    "note": "회귀 비교를 위한 MAE/RMSE 데이터가 필요합니다.",
                },
            }

        else:
            # 비교 데이터가 없으면 기본 정보만 기록
            comparison_results[model_name] = {
                **perf,
                "comparison_type": "unknown",
                "baseline_comparison": {
                    "note": "Baseline 비교를 위한 라벨/타겟 데이터가 없습니다.",
                },
            }

    # 요약 통계
    summary = {
        "total_models": total_models,
        "beats_majority_count": beats_majority_count,
        "beats_random_count": beats_random_count,
        "majority_win_rate": round(beats_majority_count / total_models, 4) if total_models > 0 else 0.0,
        "random_win_rate": round(beats_random_count / total_models, 4) if total_models > 0 else 0.0,
    }

    return {
        "results_dir": str(results_dir),
        "summary": summary,
        "model_comparisons": comparison_results,
    }


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def _parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Baseline 비교 (Majority Class, Random, Constant)"
    )
    parser.add_argument(
        "--results",
        type=str,
        default="data/evaluation/results",
        help="평가 결과 JSON 파일 디렉토리 (기본: data/evaluation/results)",
    )
    parser.add_argument(
        "--labels",
        type=str,
        default=None,
        help="분류 라벨 데이터 JSON 파일 경로 ({태스크명: [라벨 리스트]})",
    )
    parser.add_argument(
        "--regression",
        type=str,
        default=None,
        help="회귀 타겟 데이터 JSON 파일 경로 ({태스크명: [타겟 값 리스트]})",
    )
    parser.add_argument(
        "--output",
        type=str,
        default="baseline_comparison_report.json",
        help="비교 결과 출력 JSON 파일 경로",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = _parse_args(argv)

    results_dir = Path(args.results)
    if not results_dir.exists():
        print(f"오류: 결과 디렉토리가 존재하지 않습니다: {results_dir}", file=sys.stderr)
        return 1

    labels_data: dict[str, list] | None = None
    if args.labels:
        labels_path = Path(args.labels)
        if not labels_path.exists():
            print(f"오류: 라벨 파일이 존재하지 않습니다: {labels_path}", file=sys.stderr)
            return 1
        labels_data = _load_json(labels_path)

    regression_data: dict[str, list[float]] | None = None
    if args.regression:
        regression_path = Path(args.regression)
        if not regression_path.exists():
            print(f"오류: 회귀 데이터 파일이 존재하지 않습니다: {regression_path}", file=sys.stderr)
            return 1
        regression_data = _load_json(regression_path)

    result = run_baseline_comparison(
        results_dir=results_dir,
        labels_data=labels_data,
        regression_data=regression_data,
    )

    output_path = Path(args.output)
    _save_json(output_path, result)

    print("=" * 60)
    print("Baseline 비교 결과")
    print("=" * 60)
    print(f"총 모델 수: {result['summary']['total_models']}")
    print(f"Majority Baseline 이긴 모델: {result['summary']['beats_majority_count']}")
    print(f"Random Baseline 이긴 모델: {result['summary']['beats_random_count']}")
    print(f"Majority 승률: {result['summary']['majority_win_rate']}")
    print(f"Random 승률: {result['summary']['random_win_rate']}")
    print()
    for model_name, comparison in result["model_comparisons"].items():
        bc = comparison.get("baseline_comparison", {})
        if bc.get("comparison_type") == "classification":
            baselines = bc.get("baselines", {})
            print(f"  [{model_name}]")
            print(f"    태스크: {bc.get('task_name', 'unknown')}")
            print(f"    모델 정확도: {bc.get('model_accuracy', 'N/A')}")
            print(f"    Majority Class: {baselines.get('majority_class', {}).get('accuracy', 'N/A')} "
                  f"(개선도: {baselines.get('majority_class', {}).get('improvement', 'N/A')})")
            print(f"    Random: {baselines.get('random', {}).get('accuracy', 'N/A')} "
                  f"(개선도: {baselines.get('random', {}).get('improvement', 'N/A')})")
            print(f"    Majority 이김: {bc.get('beats_majority', False)}, Random 이김: {bc.get('beats_random', False)}")
        else:
            print(f"  [{model_name}] {comparison.get('comparison_type', 'unknown')} - {bc.get('note', '')}")
    print("=" * 60)
    print(f"보고서 저장: {output_path}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())

__all__ = [
    "compare_classification_baseline",
    "compare_regression_baseline",
    "run_baseline_comparison",
    "extract_model_performance_from_results",
    "_majority_class_accuracy",
    "_random_baseline_accuracy",
]
