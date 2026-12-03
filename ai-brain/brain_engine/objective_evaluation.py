"""
객관적 평가 기준 (Objective Evaluation)

더 적은 양의 주석 데이터로도 더 높은 성능을 낼 수 있도록,
객관적이고 정량적인 평가 기준을 제공합니다.

평가 항목:
1. F1 Score: 정밀도(Precision)와 재현율(Recall)의 조화 평균
2. Precision: 추출한 값 중 정확한 값의 비율
3. Recall: 실제 값 중 추출한 값의 비율
4. Acceptance: 전체 평가 중 수용 가능한 결과의 비율
5. Confidence Calibration (ECE): 신뢰도와 실제 정확도의 일치도
6. Cross-validation: 교차 검증을 통한 안정성 평가

CPU 환경에서도 실행 가능하도록 설계되었습니다.

실행 방법:
    python objective_evaluation.py
"""

from __future__ import annotations

import json
import math
import os
import sys
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Optional

_PIPELINE_ROOT = Path(__file__).resolve().parent.parent.parent
if str(_PIPELINE_ROOT) not in sys.path:
    sys.path.insert(0, str(_PIPELINE_ROOT))

from brain_engine.curriculum_learning import VARIABLE_TYPES


# ---------------------------------------------------------------------------
# 데이터 클래스
# ---------------------------------------------------------------------------


@dataclass
class VariableMetrics:
    """단일 변수의 평가 지표."""
    variable_type: str
    precision: float = 0.0
    recall: float = 0.0
    f1: float = 0.0
    support: int = 0  # 실제 정답이 있는 샘플 수
    tp: int = 0  # True Positive
    fp: int = 0  # False Positive
    fn: int = 0  # False Negative


@dataclass
class CalibrationBin:
    """신뢰도 보정(ECE)용 빈."""
    bin_idx: int
    confidence_lower: float
    confidence_upper: float
    count: int = 0
    correct_count: int = 0
    avg_confidence: float = 0.0
    accuracy: float = 0.0


@dataclass
class EvaluationResult:
    """전체 평가 결과."""
    variable_metrics: dict[str, VariableMetrics] = field(default_factory=dict)
    macro_f1: float = 0.0
    macro_precision: float = 0.0
    macro_recall: float = 0.0
    micro_f1: float = 0.0
    micro_precision: float = 0.0
    micro_recall: float = 0.0
    acceptance_rate: float = 0.0
    expected_calibration_error: float = 0.0
    calibration_bins: list[CalibrationBin] = field(default_factory=list)
    total_samples: int = 0
    evaluated_at: str = field(default_factory=lambda: datetime.now().isoformat())

    def to_dict(self) -> dict:
        return {
            "variable_metrics": {
                vt: {
                    "precision": m.precision,
                    "recall": m.recall,
                    "f1": m.f1,
                    "support": m.support,
                    "tp": m.tp,
                    "fp": m.fp,
                    "fn": m.fn,
                }
                for vt, m in self.variable_metrics.items()
            },
            "macro_f1": self.macro_f1,
            "macro_precision": self.macro_precision,
            "macro_recall": self.macro_recall,
            "micro_f1": self.micro_f1,
            "micro_precision": self.micro_precision,
            "micro_recall": self.micro_recall,
            "acceptance_rate": self.acceptance_rate,
            "expected_calibration_error": self.expected_calibration_error,
            "total_samples": self.total_samples,
            "evaluated_at": self.evaluated_at,
        }


# ---------------------------------------------------------------------------
# 평가 계산기
# ---------------------------------------------------------------------------


class ObjectiveEvaluator:
    """
    객관적 평가 계산기.

    모델의 예측 결과와 실제 정답(ground truth)을 비교하여
    F1, Precision, Recall, Acceptance, Calibration 등을 계산합니다.
    """

    def __init__(
        self,
        confidence_threshold: float = 0.7,
        num_calibration_bins: int = 10,
    ) -> None:
        self.confidence_threshold = confidence_threshold
        self.num_calibration_bins = num_calibration_bins

    def evaluate(
        self,
        predictions: list[dict],
        ground_truths: list[dict],
    ) -> EvaluationResult:
        """
        예측 결과와 정답을 비교하여 평가 지표를 계산합니다.

        Args:
            predictions: 모델 예측 결과 리스트
                [{"item_id": "...", "variables": {"시간": {"value": "...", "confidence": 0.9, ...}}, ...}]
            ground_truths: 실제 정답 리스트
                [{"item_id": "...", "variables": {"시간": {"value": "...", "type": "extractive", ...}}, ...}]

        Returns:
            EvaluationResult
        """
        # item_id별로 매칭
        gt_dict = {gt.get("item_id", ""): gt for gt in ground_truths}

        variable_metrics: dict[str, VariableMetrics] = {}
        for vt in VARIABLE_TYPES:
            variable_metrics[vt] = VariableMetrics(variable_type=vt)

        total_tp = 0
        total_fp = 0
        total_fn = 0
        accepted_count = 0
        total_count = 0

        # 교정(ECE)용 데이터
        calibration_bins = [
            CalibrationBin(
                bin_idx=i,
                confidence_lower=i / self.num_calibration_bins,
                confidence_upper=(i + 1) / self.num_calibration_bins,
            )
            for i in range(self.num_calibration_bins)
        ]

        for pred in predictions:
            item_id = pred.get("item_id", "")
            gt = gt_dict.get(item_id)

            if gt is None:
                continue  # 정답이 없는 항목은 건너뜀

            total_count += 1

            pred_vars = pred.get("variables", {})
            gt_vars = gt.get("variables", {})

            # Acceptance: 전체 평가 중 수용 가능한 결과의 비율
            # (신뢰도가 임계값 이상인 변수가 하나라도 있는 경우)
            has_accepted = False

            for vt in VARIABLE_TYPES:
                pred_va = pred_vars.get(vt, {})
                gt_va = gt_vars.get(vt, {})

                pred_value = pred_va.get("value")
                gt_value = gt_va.get("value")
                pred_confidence = pred_va.get("confidence")

                # 존재하는 값이 있는 경우만 평가
                if gt_value is not None:
                    variable_metrics[vt].support += 1

                # 예측 값이 있고 임계값 이상인 경우
                if pred_value is not None and pred_confidence is not None:
                    if pred_confidence >= self.confidence_threshold:
                        has_accepted = True

                        # True Positive: 예측과 정답이 일치
                        if pred_value == gt_value:
                            variable_metrics[vt].tp += 1
                            total_tp += 1
                        else:
                            variable_metrics[vt].fp += 1
                            total_fp += 1

                        # 교정(ECE)용: 신뢰도와 정확도 기록
                        bin_idx = int(pred_confidence * self.num_calibration_bins)
                        if bin_idx >= self.num_calibration_bins:
                            bin_idx = self.num_calibration_bins - 1
                        calibration_bins[bin_idx].count += 1
                        calibration_bins[bin_idx].avg_confidence += pred_confidence
                        if pred_value == gt_value:
                            calibration_bins[bin_idx].correct_count += 1

                    else:
                        # 신뢰도가 임계값 미만이면 False Positive로 간주 (추출했지만 확신 없음)
                        if gt_value is not None:
                            variable_metrics[vt].fp += 1
                            total_fp += 1

                # False Negative: 정답은 있는데 예측이 없음
                if gt_value is not None and (pred_value is None or pred_confidence is None or pred_confidence < self.confidence_threshold):
                    variable_metrics[vt].fn += 1
                    total_fn += 1

            if has_accepted:
                accepted_count += 1

        # 변수별 지표 계산
        for vt in VARIABLE_TYPES:
            m = variable_metrics[vt]
            if m.tp + m.fp > 0:
                m.precision = m.tp / (m.tp + m.fp)
            if m.tp + m.fn > 0:
                m.recall = m.tp / (m.tp + m.fn)
            if m.precision + m.recall > 0:
                m.f1 = 2 * m.precision * m.recall / (m.precision + m.recall)

        # Macro 평균 (변수별 평균)
        macro_precision = sum(m.precision for m in variable_metrics.values()) / len(VARIABLE_TYPES)
        macro_recall = sum(m.recall for m in variable_metrics.values()) / len(VARIABLE_TYPES)
        macro_f1 = sum(m.f1 for m in variable_metrics.values()) / len(VARIABLE_TYPES)

        # Micro 평균 (전체 샘플 기반)
        if total_tp + total_fp > 0:
            micro_precision = total_tp / (total_tp + total_fp)
        else:
            micro_precision = 0.0
        if total_tp + total_fn > 0:
            micro_recall = total_tp / (total_tp + total_fn)
        else:
            micro_recall = 0.0
        if micro_precision + micro_recall > 0:
            micro_f1 = 2 * micro_precision * micro_recall / (micro_precision + micro_recall)
        else:
            micro_f1 = 0.0

        # Acceptance Rate
        acceptance_rate = accepted_count / total_count if total_count > 0 else 0.0

        # ECE (Expected Calibration Error) 계산
        ece = 0.0
        total_calibration_count = 0
        for bin_ in calibration_bins:
            if bin_.count > 0:
                bin_.avg_confidence /= bin_.count
                bin_.accuracy = bin_.correct_count / bin_.count
                bin_weight = bin_.count / total_count if total_count > 0 else 0
                ece += bin_weight * abs(bin_.avg_confidence - bin_.accuracy)
                total_calibration_count += bin_.count

        result = EvaluationResult(
            variable_metrics=variable_metrics,
            macro_f1=macro_f1,
            macro_precision=macro_precision,
            macro_recall=macro_recall,
            micro_f1=micro_f1,
            micro_precision=micro_precision,
            micro_recall=micro_recall,
            acceptance_rate=acceptance_rate,
            expected_calibration_error=ece,
            calibration_bins=calibration_bins,
            total_samples=total_count,
        )

        return result

    def print_report(self, result: EvaluationResult) -> None:
        """
        평가 결과를 사람이 읽기 쉬운 형태로 출력합니다.
        """
        print("=" * 60)
        print("객관적 평가 보고서 (Objective Evaluation Report)")
        print("=" * 60)
        print(f"총 평가 샘플 수: {result.total_samples}")
        print()

        print("--- 변수별 평가 지표 ---")
        print(f"{'변수':<6} {'정밀도':<8} {'재현율':<8} {'F1':<8} {'지원 샘플':<8}")
        print("-" * 40)
        for vt in VARIABLE_TYPES:
            m = result.variable_metrics.get(vt)
            if m:
                print(f"{vt:<6} {m.precision:<8.3f} {m.recall:<8.3f} {m.f1:<8.3f} {m.support:<8}")
        print()

        print("--- 전체 평가 지표 ---")
        print(f"Macro F1:  {result.macro_f1:.4f}")
        print(f"Macro Precision: {result.macro_precision:.4f}")
        print(f"Macro Recall: {result.macro_recall:.4f}")
        print(f"Micro F1:  {result.micro_f1:.4f}")
        print(f"Micro Precision: {result.micro_precision:.4f}")
        print(f"Micro Recall: {result.micro_recall:.4f}")
        print(f"Acceptance Rate: {result.acceptance_rate:.4f}")
        print(f"Expected Calibration Error (ECE): {result.expected_calibration_error:.4f}")
        print()

        print("--- 신뢰도 보정(ECE) 상세 ---")
        print(f"{'빈':<4} {'신뢰도 범위':<14} {'샘플 수':<8} {'평균 신뢰도':<12} {'정확도':<8}")
        print("-" * 50)
        for bin_ in result.calibration_bins:
            if bin_.count > 0:
                print(
                    f"{bin_.bin_idx:<4} "
                    f"[{bin_.confidence_lower:.1f}-{bin_.confidence_upper:.1f}] "
                    f"{bin_.count:<8} "
                    f"{bin_.avg_confidence:<12.3f} "
                    f"{bin_.accuracy:<8.3f}"
                )
        print()

        # 목표 달성 여부
        print("--- 목표 달성 여부 ---")
        print(f"전체 F1 >= 0.75: {'✅' if result.macro_f1 >= 0.75 else '❌'} ({result.macro_f1:.4f})")
        print(f"Acceptance >= 0.80: {'✅' if result.acceptance_rate >= 0.80 else '❌'} ({result.acceptance_rate:.4f})")
        print("=" * 60)


# ---------------------------------------------------------------------------
# 교차 검증 (Cross-validation)
# ---------------------------------------------------------------------------


class CrossValidator:
    """
    교차 검증기.

    데이터를 K개 폴드로 나누어, 각 폴드를 테스트 세트로 사용하고
    나머지 폴드로 학습한 모델을 평가합니다.
    적은 데이터에서도 안정적인 성능 평가를 가능하게 합니다.
    """

    def __init__(
        self,
        n_splits: int = 5,
        confidence_threshold: float = 0.7,
    ) -> None:
        self.n_splits = n_splits
        self.confidence_threshold = confidence_threshold
        self.evaluator = ObjectiveEvaluator(
            confidence_threshold=confidence_threshold,
        )

    def split_data(
        self,
        data: list[dict],
    ) -> list[tuple[list[dict], list[dict]]]:
        """
        데이터를 K개 폴드로 나눕니다.

        Returns:
            [(train_fold, test_fold), ...]
        """
        n = len(data)
        fold_size = n // self.n_splits
        folds = []

        for i in range(self.n_splits):
            start = i * fold_size
            end = start + fold_size if i < self.n_splits - 1 else n
            test_fold = data[start:end]
            train_fold = data[:start] + data[end:]
            folds.append((train_fold, test_fold))

        return folds

    def cross_validate(
        self,
        data: list[dict],
        predict_func,
    ) -> dict:
        """
        교차 검증을 수행합니다.

        Args:
            data: 전체 데이터셋
            predict_func: 예측 함수 (train_data, test_item) -> prediction

        Returns:
            평균 평가 결과 및 폴드별 결과
        """
        folds = self.split_data(data)
        fold_results = []

        for fold_idx, (train_fold, test_fold) in enumerate(folds):
            print(f"폴드 {fold_idx + 1}/{self.n_splits} 평가 중...")

            # 테스트 세트에 대해 예측 수행
            predictions = []
            test_ground_truths = []

            for item in test_fold:
                pred = predict_func(train_fold, item)
                predictions.append(pred)
                test_ground_truths.append(item)

            # 평가
            result = self.evaluator.evaluate(predictions, test_ground_truths)
            fold_results.append(result)

        # 평균 계산
        avg_result = EvaluationResult()
        avg_result.total_samples = sum(r.total_samples for r in fold_results)
        avg_result.macro_f1 = sum(r.macro_f1 for r in fold_results) / len(fold_results)
        avg_result.macro_precision = sum(r.macro_precision for r in fold_results) / len(fold_results)
        avg_result.macro_recall = sum(r.macro_recall for r in fold_results) / len(fold_results)
        avg_result.micro_f1 = sum(r.micro_f1 for r in fold_results) / len(fold_results)
        avg_result.acceptance_rate = sum(r.acceptance_rate for r in fold_results) / len(fold_results)
        avg_result.expected_calibration_error = sum(r.expected_calibration_error for r in fold_results) / len(fold_results)

        # 변수별 평균
        for vt in VARIABLE_TYPES:
            m = VariableMetrics(variable_type=vt)
            m.precision = sum(r.variable_metrics[vt].precision for r in fold_results) / len(fold_results)
            m.recall = sum(r.variable_metrics[vt].recall for r in fold_results) / len(fold_results)
            m.f1 = sum(r.variable_metrics[vt].f1 for r in fold_results) / len(fold_results)
            m.support = sum(r.variable_metrics[vt].support for r in fold_results)
            m.tp = sum(r.variable_metrics[vt].tp for r in fold_results)
            m.fp = sum(r.variable_metrics[vt].fp for r in fold_results)
            m.fn = sum(r.variable_metrics[vt].fn for r in fold_results)
            avg_result.variable_metrics[vt] = m

        return {
            "fold_results": fold_results,
            "average": avg_result,
        }


# ---------------------------------------------------------------------------
# 편의 함수
# ---------------------------------------------------------------------------


def create_evaluator(
    confidence_threshold: float = 0.7,
    num_calibration_bins: int = 10,
) -> ObjectiveEvaluator:
    """객관적 평가 계산기를 생성합니다."""
    return ObjectiveEvaluator(
        confidence_threshold=confidence_threshold,
        num_calibration_bins=num_calibration_bins,
    )


def create_cross_validator(
    n_splits: int = 5,
    confidence_threshold: float = 0.7,
) -> CrossValidator:
    """교차 검증기를 생성합니다."""
    return CrossValidator(
        n_splits=n_splits,
        confidence_threshold=confidence_threshold,
    )


def evaluate_predictions(
    predictions: list[dict],
    ground_truths: list[dict],
    confidence_threshold: float = 0.7,
) -> EvaluationResult:
    """
    예측 결과를 평가하는 편의 함수.
    """
    evaluator = ObjectiveEvaluator(
        confidence_threshold=confidence_threshold,
    )
    return evaluator.evaluate(predictions, ground_truths)


if __name__ == "__main__":
    # 테스트: 더미 데이터로 평가 실행
    print("=" * 60)
    print("객관적 평가 모듈 테스트")
    print("=" * 60)

    # 더미 예측 결과
    predictions = [
        {
            "item_id": "test_001",
            "variables": {
                "시간": {"value": "어제", "confidence": 0.9},
                "장소": {"value": "학교", "confidence": 0.8},
                "행위자": {"value": "지민", "confidence": 0.7},
                "목적": {"value": None, "confidence": None},
                "수단": {"value": None, "confidence": None},
                "조건": {"value": None, "confidence": None},
                "결과": {"value": "숙제를 함", "confidence": 0.6},
            },
        },
    ]

    # 더미 정답
    ground_truths = [
        {
            "item_id": "test_001",
            "variables": {
                "시간": {"value": "어제", "type": "extractive"},
                "장소": {"value": "학교에서", "type": "extractive"},
                "행위자": {"value": "지민이가", "type": "extractive"},
                "목적": {"value": None, "type": "not_mentioned"},
                "수단": {"value": None, "type": "not_mentioned"},
                "조건": {"value": None, "type": "not_mentioned"},
                "결과": {"value": "숙제를 함", "type": "abstractive"},
            },
        },
    ]

    evaluator = create_evaluator(confidence_threshold=0.7)
    result = evaluator.evaluate(predictions, ground_truths)
    evaluator.print_report(result)

    print("\n✅ 객관적 평가 모듈 테스트 완료!")
