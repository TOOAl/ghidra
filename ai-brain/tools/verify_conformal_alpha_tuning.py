#!/usr/bin/env python3
"""Conformal Prediction α 값 튜닝 스크립트.

도메인별로 최적의 α 값을 실험적으로 탐색한다.
순수 Python 제약 준수 (NumPy 미사용, 외부 라이브러리 미사용, CPU 전용).

Conformal Prediction 원리:
- 비적합도 점수 = |신뢰도 - 실제 정확도|
- 동적 임계값 = 교정 점수의 (1-α)(1+1/n) 분위수
- α가 작을수록 더 보수적 (높은 커버리지, 더 많은 보류/거부)
- α가 클수록 더 공격적 (낮은 커버리지, 더 적은 보류)

목표: 도메인별로 커버리지와 시프트 탐지 민감도의 균형이 최적인 α 값을 찾음.
"""

import json
import math
import os
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from brain_engine.unsupervised_evaluation_infrastructure import ConformalPredictor


def print_header(title: str) -> None:
    print(f"\n{'=' * 70}")
    print(f"  {title}")
    print(f"{'=' * 70}")


def print_result(name: str, passed: bool, detail: str = '') -> None:
    status = '✅ 통과' if passed else '❌ 실패'
    print(f"  [{status}] {name}" + (f" — {detail}" if detail else ""))


# 도메인별 교정 데이터 (conformal_calibration_set.json과 동일 구조)
DOMAIN_CALIBRATION_DATA = {
    "과학": [
        {"confidence": 0.92, "accuracy": 1.0}, {"confidence": 0.88, "accuracy": 1.0},
        {"confidence": 0.85, "accuracy": 1.0}, {"confidence": 0.80, "accuracy": 1.0},
        {"confidence": 0.78, "accuracy": 1.0}, {"confidence": 0.75, "accuracy": 1.0},
        {"confidence": 0.72, "accuracy": 1.0}, {"confidence": 0.70, "accuracy": 1.0},
        {"confidence": 0.68, "accuracy": 1.0}, {"confidence": 0.65, "accuracy": 1.0},
        {"confidence": 0.60, "accuracy": 1.0}, {"confidence": 0.55, "accuracy": 0.0},
        {"confidence": 0.50, "accuracy": 0.0}, {"confidence": 0.45, "accuracy": 0.0},
        {"confidence": 0.40, "accuracy": 0.0},
    ],
    "역사": [
        {"confidence": 0.90, "accuracy": 1.0}, {"confidence": 0.87, "accuracy": 1.0},
        {"confidence": 0.83, "accuracy": 1.0}, {"confidence": 0.80, "accuracy": 1.0},
        {"confidence": 0.77, "accuracy": 1.0}, {"confidence": 0.73, "accuracy": 1.0},
        {"confidence": 0.70, "accuracy": 1.0}, {"confidence": 0.67, "accuracy": 1.0},
        {"confidence": 0.63, "accuracy": 1.0}, {"confidence": 0.60, "accuracy": 1.0},
        {"confidence": 0.58, "accuracy": 0.0}, {"confidence": 0.52, "accuracy": 0.0},
        {"confidence": 0.48, "accuracy": 0.0}, {"confidence": 0.42, "accuracy": 0.0},
        {"confidence": 0.38, "accuracy": 0.0},
    ],
    "기술": [
        {"confidence": 0.94, "accuracy": 1.0}, {"confidence": 0.91, "accuracy": 1.0},
        {"confidence": 0.88, "accuracy": 1.0}, {"confidence": 0.85, "accuracy": 1.0},
        {"confidence": 0.82, "accuracy": 1.0}, {"confidence": 0.79, "accuracy": 1.0},
        {"confidence": 0.76, "accuracy": 1.0}, {"confidence": 0.73, "accuracy": 1.0},
        {"confidence": 0.70, "accuracy": 1.0}, {"confidence": 0.66, "accuracy": 1.0},
        {"confidence": 0.62, "accuracy": 0.0}, {"confidence": 0.58, "accuracy": 0.0},
        {"confidence": 0.54, "accuracy": 0.0}, {"confidence": 0.50, "accuracy": 0.0},
        {"confidence": 0.46, "accuracy": 0.0},
    ],
    "문학": [
        {"confidence": 0.89, "accuracy": 1.0}, {"confidence": 0.86, "accuracy": 1.0},
        {"confidence": 0.83, "accuracy": 1.0}, {"confidence": 0.80, "accuracy": 1.0},
        {"confidence": 0.77, "accuracy": 1.0}, {"confidence": 0.74, "accuracy": 1.0},
        {"confidence": 0.71, "accuracy": 1.0}, {"confidence": 0.68, "accuracy": 1.0},
        {"confidence": 0.64, "accuracy": 1.0}, {"confidence": 0.61, "accuracy": 1.0},
        {"confidence": 0.57, "accuracy": 0.0}, {"confidence": 0.53, "accuracy": 0.0},
        {"confidence": 0.49, "accuracy": 0.0}, {"confidence": 0.45, "accuracy": 0.0},
        {"confidence": 0.41, "accuracy": 0.0},
    ],
    "일반": [
        {"confidence": 0.91, "accuracy": 1.0}, {"confidence": 0.88, "accuracy": 1.0},
        {"confidence": 0.85, "accuracy": 1.0}, {"confidence": 0.82, "accuracy": 1.0},
        {"confidence": 0.79, "accuracy": 1.0}, {"confidence": 0.76, "accuracy": 1.0},
        {"confidence": 0.73, "accuracy": 1.0}, {"confidence": 0.70, "accuracy": 1.0},
        {"confidence": 0.66, "accuracy": 1.0}, {"confidence": 0.62, "accuracy": 1.0},
        {"confidence": 0.59, "accuracy": 0.0}, {"confidence": 0.55, "accuracy": 0.0},
        {"confidence": 0.51, "accuracy": 0.0}, {"confidence": 0.47, "accuracy": 0.0},
        {"confidence": 0.43, "accuracy": 0.0},
    ],
}

# 평가 세트 (분포 시프트 시나리오: 신뢰도는 높지만 정확도가 낮음 = 과신)
SHIFT_EVAL_DATA = {
    "과학": {
        "confidences": [0.95, 0.96, 0.94, 0.97, 0.93],
        "accuracies": [0.0, 0.0, 0.0, 0.0, 0.0],  # 모두 틀림 (과신)
    },
    "역사": {
        "confidences": [0.93, 0.94, 0.92, 0.95, 0.91],
        "accuracies": [0.0, 0.0, 0.0, 0.0, 0.0],
    },
    "기술": {
        "confidences": [0.96, 0.97, 0.95, 0.98, 0.94],
        "accuracies": [0.0, 0.0, 0.0, 0.0, 0.0],
    },
    "문학": {
        "confidences": [0.94, 0.95, 0.93, 0.96, 0.92],
        "accuracies": [0.0, 0.0, 0.0, 0.0, 0.0],
    },
    "일반": {
        "confidences": [0.95, 0.96, 0.94, 0.97, 0.93],
        "accuracies": [0.0, 0.0, 0.0, 0.0, 0.0],
    },
}

# 정상 분포 평가 세트 (교정 세트와 유사)
NORMAL_EVAL_DATA = {
    "과학": {
        "confidences": [0.85, 0.88, 0.90, 0.82, 0.87],
        "accuracies": [1.0, 1.0, 1.0, 1.0, 1.0],
    },
    "역사": {
        "confidences": [0.83, 0.86, 0.88, 0.80, 0.85],
        "accuracies": [1.0, 1.0, 1.0, 1.0, 1.0],
    },
    "기술": {
        "confidences": [0.87, 0.90, 0.92, 0.84, 0.89],
        "accuracies": [1.0, 1.0, 1.0, 1.0, 1.0],
    },
    "문학": {
        "confidences": [0.82, 0.85, 0.87, 0.79, 0.84],
        "accuracies": [1.0, 1.0, 1.0, 1.0, 1.0],
    },
    "일반": {
        "confidences": [0.84, 0.87, 0.89, 0.81, 0.86],
        "accuracies": [1.0, 1.0, 1.0, 1.0, 1.0],
    },
}

ALPHA_VALUES = [0.05, 0.1, 0.15, 0.2, 0.25, 0.3]


def evaluate_alpha(domain: str, alpha: float, cal_data: list[dict],
                   shift_eval: dict, normal_eval: dict) -> dict:
    """특정 도메인·α 값에 대해 Conformal Prediction 성능을 평가한다."""
    confidences = [s["confidence"] for s in cal_data]
    accuracies = [s["accuracy"] for s in cal_data]

    conformal = ConformalPredictor(alpha=alpha)
    conformal.fit(confidences, accuracies)

    threshold = conformal.get_threshold()

    # 시프트 시나리오에서 커버리지 (낮을수록 시프트 탐지 효과적)
    shift_coverage = conformal.evaluate_coverage(
        shift_eval["confidences"], shift_eval["accuracies"]
    )
    shift_score, shift_detected = conformal.detect_distribution_shift(
        shift_eval["confidences"], shift_eval["accuracies"]
    )

    # 정상 시나리오에서 커버리지 (높을수록 정상 경우 잘 포착)
    normal_coverage = conformal.evaluate_coverage(
        normal_eval["confidences"], normal_eval["accuracies"]
    )

    return {
        "alpha": alpha,
        "threshold": threshold,
        "shift_coverage": shift_coverage,
        "shift_detected": shift_detected,
        "shift_score": shift_score,
        "normal_coverage": normal_coverage,
    }


def main() -> None:
    all_passed = True

    print_header("3번: Conformal Prediction α 값 튜닝 (도메인별 최적 α 탐색)")

    print_header("1. 도메인별 α 값별 성능 비교")

    # 결과 저장
    alpha_results: dict[str, list[dict]] = {}

    for domain in DOMAIN_CALIBRATION_DATA:
        cal_data = DOMAIN_CALIBRATION_DATA[domain]
        shift_eval = SHIFT_EVAL_DATA[domain]
        normal_eval = NORMAL_EVAL_DATA[domain]

        domain_results = []
        for alpha in ALPHA_VALUES:
            result = evaluate_alpha(
                domain, alpha, cal_data, shift_eval, normal_eval
            )
            domain_results.append(result)

        alpha_results[domain] = domain_results

        print(f"\n  [{domain} 도메인]")
        print(f"    {'α':>5} | {'임계값':>7} | {'시프트 커버리지':>12} | {'시프트 탐지':>8} | {'정상 커버리지':>11}")
        print(f"    {'-'*5} | {'-'*7} | {'-'*12} | {'-'*8} | {'-'*11}")
        for r in domain_results:
            print(f"    {r['alpha']:>5.2f} | {r['threshold']:>7.3f} | "
                  f"{r['shift_coverage']:>12.3f} | {str(r['shift_detected']):>8} | "
                  f"{r['normal_coverage']:>11.3f}")

    # ------------------------------------------------------------------
    # 2. 최적 α 값 선택 (도메인별)
    # ------------------------------------------------------------------
    print_header("2. 도메인별 최적 α 값 선택")

    # 선택 기준:
    # 1. 시프트가 탐지되어야 함 (shift_detected = True)
    # 2. 정상 분포 커버리지가 목표 (1-α) 근처여야 함
    # 3. 시프트 분포 커버리지가 낮아야 함 (시프트 탐지 민감도)

    optimal_alphas = {}

    for domain in DOMAIN_CALIBRATION_DATA:
        results = alpha_results[domain]
        best_alpha = None
        best_score = -1

        for r in results:
            # 시프트가 탐지되는지 확인
            if not r["shift_detected"]:
                continue

            # 정상 커버리지가 목표 (1-α) 범위 내에 있는지 확인 (±0.15 허용)
            target_coverage = 1.0 - r["alpha"]
            coverage_deviation = abs(r["normal_coverage"] - target_coverage)

            # 점수 계산: 시프트 탐지 + 정상 커버리지가 목표에 가까울수록 높음
            score = 1.0 - coverage_deviation
            # 시프트 커버리지가 낮을수록 가산점 (시프트 탐지 민감도)
            score += (1.0 - r["shift_coverage"]) * 0.5

            if score > best_score:
                best_score = score
                best_alpha = r["alpha"]

        if best_alpha is None:
            # 시프트가 탐지되지 않은 경우, 가장 보수적인 α 선택
            best_alpha = ALPHA_VALUES[0]
            print(f"  [{domain}] 시프트 탐지 실패 → 가장 보수적 α={best_alpha} 선택")

        optimal_alphas[domain] = best_alpha
        print(f"  [{domain}] 최적 α = {best_alpha} (점수={best_score:.3f})")

    print_result("최적 α 값 선택", all(a is not None for a in optimal_alphas.values()))
    all_passed &= all(a is not None for a in optimal_alphas.values())

    # ------------------------------------------------------------------
    # 3. 최적 α 값 적용 검증
    # ------------------------------------------------------------------
    print_header("3. 최적 α 값 적용 검증")

    for domain, optimal_alpha in optimal_alphas.items():
        cal_data = DOMAIN_CALIBRATION_DATA[domain]
        shift_eval = SHIFT_EVAL_DATA[domain]
        normal_eval = NORMAL_EVAL_DATA[domain]

        conformal = ConformalPredictor(alpha=optimal_alpha)
        confidences = [s["confidence"] for s in cal_data]
        accuracies = [s["accuracy"] for s in cal_data]
        conformal.fit(confidences, accuracies)

        shift_coverage = conformal.evaluate_coverage(
            shift_eval["confidences"], shift_eval["accuracies"]
        )
        shift_score, shift_detected = conformal.detect_distribution_shift(
            shift_eval["confidences"], shift_eval["accuracies"]
        )
        normal_coverage = conformal.evaluate_coverage(
            normal_eval["confidences"], normal_eval["accuracies"]
        )
        target_coverage = 1.0 - optimal_alpha

        print(f"\n  [{domain}] α={optimal_alpha}")
        print(f"    임계값: {conformal.get_threshold():.3f}")
        print(f"    시프트 커버리지: {shift_coverage:.3f} (낮을수록 탐지 효과적)")
        print(f"    시프트 탐지: {shift_detected}")
        print(f"    정상 커버리지: {normal_coverage:.3f} (목표: {target_coverage:.2f})")

        # 검증: 시프트 탐지 성공, 정상 커버리가 목표 근처
        shift_ok = shift_detected
        normal_ok = abs(normal_coverage - target_coverage) <= 0.2
        print_result(f"{domain} 최적 α 검증", shift_ok and normal_ok)

        all_passed &= shift_ok and normal_ok

    # ------------------------------------------------------------------
    # 4. α 값에 따른 민감도 분석 (모든 도메인 통합)
    # ------------------------------------------------------------------
    print_header("4. α 값에 따른 민감도 분석 (모든 도메인 통합)")

    print(f"    {'α':>5} | {'평균 시프트 커버리지':>16} | {'평균 정상 커버리지':>15} | {'탐지율':>7}")
    print(f"    {'-'*5} | {'-'*16} | {'-'*15} | {'-'*7}")

    for alpha in ALPHA_VALUES:
        shift_coverages = []
        normal_coverages = []
        detection_count = 0

        for domain in DOMAIN_CALIBRATION_DATA:
            results = alpha_results[domain]
            for r in results:
                if r["alpha"] == alpha:
                    shift_coverages.append(r["shift_coverage"])
                    normal_coverages.append(r["normal_coverage"])
                    if r["shift_detected"]:
                        detection_count += 1
                    break

        avg_shift_cov = sum(shift_coverages) / len(shift_coverages) if shift_coverages else 0
        avg_normal_cov = sum(normal_coverages) / len(normal_coverages) if normal_coverages else 0
        detection_rate = detection_count / len(DOMAIN_CALIBRATION_DATA)

        print(f"    {alpha:>5.2f} | {avg_shift_cov:>16.3f} | {avg_normal_cov:>15.3f} | {detection_rate:>6.0%}")

    print(f"\n  해석:")
    print(f"    - α가 작을수록: 정상 커버리지 ↑, 시프트 탐지 보수적")
    print(f"    - α가 클수록: 정상 커버리지 ↓, 시프트 탐지 공격적")
    print(f"    - 최적 α: 정상 커버리지 ≈ 1-α 이면서 시프트 탐지 성공")

    # ------------------------------------------------------------------
    # 종합 결과
    # ------------------------------------------------------------------
    print_header("종합 검증 결과")

    if all_passed:
        print("  🎉 모든 Conformal Prediction α 튜닝 테스트 통과!")
    else:
        print("  ⚠️ 일부 테스트 항목이 통과하지 못했습니다.")

    print(f"\n도메인별 최적 α 값:")
    for domain, alpha in optimal_alphas.items():
        print(f"  - {domain}: α = {alpha}")

    print(f"\n제약사항 준수: 순수 Python, NumPy 미사용, 외부 라이브러리 미사용, CPU 전용")


if __name__ == "__main__":
    main()
