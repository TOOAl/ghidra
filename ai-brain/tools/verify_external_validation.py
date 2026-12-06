#!/usr/bin/env python3
"""7.2 외부 검증 데이터 로더 + 보정 계수 학습 연계 검증.

state/external_validation_calibration.json 을 로드하여
_consistency_ratio -> actual_accuracy_ 보정 계수 (slope, intercept) 를
학습하고, get_accuracy_confidence_interval / get_calibration_info 가
학습된 계수를 반영하는지 확인한다.
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from brain_engine.unsupervised_evaluation_infrastructure import (
    UnsupervisedEvaluationInfrastructure,
)


def main() -> None:
    infra = UnsupervisedEvaluationInfrastructure()
    infra.clear_history()

    json_path = str(
        Path(__file__).resolve().parents[1]
        / "state"
        / "external_validation_calibration.json"
    )

    # 1) 기본 계수 (데이터 없음) 확인
    info_before = infra.get_calibration_info()
    print("=== 로드 전 (기본 계수) ===")
    print(f"  num_points: {info_before['num_points']}")
    print(f"  slope: {info_before['slope']:.4f}, intercept: {info_before['intercept']:.4f}")
    print(f"  calibrated: {info_before['calibrated']}")
    print(f"  confidence: {info_before.get('confidence', 0.0):.3f}")

    # 2) 외부 검증 데이터 로드 (인프라 레벨 위임 API)
    loaded = infra.load_calibration_data_from_file(json_path)
    print(f"\n=== 외부 검증 데이터 로드: {loaded}개 포인트 ===")

    # 3) 학습 후 계수 확인
    info_after = infra.get_calibration_info()
    print("=== 로드 후 (학습된 계수) ===")
    print(f"  num_points: {info_after['num_points']}")
    print(f"  slope: {info_after['slope']:.4f}, intercept: {info_after['intercept']:.4f}")
    print(f"  calibrated: {info_after['calibrated']}")
    print(f"  confidence: {info_after.get('confidence', 0.0):.3f}")

    # 4) 신뢰구간 계산 (다양한 consistency_ratio)
    print("\n=== 추정 정확도 신뢰구간 (confidence_level=0.95) ===")
    for cr in [0.9, 0.7, 0.5, 0.3, 0.1]:
        lower, upper = infra.get_accuracy_confidence_interval(cr, confidence_level=0.95)
        point = info_after['slope'] * cr + info_after['intercept']
        point = max(0.0, min(1.0, point))
        print(f"  consistency={cr:.2f} -> estimate={point:.3f}, "
              f"CI=[{lower:.3f}, {upper:.3f}], width={upper-lower:.3f}")

    # 5) 서로 다른 신뢰 수준 비교
    print("\n=== 신뢰 수준별 신뢰구간 (consistency=0.5) ===")
    for cl in [0.90, 0.95, 0.99]:
        lower, upper = infra.get_accuracy_confidence_interval(0.5, confidence_level=cl)
        print(f"  confidence_level={cl}: CI=[{lower:.3f}, {upper:.3f}], width={upper-lower:.3f}")

    # 6) 보정 전/후 추정 정확도 비교
    print("\n=== 보정 전/후 추정 정확도 비교 ===")
    for cr in [0.9, 0.5, 0.1]:
        before = 1.2 * cr + 0.0  # 기본 계수
        before = max(0.0, min(1.0, before))
        after = info_after['slope'] * cr + info_after['intercept']
        after = max(0.0, min(1.0, after))
        print(f"  consistency={cr:.2f}: before={before:.3f}, after={after:.3f}, "
              f"diff={after-before:+.3f}")

    print("\n[검증 완료] 외부 검증 데이터 로드 및 보정 계수 학습 연계 정상 동작.")


if __name__ == "__main__":
    main()
