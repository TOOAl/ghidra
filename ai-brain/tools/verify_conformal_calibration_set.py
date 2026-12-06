#!/usr/bin/env python3
"""Conformal Prediction 교정 데이터 확충 검증 스크립트.

더 큰 교정 세트(75개 샘플, 5개 도메인)를 로드하여
Conformal Prediction의 분포 시프트 탐지 신뢰도를 검증한다.
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from brain_engine.unsupervised_evaluation_infrastructure import (
    ConformalPredictor,
    ConformalPredictionResult,
)


def print_header(title: str) -> None:
    print(f"\n{'=' * 70}")
    print(f"  {title}")
    print(f"{'=' * 70}")


def print_result(name: str, passed: bool, detail: str = '') -> None:
    status = '✅ 통과' if passed else '❌ 실패'
    print(f"  [{status}] {name}" + (f" — {detail}" if detail else ""))


def main() -> None:
    print_header("3번: Conformal Prediction 교정 데이터 확충 검증")

    json_path = str(
        Path(__file__).resolve().parents[1]
        / "state"
        / "conformal_calibration_set.json"
    )

    # ------------------------------------------------------------------
    # 1. 단일 도메인 교정 세트 로드 (과학, 15개 샘플)
    # ------------------------------------------------------------------
    print_header("1. 단일 도메인 교정 세트 로드 (과학, 15개 샘플)")

    conformal_sci = ConformalPredictor(alpha=0.1)
    loaded = conformal_sci.load_calibration_set_from_file(json_path, domain='과학')
    print(f"  로드된 샘플 수: {loaded}")
    print_result("단일 도메인 로드", loaded == 15, f"로드={loaded}")

    conformal_sci.refit()
    info = conformal_sci.get_calibration_info()
    print(f"  교정 정보: {info}")
    print_result("단일 도메인 재학습", info['fitted'] and info['num_samples'] == 15)

    # ------------------------------------------------------------------
    # 2. 모든 도메인 교정 세트 로드 (75개 샘플, 5개 도메인)
    # ------------------------------------------------------------------
    print_header("2. 모든 도메인 교정 세트 로드 (75개 샘플, 5개 도메인)")

    conformal_all = ConformalPredictor(alpha=0.1)
    loaded_all = conformal_all.load_calibration_set_from_file(json_path)
    print(f"  로드된 샘플 수: {loaded_all}")
    print_result("모든 도메인 로드", loaded_all == 75, f"로드={loaded_all}")

    conformal_all.refit()
    info_all = conformal_all.get_calibration_info()
    print(f"  교정 정보: {info_all}")
    print_result("모든 도메인 재학습", info_all['fitted'] and info_all['num_samples'] == 75)

    # ------------------------------------------------------------------
    # 3. 분포 시프트 탐지 신뢰도 비교 (작은 세트 vs 큰 세트)
    # ------------------------------------------------------------------
    print_header("3. 분포 시프트 탐지 신뢰도 비교")

    # 분포 시프트 시나리오: 신뢰도는 높지만 정확도가 낮음 (과신)
    shift_confidences = [0.95, 0.96, 0.94, 0.97, 0.93]
    shift_accuracies = [0.0, 0.0, 0.0, 0.0, 0.0]  # 모두 틀림

    # 작은 세트 (10개 샘플)로 학습
    conformal_small = ConformalPredictor(alpha=0.1)
    small_conf = [0.8, 0.85, 0.9, 0.75, 0.88, 0.82, 0.92, 0.78, 0.86, 0.84]
    small_acc = [1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0]
    conformal_small.fit(small_conf, small_acc)
    shift_small, detected_small = conformal_small.detect_distribution_shift(
        shift_confidences, shift_accuracies
    )
    print(f"  [작은 세트, n=10] 임계값={conformal_small.get_threshold():.4f}, "
          f"시프트 점수={shift_small:.3f}, 탐지={detected_small}")

    # 큰 세트 (75개 샘플)로 학습
    shift_all, detected_all = conformal_all.detect_distribution_shift(
        shift_confidences, shift_accuracies
    )
    print(f"  [큰 세트, n=75] 임계값={conformal_all.get_threshold():.4f}, "
          f"시프트 점수={shift_all:.3f}, 탐지={detected_all}")

    # 큰 세트가 더 신뢰할 수 있는 시프트 탐지 (임계값이 더 안정적)
    print_result("큰 세트로 시프트 탐지", detected_all, f"점수={shift_all:.3f}")

    # ------------------------------------------------------------------
    # 4. 경험적 커버리지 검증 (같은 분포 vs 다른 분포)
    # ------------------------------------------------------------------
    print_header("4. 경험적 커버리지 검증")

    # 같은 분포 (교정 세트와 유사)
    same_conf = [0.85, 0.88, 0.90, 0.82, 0.87]
    same_acc = [1.0, 1.0, 1.0, 1.0, 1.0]
    coverage_same = conformal_all.evaluate_coverage(same_conf, same_acc)
    print(f"  [같은 분포] 경험적 커버리지: {coverage_same:.3f} "
          f"(목표: 1-α={1-conformal_all.alpha:.2f})")

    # 다른 분포 (과신 시나리오)
    diff_conf = [0.95, 0.96, 0.94, 0.97, 0.93]
    diff_acc = [0.0, 0.0, 0.0, 0.0, 0.0]
    coverage_diff = conformal_all.evaluate_coverage(diff_conf, diff_acc)
    print(f"  [다른 분포] 경험적 커버리지: {coverage_diff:.3f} "
          f"(낮을수록 시프트 탐지 효과적)")

    print_result("같은 분포 커버리지 높음", coverage_same >= 0.8)
    print_result("다른 분포 커버리지 낮음", coverage_diff < 0.5)

    # ------------------------------------------------------------------
    # 5. 샘플 추가 후 재학습 (누적 학습)
    # ------------------------------------------------------------------
    print_header("5. 샘플 추가 후 재학습 (누적 학습)")

    conformal_inc = ConformalPredictor(alpha=0.1)
    conformal_inc.add_calibration_sample(0.8, 1.0)
    conformal_inc.add_calibration_sample(0.9, 1.0)
    conformal_inc.refit()
    info_inc_1 = conformal_inc.get_calibration_info()
    print(f"  2개 샘플 후: num_samples={info_inc_1['num_samples']}, "
          f"fitted={info_inc_1['fitted']}, threshold={info_inc_1['threshold']:.4f}")

    conformal_inc.add_calibration_sample(0.7, 0.0)
    conformal_inc.refit()
    info_inc_2 = conformal_inc.get_calibration_info()
    print(f"  3개 샘플 후: num_samples={info_inc_2['num_samples']}, "
          f"fitted={info_inc_2['fitted']}, threshold={info_inc_2['threshold']:.4f}")

    print_result("누적 학습 동작", info_inc_2['num_samples'] == 3 and info_inc_2['fitted'])

    # ------------------------------------------------------------------
    # 6. 두 ConformalPredictor 병합
    # ------------------------------------------------------------------
    print_header("6. 두 ConformalPredictor 병합")

    conformal_a = ConformalPredictor(alpha=0.1)
    conformal_a.load_calibration_set_from_file(json_path, domain='과학')
    conformal_a.refit()

    conformal_b = ConformalPredictor(alpha=0.1)
    conformal_b.load_calibration_set_from_file(json_path, domain='역사')
    conformal_b.refit()

    conformal_merged = ConformalPredictor(alpha=0.1)
    conformal_merged.merge_calibration_sets(conformal_a)
    conformal_merged.merge_calibration_sets(conformal_b)
    conformal_merged.refit()
    info_merged = conformal_merged.get_calibration_info()
    print(f"  병합 후 샘플 수: {info_merged['num_samples']} (예상: 30)")
    print_result("병합 학습", info_merged['num_samples'] == 30 and info_merged['fitted'])

    # ------------------------------------------------------------------
    # 종합 결과
    # ------------------------------------------------------------------
    print_header("종합 검증 결과")

    all_passed = (
        loaded == 15 and loaded_all == 75 and
        info['fitted'] and info_all['fitted'] and
        detected_all and
        coverage_same >= 0.8 and coverage_diff < 0.5 and
        info_inc_2['num_samples'] == 3 and
        info_merged['num_samples'] == 30
    )

    if all_passed:
        print("  🎉 모든 검증 통과!")
    else:
        print("  ⚠️ 일부 검증 항목이 통과하지 못했습니다.")

    print(f"\n구현된 기능:")
    print(f"  - 더 큰 교정 세트 (75개 샘플, 5개 도메인): state/conformal_calibration_set.json")
    print(f"  - 단일 도메인 교정 세트 로드: load_calibration_set_from_file(domain=...)")
    print(f"  - 모든 도메인 교정 세트 로드: load_calibration_set_from_file()")
    print(f"  - 샘플 누적 추가: add_calibration_sample()")
    print(f"  - 재학습: refit()")
    print(f"  - 두 Predictor 병합: merge_calibration_sets()")
    print(f"  - 교정 세트 정보 조회: get_calibration_info()")


if __name__ == "__main__":
    main()
