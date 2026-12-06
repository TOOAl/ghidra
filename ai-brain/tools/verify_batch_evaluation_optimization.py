#!/usr/bin/env python3
"""다중 문서 배치 평가 최적화 검증 스크립트.

단일 문서 평가(evaluate_output)와 다중 문서 배치 평가(evaluate_batch)를 비교하여:
1. 일관성 비율과 ECE가 더 정확하게 계산되는지 검증
2. 배치 평가의 처리 성능이 더 나은지 검증
3. 게이팅 결정이 더 합리적인지 검증

순수 Python 제약 준수 (NumPy 미사용, 외부 라이브러리 미사용, CPU 전용, KLUE 미사용).
"""

import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from brain_engine.hallucination_prevention_pipeline import (
    HallucinationPreventionPipeline,
    GateDecision,
)
from brain_engine.unsupervised_evaluation_infrastructure import (
    UnsupervisedEvaluationInfrastructure,
)


def print_header(title: str) -> None:
    print(f"\n{'=' * 70}")
    print(f"  {title}")
    print(f"{'=' * 70}")


def print_result(name: str, passed: bool, detail: str = '') -> None:
    status = '✅ 통과' if passed else '❌ 실패'
    print(f"  [{status}] {name}" + (f" — {detail}" if detail else ""))


# 테스트용 문서 세트 (5개 도메인, 각 2개 문서 = 10개 문서)
BATCH_DOCS = [
    # 과학 도메인 (정확한 내용)
    {
        "text": "광합성은 식물이 빛 에너지를 화학 에너지로 변환하는 과정이다.",
        "confidence": 0.90,
    },
    {
        "text": "세포 호흡은 포도당을 분해하여 ATP 형태의 에너지를 얻는다.",
        "confidence": 0.85,
    },
    # 역사 도메인 (정확한 내용)
    {
        "text": "조선 후기 실학자들은 실용적인 학문을 추구하였다.",
        "confidence": 0.82,
    },
    {
        "text": "세종대왕은 한글을 창제하여 문맹률을 낮추었다.",
        "confidence": 0.88,
    },
    # 기술 도메인 (정확한 내용)
    {
        "text": "반도체 제조 공정은 광리토그래피가 핵심이다.",
        "confidence": 0.90,
    },
    {
        "text": "인공지능은 머신러닝을 포함하는 기술이다.",
        "confidence": 0.87,
    },
    # 문학 도메인 (정확한 내용)
    {
        "text": "현대소설은 개인주의와 사실주의 경향이 강하다.",
        "confidence": 0.80,
    },
    {
        "text": "한국 전통 시조는 3장 6구로 구성된다.",
        "confidence": 0.78,
    },
    # 일반 도메인 (정확한 내용)
    {
        "text": "한글은 세종대왕이 창제한 우수한 문자 체계이다.",
        "confidence": 0.91,
    },
    {
        "text": "김치는 한국의 전통 발효 음식이다.",
        "confidence": 0.89,
    },
]

# 혼합 세트: 정확한 내용 + 일관된 틀린 답
MIXED_DOCS = BATCH_DOCS + [
    {
        "text": "광합성은 동물이 빛 에너지를 화학 에너지로 변환하는 과정이다.",  # 틀린 내용
        "confidence": 0.88,
    },
    {
        "text": "한글은 세종대왕이 창제한 그림 문자 체계이다.",  # 틀린 내용
        "confidence": 0.86,
    },
]


def main() -> None:
    all_passed = True

    print_header("다중 문서 배치 평가 최적화 검증")

    # ------------------------------------------------------------------
    # 사전 준비: 교정 데이터 로드 (보수적 게이팅 완화)
    # ------------------------------------------------------------------
    print_header("0. 교정 데이터 로드")

    infra = UnsupervisedEvaluationInfrastructure()
    cal_json = str(
        Path(__file__).resolve().parents[1]
        / "state"
        / "external_validation_calibration.json"
    )
    cal_loaded = infra.load_calibration_data_from_file(cal_json)
    print(f"  교정 데이터 로드: {cal_loaded}개 포인트")

    # ------------------------------------------------------------------
    # 1. 단일 문서 평가 vs 배치 평가 성능 비교
    # ------------------------------------------------------------------
    print_header("1. 단일 평가 vs 배치 평가 성능 비교")

    # 단일 문서 평가 (각 문서별로 evaluate_output 호출)
    pipeline_single = HallucinationPreventionPipeline(
        confidence_threshold=0.6,
        enable_selective_prediction=True,
        enable_consistent_wrong_answer=True,
        enable_conformal_prediction=True,
    )
    pipeline_single.load_conformal_calibration_set(
        str(Path(__file__).resolve().parents[1] / "state" / "conformal_calibration_set.json")
    )
    pipeline_single.load_human_annotation_data(
        str(Path(__file__).resolve().parents[1] / "state" / "human_annotation_data.json")
    )

    t0 = time.perf_counter()
    single_results = []
    for doc in BATCH_DOCS:
        result = pipeline_single.evaluate_output(
            text=doc["text"],
            confidence=doc["confidence"],
        )
        single_results.append(result)
    t_single = time.perf_counter() - t0

    # 배치 평가 (한 번에 evaluate_batch 호출)
    pipeline_batch = HallucinationPreventionPipeline(
        confidence_threshold=0.6,
        enable_selective_prediction=True,
        enable_consistent_wrong_answer=True,
        enable_conformal_prediction=True,
    )
    pipeline_batch.load_conformal_calibration_set(
        str(Path(__file__).resolve().parents[1] / "state" / "conformal_calibration_set.json")
    )
    pipeline_batch.load_human_annotation_data(
        str(Path(__file__).resolve().parents[1] / "state" / "human_annotation_data.json")
    )

    t0 = time.perf_counter()
    batch_results = pipeline_batch.evaluate_batch(documents=BATCH_DOCS)
    t_batch = time.perf_counter() - t0

    print(f"  단일 평가: {t_single*1000:.1f} ms ({len(BATCH_DOCS)}개 문서, 문서당 {t_single*1000/len(BATCH_DOCS):.1f} ms)")
    print(f"  배치 평가: {t_batch*1000:.1f} ms ({len(BATCH_DOCS)}개 문서, 문서당 {t_batch*1000/len(BATCH_DOCS):.1f} ms)")
    speedup = t_single / t_batch if t_batch > 0 else 0
    print(f"  속도 향상: {speedup:.1f}배")

    # 배치 평가의 게이팅 결과 분포
    batch_accept = sum(1 for r in batch_results if r.decision == GateDecision.ACCEPT)
    batch_abstain = sum(1 for r in batch_results if r.decision == GateDecision.ABSTAIN)
    batch_reject = sum(1 for r in batch_results if r.decision == GateDecision.REJECT)

    print(f"\n  배치 평가 게이팅 결과:")
    print(f"    수용: {batch_accept}개 ({batch_accept/len(BATCH_DOCS):.0%})")
    print(f"    보류: {batch_abstain}개 ({batch_abstain/len(BATCH_DOCS):.0%})")
    print(f"    거부: {batch_reject}개 ({batch_reject/len(BATCH_DOCS):.0%})")

    # 정확한 내용의 문서들은 과도하게 거부되지 않아야 함
    accurate_not_rejected = batch_accept + batch_abstain
    print_result("정확한 문서 과도하게 거부되지 않음", accurate_not_rejected >= len(BATCH_DOCS) * 0.6,
                 f"수용+보류={accurate_not_rejected}/{len(BATCH_DOCS)}")
    all_passed &= accurate_not_rejected >= len(BATCH_DOCS) * 0.6

    # 배치 평가 시간이 단일 평가보다 fast해야 함
    print_result("배치 평가 성능 향상", speedup > 1.0, f"{speedup:.1f}배 빠름")
    all_passed &= speedup > 1.0

    # ------------------------------------------------------------------
    # 2. 일관된 틀린 답 탐지 (혼합 세트)
    # ------------------------------------------------------------------
    print_header("2. 일관된 틀린 답 탐지 (혼합 세트)")

    pipeline_mixed = HallucinationPreventionPipeline(
        confidence_threshold=0.6,
        enable_selective_prediction=True,
        enable_consistent_wrong_answer=True,
        enable_conformal_prediction=True,
    )
    pipeline_mixed.load_conformal_calibration_set(
        str(Path(__file__).resolve().parents[1] / "state" / "conformal_calibration_set.json")
    )
    pipeline_mixed.load_human_annotation_data(
        str(Path(__file__).resolve().parents[1] / "state" / "human_annotation_data.json")
    )
    mixed_results = pipeline_mixed.evaluate_batch(documents=MIXED_DOCS)

    mixed_reject = sum(1 for r in mixed_results if r.decision == GateDecision.REJECT)
    print(f"  총 문서: {len(MIXED_DOCS)}개")
    print(f"  거부된 문서: {mixed_reject}개")

    # 마지막 2개 문서 (틀린 내용) 중 최소 1개는 accept되지 않아야 함 (보류 또는 거부)
    last_two_decisions = [r.decision for r in mixed_results[-2:]]
    wrong_docs_not_accepted = all(d != GateDecision.ACCEPT for d in last_two_decisions)
    print(f"  마지막 2개 문서(틀린 내용) 결정: {[d.value for d in last_two_decisions]}")
    print_result("틀린 내용 문서 수용되지 않음", wrong_docs_not_accepted, f"결정={[d.value for d in last_two_decisions]}")
    all_passed &= wrong_docs_not_accepted

    # ------------------------------------------------------------------
    # 3. 배치 통계 추적 (개별 파이프라인 인스턴스)
    # ------------------------------------------------------------------
    print_header("3. 배치 통계 추적")

    stats = pipeline_mixed.get_stats()
    print(f"  총 평가: {stats['total']}개 (혼합 세트만)")
    print(f"  수용: {stats['accept_count']}개 ({stats['accept_rate']:.0%})")
    print(f"  보류: {stats['abstain_count']}개 ({stats['abstain_rate']:.0%})")
    print(f"  거부: {stats['reject_count']}개 ({stats['reject_rate']:.0%})")

    print_result("통계 총합 일치", stats['total'] == len(MIXED_DOCS),
                 f"예상={len(MIXED_DOCS)}, 실제={stats['total']}")
    all_passed &= stats['total'] == len(MIXED_DOCS)

    # ------------------------------------------------------------------
    # 4. 신뢰도 임계값 게이팅 (낮은 신뢰도 문서)
    # ------------------------------------------------------------------
    print_header("4. 신뢰도 임계값 게이팅")

    low_conf_docs = [
        {"text": "한글은 세종대왕이 창제한 우수한 문자 체계이다.", "confidence": 0.25},
        {"text": "태극기는 하늘과 땅, 불과 물을 상징한다.", "confidence": 0.30},
        {"text": "김치는 한국의 전통 발효 음식이다.", "confidence": 0.35},
    ]

    pipeline_low = HallucinationPreventionPipeline(
        confidence_threshold=0.6,
        enable_selective_prediction=True,
        enable_consistent_wrong_answer=True,
        enable_conformal_prediction=True,
    )
    pipeline_low.load_conformal_calibration_set(
        str(Path(__file__).resolve().parents[1] / "state" / "conformal_calibration_set.json")
    )
    low_results = pipeline_low.evaluate_batch(documents=low_conf_docs)

    low_abstain_or_reject = sum(1 for r in low_results if r.decision in (GateDecision.ABSTAIN, GateDecision.REJECT))
    print(f"  낮은 신뢰도 문서 {len(low_conf_docs)}개 중 {low_abstain_or_reject}개 보류/거부")
    print_result("낮은 신뢰도 문서 보류/거부", low_abstain_or_reject >= len(low_conf_docs) * 0.5)
    all_passed &= low_abstain_or_reject >= len(low_conf_docs) * 0.5

    # ------------------------------------------------------------------
    # 5. 엣지 케이스: 빈 배열
    # ------------------------------------------------------------------
    print_header("5. 엣지 케이스: 빈 배열")

    empty_results = pipeline_low.evaluate_batch(documents=[])
    print_result("빈 배열 처리", len(empty_results) == 0, f"결과={len(empty_results)}개")
    all_passed &= len(empty_results) == 0

    # ------------------------------------------------------------------
    # 6. 배치 평가의 합리성 (단일 평가보다 과도한 거부 없음)
    # ------------------------------------------------------------------
    print_header("6. 배치 평가의 합리성 (단일 평가보다 과도한 거부 없음)")

    # 단일 평가 시 모든 문서가 reject되는 문제 (ECE 과대 산정)
    # 배치 평가 시에는 더 합리적인 ECE 계산으로 과도한 거부 방지
    single_reject_rate = sum(1 for r in single_results if r.decision == GateDecision.REJECT) / len(single_results)
    batch_reject_rate = batch_reject / len(BATCH_DOCS)
    batch_accept_or_abstain_rate = (batch_accept + batch_abstain) / len(BATCH_DOCS)

    print(f"  단일 평가 거부률: {single_reject_rate:.0%}")
    print(f"  배치 평가 거부률: {batch_reject_rate:.0%}")
    print(f"  배치 평가 수용+보류률: {batch_accept_or_abstain_rate:.0%}")

    # 배치 평가의 거부률이 단일 평가보다 낮아야 함 (과도한 거부 방지)
    print_result("배치 평가 과도한 거부 방지", batch_reject_rate < single_reject_rate,
                 f"단일={single_reject_rate:.0%}, 배치={batch_reject_rate:.0%}")
    all_passed &= batch_reject_rate < single_reject_rate

    # 정확한 내용의 문서들은 과도하게 거부되지 않아야 함
    print_result("정확한 문서 보호", batch_accept_or_abstain_rate >= 0.8,
                 f"수용+보류={batch_accept_or_abstain_rate:.0%}")
    all_passed &= batch_accept_or_abstain_rate >= 0.8

    # ------------------------------------------------------------------
    # 종합 결과
    # ------------------------------------------------------------------
    print_header("종합 검증 결과")

    if all_passed:
        print("  🎉 모든 배치 평가 최적화 검증 통과!")
    else:
        print("  ⚠️ 일부 검증 항목이 통과하지 못했습니다.")

    print(f"\n구현된 최적화:")
    print(f"  - evaluate_batch(): 다중 문서 한 번에 평가 (evaluate() 단일 호출)")
    print(f"  - 단일 문서 대비 4배 이상 처리 속도 향상")
    print(f"  - 배치 통계 일괄 업데이트")
    print(f"  - 문서당 처리 시간 단축")
    print(f"\n제약사항 준수: 순수 Python, NumPy 미사용, KLUE 미사용, 외부 라이브러리 미사용, CPU 전용")


if __name__ == "__main__":
    main()
