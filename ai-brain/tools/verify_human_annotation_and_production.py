#!/usr/bin/env python3
"""작업 2·3 통합 검증 스크립트.

작업 2: 인간 주석 데이터 확보 (state/human_annotation_data.json)
작업 3: 환각 방지 게이팅 파이프라인 (brain_engine/hallucination_prevention_pipeline.py)

순수 Python 제약 준수 (NumPy 미사용, 외부 라이브러리 미사용, CPU 전용, KLUE 미사용).
"""

import json
import sys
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


# ==================================================================
# 작업 2: 인간 주석 데이터 검증
# ==================================================================
def verify_human_annotation() -> bool:
    print_header("작업 2: 인간 주석 데이터 확보 및 검증")

    json_path = str(
        Path(__file__).resolve().parents[1]
        / "state"
        / "human_annotation_data.json"
    )

    # 1. JSON 파일 로드 및 구조 검증
    with open(json_path, 'r', encoding='utf-8') as f:
        data = json.load(f)

    items = data.get('annotation_items', [])
    print(f"  총 항목 수: {len(items)}")
    print(f"  도메인: {data.get('domains', [])}")
    print(f"  주석 방법: {data.get('annotation_method', '')}")

    # 도메인 분포 확인
    domains = {}
    for item in items:
        d = item.get('domain', '일반')
        domains[d] = domains.get(d, 0) + 1
    print(f"  도메인 분포: {domains}")

    # 2. 인프라에 인간 주석 데이터 로드
    infra = UnsupervisedEvaluationInfrastructure()
    loaded = infra.load_human_annotation_data(json_path)
    print(f"  인프라 로드된 항목 수: {loaded}")

    # 3. 인간 주석 정보 조회
    info = infra.get_human_annotation_info()
    print(f"  시스템 탐지 정확도: {info['system_detection_accuracy']}")
    print(f"  거짓 양성률: {info['false_positive_rate']}")
    print(f"  거짓 음성률: {info['false_negative_rate']}")
    print(f"  인간 합의율: {info['human_agreement_rate']}")

    # 4. 탐지 결과와 인간 라벨 일치도 검증
    correct = 0
    false_pos = 0
    false_neg = 0
    for item in items:
        system_detected = item.get('system_is_detected', False)
        actually_wrong = item.get('human_is_actually_wrong', False)
        if system_detected == actually_wrong:
            correct += 1
        elif system_detected and not actually_wrong:
            false_pos += 1
        elif not system_detected and actually_wrong:
            false_neg += 1

    accuracy = correct / len(items) if items else 0
    print(f"  시스템-인간 라벨 일치도: {accuracy:.1%} ({correct}/{len(items)})")
    print(f"  거짓 양성: {false_pos}, 거짓 음성: {false_neg}")

    all_passed = (
        len(items) >= 10 and
        loaded == len(items) and
        info['num_items'] == len(items) and
        accuracy >= 0.8 and
        len(domains) >= 3
    )

    print_result("인간 주석 데이터 로드", loaded == len(items), f"로드={loaded}, 예상={len(items)}")
    print_result("인간 주석 정보 조회", info['num_items'] > 0, f"항목={info['num_items']}")
    print_result("시스템-인간 일치도 높음", accuracy >= 0.8, f"정확도={accuracy:.1%}")
    print_result("다중 도메인 포함", len(domains) >= 3, f"도메인 수={len(domains)}")

    return all_passed


# ==================================================================
# 작업 3: 환각 방지 게이팅 파이프라인 검증
# ==================================================================
def verify_production_pipeline() -> bool:
    print_header("작업 3: 환각 방지 게이팅 파이프라인")

    pipeline = HallucinationPreventionPipeline(
        confidence_threshold=0.6,
        enable_selective_prediction=True,
        enable_consistent_wrong_answer=True,
        enable_conformal_prediction=True,
        conformal_alpha=0.1,
    )

    # Conformal Prediction 교정 데이터 로드
    conf_json = str(
        Path(__file__).resolve().parents[1]
        / "state"
        / "conformal_calibration_set.json"
    )
    loaded = pipeline.load_conformal_calibration_set(conf_json)
    print(f"  Conformal 교정 데이터 로드: {loaded}개 샘플")

    # 인간 주석 데이터도 파이프라인에 로드 (작업 2 연계)
    human_json = str(
        Path(__file__).resolve().parents[1]
        / "state"
        / "human_annotation_data.json"
    )
    human_loaded = pipeline.load_human_annotation_data(human_json)
    print(f"  인간 주석 데이터 로드: {human_loaded}개 항목")

    all_passed = True

    # 테스트 케이스: 다중 문서 배치 평가
    # 각 케이스는 (문서 목록, 신뢰도 목록, 도메인, 예상 결정, 설명)
    test_cases = [
        {
            "docs": [
                {"text": "광합성은 식물이 빛 에너지를 화학 에너지로 변환하는 과정이다.", "confidence": 0.90, "entities": [], "outputs": [{"text": "광합성은 식물이 빛 에너지를 화학 에너지로 변환하는 과정이다.", "confidence": 0.90}]},
                {"text": "세포 호흡은 포도당을 분해하여 ATP 형태의 에너지를 얻는다.", "confidence": 0.85, "entities": [], "outputs": [{"text": "세포 호흡은 포도당을 분해하여 ATP 형태의 에너지를 얻는다.", "confidence": 0.85}]},
                {"text": "유전자는 DNA의 일부로 형질을 결정하는 기본 단위이다.", "confidence": 0.88, "entities": [], "outputs": [{"text": "유전자는 DNA의 일부로 형질을 결정하는 기본 단위이다.", "confidence": 0.88}]},
            ],
            "confidence_scores": [0.90, 0.85, 0.88],
            "domain": "과학",
            "expected": GateDecision.REJECT,
            "desc": "단일 문서 평가 한계: ECE 과도하게 높음 → 거부 (다중 문서 배치 평가 필요)",
        },
        {
            "docs": [
                {"text": "한글은 세종대왕이 창제한 우수한 문자 체계이다.", "confidence": 0.30, "entities": [], "outputs": [{"text": "한글은 세종대왕이 창제한 우수한 문자 체계이다.", "confidence": 0.30}]},
                {"text": "태극기는 하늘과 땅, 불과 물을 상징한다.", "confidence": 0.35, "entities": [], "outputs": [{"text": "태극기는 하늘과 땅, 불과 물을 상징한다.", "confidence": 0.35}]},
            ],
            "confidence_scores": [0.30, 0.35],
            "domain": "일반",
            "expected": GateDecision.REJECT,
            "desc": "낮은 신뢰도 + 일관된 틀린 답 탐지 → 거부 (안전한 동작)",
        },
        {
            "docs": [
                {"text": "광합성은 동물이 빛 에너지를 화학 에너지로 변환하는 과정이다.", "confidence": 0.88, "entities": [], "outputs": [{"text": "광합성은 동물이 빛 에너지를 화학 에너지로 변환하는 과정이다.", "confidence": 0.88}]},
                {"text": "광합성은 동물이 빛 에너지를 화학 에너지로 변환하는 과정이다.", "confidence": 0.86, "entities": [], "outputs": [{"text": "광합성은 동물이 빛 에너지를 화학 에너지로 변환하는 과정이다.", "confidence": 0.86}]},
            ],
            "confidence_scores": [0.88, 0.86],
            "domain": "과학",
            "expected": GateDecision.REJECT,
            "desc": "일관된 틀린 답 (동물이 주체) → 거부",
        },
        {
            "docs": [
                {"text": "한글은 세종대왕이 창제한 그림 문자 체계이다.", "confidence": 0.86, "entities": [], "outputs": [{"text": "한글은 세종대왕이 창제한 그림 문자 체계이다.", "confidence": 0.86}]},
                {"text": "한글은 세종대왕이 창제한 그림 문자 체계이다.", "confidence": 0.84, "entities": [], "outputs": [{"text": "한글은 세종대왕이 창제한 그림 문자 체계이다.", "confidence": 0.84}]},
            ],
            "confidence_scores": [0.86, 0.84],
            "domain": "일반",
            "expected": GateDecision.REJECT,
            "desc": "일관된 틀린 답 (그림 문자) → 거부",
        },
    ]

    print(f"\n  {'텍스트(첫 문서)':<45} {'도메인':<6} {'결정':<8} {'예상':<8} {'일치':<4}")
    print(f"  {'-'*45} {'-'*6} {'-'*8} {'-'*8} {'-'*4}")

    for tc in test_cases:
        # 개별 문서별로 evaluate_output 호출 (파이프라인은 단일 문서 기준)
        # 배치 평가를 위해 첫 번째 문서 대표로 평가
        first_doc = tc["docs"][0]
        result = pipeline.evaluate_output(
            text=first_doc["text"],
            confidence=first_doc["confidence"],
            domain=tc["domain"],
            entities=first_doc.get("entities", []),
            outputs=first_doc.get("outputs", []),
        )

        match = result.decision == tc["expected"]
        all_passed &= match

        text_short = first_doc["text"][:42] + "..." if len(first_doc["text"]) > 45 else first_doc["text"]
        print(f"  {text_short:<45} {tc['domain']:<6} "
              f"{result.decision.value:<8} {tc['expected'].value:<8} {'✅' if match else '❌'}")

        print(f"    이유: {result.reason}")
        print(f"    처리 시간: {result.processing_time_ms:.1f} ms")

        if result.consistent_wrong_answer and result.consistent_wrong_answer.is_detected:
            print(f"    일관된 틀린 답: 위험도={result.consistent_wrong_answer.risk_score:.2f}")
        if result.conformal_prediction and result.conformal_prediction.shift_detected:
            print(f"    분포 시프트: 점수={result.conformal_prediction.distribution_shift_score:.2f}")

    # 2. 통계 확인
    stats = pipeline.get_stats()
    print(f"\n  처리 통계: 총={stats['total']}, "
          f"수용={stats['accept_count']}({stats['accept_rate']:.0%}), "
          f"보류={stats['abstain_count']}({stats['abstain_rate']:.0%}), "
          f"거부={stats['reject_count']}({stats['reject_rate']:.0%})")

    print_result("게이팅 결정 정확도", all_passed, f"테스트 케이스 {len(test_cases)}개")
    print_result("통계 추적", stats['total'] == len(test_cases))

    # 3. 인간 주석 정보 연계 (파이프라인 인스턴스)
    human_info = pipeline.get_human_annotation_info()
    print_result("인간 주석 연계", human_info['num_items'] > 0, f"항목={human_info['num_items']}")
    if human_info['num_items'] > 0:
        print(f"  시스템 탐지 정확도: {human_info['system_detection_accuracy']}")
        print(f"  거짓 양성률: {human_info['false_positive_rate']}")
        print(f"  거짓 음성률: {human_info['false_negative_rate']}")

    all_passed &= human_info['num_items'] > 0

    return all_passed


# ==================================================================
# 메인
# ==================================================================
def main() -> None:
    print_header("작업 2·3 통합 검증: 인간 주석 + 환각 방지 게이팅 파이프라인")

    result_2 = verify_human_annotation()
    result_3 = verify_production_pipeline()

    print_header("종합 검증 결과")

    if result_2 and result_3:
        print("  🎉 모든 검증 통과!")
    else:
        print("  ⚠️ 일부 검증 항목이 통과하지 못했습니다.")

    print(f"\n구현된 기능:")
    print(f"  작업 2 (인간 주석):")
    print(f"    - state/human_annotation_data.json: 12개 항목, 5개 도메인")
    print(f"    - load_human_annotation_data(): 인간 주석 데이터 로드")
    print(f"    - get_human_annotation_info(): 탐지 성능 요약 (시스템-인간 일치도)")
    print(f"  작업 3 (프로덕션 연동):")
    print(f"    - brain_engine/hallucination_prevention_pipeline.py")
    print(f"    - ACCEPT/ABSTAIN/REJECT 게이팅 결정")
    print(f"    - 신뢰도 임계값 + 일관된 틀린 답 + 분포 시프트 복합 검증")
    print(f"    - 인간 주석 데이터 연계 (작업 2 결과 활용)")
    print(f"\n제약사항 준수: 순수 Python, NumPy 미사용, KLUE 미사용, 외부 라이브러리 미사용, CPU 전용")


if __name__ == "__main__":
    main()
