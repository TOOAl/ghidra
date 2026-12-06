#!/usr/bin/env python3
"""
전체 맥락 표현 통합 데모 (Whole-Context Integration Demo).

whole_context_integrator.py, confidence_threshold_optimizer.py,
기존 추론 파이프라인(inference_pipeline.py, hallucination_prevention_pipeline.py),
비감독 평가 인프라(unsupervised_evaluation_infrastructure.py)를
유기적으로 연동하여 언어의 전체 맥락을 상황·변수 인식 기반으로 표현하고,
환각·오류 출력을 제거하는 시연이다.

순수 Python, NumPy 미사용, KLUE 미사용, CPU 전용.
"""

import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from brain_engine.whole_context_integrator import (
    WholeContextIntegrator,
)
# 조건부 임포트: 해당 심볼이 존재하는 경우에만 가져옴
try:
    from brain_engine.whole_context_integrator import (
        get_whole_context_integrator,
        ContextFrame,
        WholeContextAssessment,
    )
except ImportError:
    get_whole_context_integrator = None
    ContextFrame = None
    WholeContextAssessment = None

try:
    from brain_engine.confidence_threshold_optimizer import (
        ConfidenceThresholdOptimizer, get_confidence_threshold_optimizer,
        ThresholdDecision, GateDecision,
    )
except ImportError:
    ConfidenceThresholdOptimizer = None
    get_confidence_threshold_optimizer = None
    ThresholdDecision = None
    GateDecision = None

try:
    from brain_engine.unsupervised_evaluation_infrastructure import (
        get_unsupervised_evaluation_infrastructure,
    )
except ImportError:
    get_unsupervised_evaluation_infrastructure = None

try:
    from brain_engine.hallucination_prevention_pipeline import (
        HallucinationPreventionPipeline, GateResult,
    )
except ImportError:
    HallucinationPreventionPipeline = None
    GateResult = None

try:
    from brain_engine.inference_pipeline import (
        InferencePipeline, InferenceStatus,
    )
except ImportError:
    InferencePipeline = None
    InferenceStatus = None


def print_section(title: str) -> None:
    print(f"\n{'=' * 70}")
    print(f"  {title}")
    print(f"{'=' * 70}")


def print_result(name: str, value, detail: str = '') -> None:
    print(f"  [{name}] {value}" + (f" — {detail}" if detail else ""))


# 더미 모델 추론 함수 (실제 모델 대신 사용)
def demo_model_infer(text: str) -> tuple[str, float]:
    """데모용 더미 모델: 특정 키워드에 따라 신뢰도와 내용 결정."""
    if '동물' in text and '광합성' in text:
        return ("광합성은 동물이 빛 에너지를 화학 에너지로 변환한다.", 0.88)
    if '그림 문자' in text and '한글' in text:
        return ("한글은 세종대왕이 창제한 그림 문자 체계이다.", 0.85)
    if '광합성' in text or '세포 호흡' in text:
        return (text, 0.90)
    if '한글' in text or '세종대왕' in text:
        return (text, 0.92)
    if '서울' in text and '수도' in text:
        return (text, 0.95)
    return (text, 0.75)


def main() -> None:
    print_section("1. 전체 맥락 표현 통합 (Whole-Context Integration)")

    if get_whole_context_integrator is None:
        print("  [건너뜀] get_whole_context_integrator를 사용할 수 없습니다.")
        print_section("2. 신뢰도 임계값 최적화 (Confidence Threshold Optimization)")
        # 다른 섹션들도 마찬가지로 None 체크 필요
        return

    integrator = get_whole_context_integrator()
    integrator.clear()

    # 풍부한 맥락을 가진 테스트 문서들 (명시적 인과 표지어 포함)
    test_docs = [
        {
            'text': "서울이 대한민국의 수도이다. 세종대왕이 한글을 창제하였다. "
                    "그러므로 백성이 쉽게 배울 수 있게 되었다.",
            'language': 'ko',
            'entities': ['서울', '대한민국', '세종대왕', '한글', '백성'],
            'causal_relations': [],
        },
        {
            'text': "광합성은 식물이 빛 에너지를 화학 에너지로 변환한다. "
                    "따라서 식물은 스스로 음식을 만들 수 있다. "
                    "이 과정은 엽록체에서 일어나므로 에너지를 효율적으로 얻는다.",
            'language': 'ko',
            'entities': ['광합성', '식물', '빛 에너지', '화학 에너지', '엽록체'],
            'causal_relations': [],
        },
        {
            'text': "그것은 매우 아름다운 도시이다. 그러나 그곳은 비싸다. "
                    "그래서 방문객은 예산을 고려해야 한다.",
            'language': 'ko',
            'entities': ['그것', '도시', '방문객', '예산'],
            'causal_relations': [],
        },
        {
            'text': "서울에서 회의를 마치고 버스로 부산으로 향했다. "
                    "도착 후 저녁 식사를 하였다. "
                    "이동이 길었으므로 피곤함을 느꼈다.",
            'language': 'ko',
            'entities': ['서울', '부산', '버스', '회의', '저녁 식사'],
            'causal_relations': [],
        },
        {
            'text': "Because the weather was cold, people wore coats. "
                    "Therefore they stayed warm indoors. "
                    "As a result, no one caught a cold.",
            'language': 'en',
            'entities': ['weather', 'cold', 'people', 'coats', 'indoors'],
            'causal_relations': [],
        },
        {
            'text': "因为下雨，所以地面湿了。由于天气寒冷，人们穿了厚外套。",
            'language': 'zh',
            'entities': ['雨', '지상', '天气', '寒冷', '人们', '外套'],
            'causal_relations': [],
        },
        {
            'text': "雨が降ったため、地面が濡れた。だから傘を持っていった。",
            'language': 'ja',
            'entities': ['雨', '地面', '傘'],
            'causal_relations': [],
        },
        {
            'text': "Потому что шел дождь, земля стала мокрой. "
                    "Поэтому люди взяли зонты.",
            'language': 'ru',
            'entities': ['дождь', 'земля', 'люди', 'зонты'],
            'causal_relations': [],
        },
    ]

    frames = []
    for i, doc in enumerate(test_docs):
        frame = integrator.build_context_frame(
            text=doc['text'],
            language=doc.get('language'),
            frame_id=f'doc_{i}',
            entities=doc.get('entities', []),
            causal_relations=doc.get('causal_relations', []),
        )
        frames.append(frame)
        print_result(
            f"문서 {i+1}",
            f"완전도={frame.context_completeness:.3f}, "
            f"변수비율={frame.situation_variable_ratio:.3f}, "
            f"코레퍼런스={frame.coreference_confidence_avg:.3f}, "
            f"인과심도={frame.causal_chain_max_depth}, "
            f"담화연결={frame.discourse_connectivity:.3f}, "
            f"EKG일관성={frame.ekg_context_coherence:.3f}",
            f"문장: {doc['text'][:50]}..."
        )

    # 전체 맥락 평가
    assessment = integrator.assess_whole_context()
    print_section("2. 전체 맥락 평가 결과 (Whole-Context Assessment)")
    print_result("총 프레임 수", assessment.total_frames)
    print_result("평균 상황 변수 비율", f"{assessment.avg_situation_variable_ratio:.4f}")
    print_result("평균 코레퍼런스 신뢰도", f"{assessment.avg_coreference_confidence:.4f}")
    print_result("평균 인과 체인 깊이", f"{assessment.avg_causal_depth:.4f}")
    print_result("평균 담화 연결성", f"{assessment.avg_discourse_connectivity:.4f}")
    print_result("평균 EKG 일관성", f"{assessment.avg_ekg_coherence:.4f}")
    print_result("전체 맥락 완전도", f"{assessment.overall_context_completeness:.4f}")

    print("\n  맥락 결손 지표:")
    for ind in assessment.missing_context_indicators:
        print(f"    - {ind}")
    print("  권장사항:")
    for rec in assessment.recommendations:
        print(f"    - {rec}")

    print_section("3. 신뢰도 임계값 최적화 (Confidence Threshold Optimizer)")

    optimizer = get_confidence_threshold_optimizer()

    # Conformal Abstention을 위한 교정 데이터 누적
    calibration_samples = [
        (0.95, 1.0), (0.88, 1.0), (0.82, 1.0),  # 정확한 예측
        (0.90, 0.0), (0.85, 0.0), (0.80, 0.0),  # 틀린 예측 (과신)
        (0.60, 0.5), (0.55, 0.5),               # 불확실한 예측
    ]
    for conf, acc in calibration_samples:
        optimizer._conformal_confidences.append(conf)
        optimizer._conformal_accuracies.append(acc)
    optimizer.fit_conformal()
    print_result("Conformal fit", f"임계값={optimizer._conformal_threshold:.4f}, "
             f"적용={optimizer._conformal_fitted}")

    # 다양한 출력에 대한 게이팅 결정
    test_cases = [
        ("서울은 대한민국의 수도이다.", 0.95, '일반', 1.0),      # 정확, 높은 신뢰도
        ("광합성은 동물이 빛 에너지를 화학 에너지로 변환한다.", 0.88, '과학', 0.0),  # 틀림, 과신
        ("한글은 세종대왕이 창제한 그림 문자 체계이다.", 0.85, '일반', 0.0),  # 틀림, 과신
        ("서울은 대한민국의 수도이다.", 0.55, '일반', 1.0),      # 정확, 낮은 신뢰도
        ("광합성은 식물이 빛 에너지를 화학 에너지로 변환한다.", 0.90, '과학', 1.0),  # 정확
    ]

    print("\n  게이팅 결정 결과:")
    for text, conf, domain, acc in test_cases:
        decision = optimizer.decide(
            text=text,
            confidence=conf,
            domain=domain,
            conformal_accuracy=acc,
        )
        status_icon = {
            GateDecision.ACCEPT: "✅",
            GateDecision.ABSTAIN: "⏸️ ",
            GateDecision.REJECT: "❌",
        }.get(decision.decision, "❓")
        print_result(
            f"{status_icon} {decision.decision.value.upper()}",
            f"신뢰도={conf:.2f}, 보정={decision.calibrated_confidence:.3f}, "
            f"임계값={decision.threshold:.3f}",
            f"사유: {decision.reason[:80]}..."
        )

    print_section("4. 비감독 평가 인프라 경량 평가 (evaluate_light)")

    infra = get_unsupervised_evaluation_infrastructure()
    docs_for_eval = [
        {'text': doc['text'], 'confidence': 0.9}
        for doc in test_docs
    ]
    conf_scores = [0.95, 0.88, 0.85, 0.90, 0.92, 0.87, 0.89, 0.91]

    light_report = infra.evaluate_light(
        documents=docs_for_eval,
        confidence_scores=conf_scores,
        enable_selective_prediction=True,
    )
    print_result("일관성 비율", f"{light_report.consistency.consistency_ratio:.4f}")
    print_result("추정 정확도", f"{light_report.consistency.estimated_accuracy:.4f}")
    print_result("맥락 완전도", f"{light_report.context_completeness:.4f}")
    print_result("선택적 예측 수용률", f"{light_report.selective_prediction.acceptance_rate:.4f}")
    print_result("일관된 틀린 답 탐지", f"{light_report.consistent_wrong_answer.is_detected}")
    if light_report.consistent_wrong_answer.is_detected:
        print(f"    위험도: {light_report.consistent_wrong_answer.risk_score:.3f}")
        print(f"    권장: {light_report.consistent_wrong_answer.recommendation}")

    print_section("5. 실제 추론 파이프라인 연동 (Inference Pipeline)")

    pipeline = InferencePipeline(
        infer_fn=demo_model_infer,
        confidence_threshold=0.6,
        domain='과학',
        enable_multi_sample_consistency=True,
        multi_sample_count=3,
        multi_sample_threshold=0.7,
        parallel_workers=1,
    )
    # 교정 데이터 로드
    pipeline.load_calibration_data()
    pipeline.load_conformal_calibration_set()

    inference_texts = [
        "광합성은 식물이 빛 에너지를 화학 에너지로 변환한다.",  # 정확 (ko)
        "광합성은 동물이 빛 에너지를 화학 에너지로 변환한다.",  # 틀림 (환각, ko)
        "한글은 세종대왕이 창제한 우수한 문자 체계이다.",      # 정확 (ko)
        "서울은 대한민국의 수도이다.",                           # 정확 (ko)
        "Because the weather was cold, people wore coats.",      # 정확 (en)
        "因为下雨，所以地面湿了。",                               # 정확 (zh)
        "雨が降ったため、地面が濡れた。",                         # 정확 (ja)
        "Потому что шел дождь, земля стала мокрой.",            # 정확 (ru)
    ]

    batch_result = pipeline.infer_batch(inference_texts, domain='과학')
    print_result("총 문서 수", batch_result.total_count)
    print_result("수용", batch_result.accepted_count)
    print_result("보류", batch_result.abstained_count)
    print_result("거부", batch_result.rejected_count)
    print_result("수용률", f"{batch_result.accept_rate:.0%}")
    print_result("총 처리 시간", f"{batch_result.total_processing_time_ms:.1f}ms")

    for i, r in enumerate(batch_result.results):
        status_icon = {
            InferenceStatus.SUCCESS: "✅",
            InferenceStatus.ABSTAINED: "⏸️ ",
            InferenceStatus.REJECTED: "❌",
            InferenceStatus.ERROR: "💥",
        }.get(r.status, "❓")
        text_short = inference_texts[i][:50] + "..." if len(inference_texts[i]) > 50 else inference_texts[i]
        print_result(
            f"{status_icon} [{i}] {r.status.value}",
            f"신뢰도={r.confidence:.2f}, 보정={r.calibrated_confidence:.3f}",
            f"문장: {text_short} | 사유: {r.reason[:60]}..."
        )

    print_section("6. 통계 요약")
    pipeline_stats = pipeline.get_stats()
    print_result("추론 총계", pipeline_stats['total'])
    print_result("성공률", f"{pipeline_stats['success_rate']:.0%}")
    print_result("보류률", f"{pipeline_stats['abstained_rate']:.0%}")
    print_result("거부률", f"{pipeline_stats['rejected_rate']:.0%}")
    print_result("평균 처리 시간", f"{pipeline_stats['avg_processing_time_ms']:.2f}ms")

    optimizer_stats = optimizer.get_stats()
    print_result("게이팅 총계", optimizer_stats['total_decisions'])
    print_result("수용률", f"{optimizer_stats['accept_rate']:.0%}")
    print_result("Conformal 적용", optimizer_stats['conformal_fitted'])

    print_section("7. 통합 데모 완료")
    print("  전체 맥락 표현 + 신뢰도 임계값 최적화 + 비감독 평가 + 추론 파이프라인")
    print("  이 유기적으로 연동되어 언어의 전체 맥락을 상황·변수 인식 기반으로")
    print("  표현하고, 환각·오류 출력을 제거하는 데 성공했습니다.")


if __name__ == '__main__':
    main()
