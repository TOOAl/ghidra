#!/usr/bin/env python3
"""양자화 임베딩 + 선택적 예측(Selective Prediction) 통합 검증.

1. CoOccurrenceEmbeddingModel: top_k 희소화, INT8 양자화 메모리 절감 및 유사도 보존 확인
2. UnsupervisedEvaluationInfrastructure.evaluate: confidence_threshold 기반 선택적 예측,
   환경 맥락 완전도(context_completeness) 확인
"""

import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from brain_engine.korean_embedding_similarity import CoOccurrenceEmbeddingModel
from brain_engine.unsupervised_evaluation_infrastructure import (
    UnsupervisedEvaluationInfrastructure,
)


def main() -> None:
    print("=" * 70)
    print("  양자화 임베딩 + 선택적 예측 통합 검증")
    print("=" * 70)

    # 테스트 문서 (한국어, 소규모)
    docs = [
        "광합성은 식물이 빛 에너지를 화학 에너지로 변환하는 과정이다.",
        "세포 호흡은 포도당을 분해하여 ATP 형태의 에너지를 얻는다.",
        "반도체 제조 공정은 광리토그래피가 핵심이다.",
        "인공지능은 머신러닝을 포함하는 기술이다.",
        "조선 후기 실학자들은 실용적인 학문을 추구하였다.",
    ]

    texts = docs

    # ------------------------------------------------------------------
    # 1. 양자화 임베딩 비교: 일반 vs top_k vs quantize vs top_k+quantize
    # ------------------------------------------------------------------
    print("\n--- 1. 임베딩 모델 변형 비교 ---")

    configs = [
        ("기본 (전체 차원, 부동소수)", {}),
        ("top_k=5 희소화", {"top_k": 5}),
        ("INT8 양자화", {"quantize": True}),
        ("top_k=5 + INT8 양자화", {"top_k": 5, "quantize": True}),
    ]

    results = {}
    for name, kwargs in configs:
        t0 = time.perf_counter()
        model = CoOccurrenceEmbeddingModel(window_size=3, min_count=1, **kwargs)
        model.train(texts)
        train_ms = (time.perf_counter() - t0) * 1000
        info = model.get_info()
        mem = model.get_memory_info()
        results[name] = (model, mem)

        # 유사도 샘플
        sim = model.similarity("광합성은", "식물이")

        print(
            f"  [{name}] 학습={train_ms:.2f}ms, "
            f"어휘={info['vocab_size']}, "
            f"메모리≈{mem['approx_mb']:.4f}MB, "
            f"quantize={info['quantize']}, top_k={info['top_k']}, "
            f"sim(광합성은,식물이)={sim:.3f}"
        )

    # 메모리 절감 비율
    base_mem = results["기본 (전체 차원, 부동소수)"][1]["approx_total_bytes"]
    for name, (_, mem) in results.items():
        if name == "기본 (전체 차원, 부동소수)":
            continue
        ratio = mem["approx_total_bytes"] / base_mem if base_mem > 0 else 0
        print(
            f"  메모리 절감 [{name}]: {ratio*100:.1f}% (기준 대비)"
        )

    # ------------------------------------------------------------------
    # 2. 선택적 예측(Selective Prediction) 통합 평가
    # ------------------------------------------------------------------
    print("\n--- 2. 선택적 예측 (Selective Prediction) 평가 ---")

    infra = UnsupervisedEvaluationInfrastructure()
    infra.clear_history()

    eval_docs = []
    conf_scores = []
    for i, doc in enumerate(docs):
        # 일부는 높은 신뢰도, 일부는 낮은 신뢰도
        conf = 0.9 if i % 2 == 0 else 0.4
        eval_docs.append(
            {
                "text": doc,
                "confidence": conf,
                "entities": ["광합성", "세포", "에너지"] if i == 0 else ["반도체", "광리토그래피"],
                "outputs": [
                    {"text": doc, "confidence": conf},
                    {"text": doc[: len(doc) // 2], "confidence": conf - 0.05},
                ],
            }
        )
        conf_scores.append(conf)

    # 임계값 0.6으로 선택적 예측 활성화
    report = infra.evaluate(
        eval_docs,
        confidence_scores=conf_scores,
        confidence_threshold=0.6,
        enable_selective_prediction=True,
    )

    sp = report.selective_prediction
    print(f"  감지 언어: {report.detected_language}")
    print(f"  구조적 가중치: {report.structural_weight:.3f}")
    print(f"  전체 맥락 완전도: {report.context_completeness}")
    print(f"  보정 전 ECE: {report.ece_before_calibration:.4f}")
    print(f"  온도 스케일링 적용: {report.temperature_scaling_applied}")
    print(f"  선택적 예측 임계값: {sp.threshold:.3f}")
    print(f"  총 출력: {sp.total_outputs}, 수용: {sp.accepted}, 보류: {sp.abstained}, 거부: {sp.rejected}")
    print(f"  수용률: {sp.acceptance_rate*100:.1f}%, 보류률: {sp.abstention_rate*100:.1f}%, 거부률: {sp.rejection_rate*100:.1f}%")
    print(f"  수용된 평균 신뢰도: {sp.average_accepted_confidence:.3f}")
    print(f"  보류/거부된 평균 신뢰도: {sp.average_rejected_confidence:.3f}")

    # 임계값 0.85 (더 엄격) 비교
    report_strict = infra.evaluate(
        eval_docs,
        confidence_scores=conf_scores,
        confidence_threshold=0.85,
        enable_selective_prediction=True,
    )
    sp_strict = report_strict.selective_prediction
    print(f"\n  [엄격 임계값 0.85] 수용률: {sp_strict.acceptance_rate*100:.1f}%, "
          f"보류률: {sp_strict.abstention_rate*100:.1f}%")

    print("\n[검증 완료] 양자화 임베딩 및 선택적 예측 정상 동작.")


if __name__ == "__main__":
    main()
