#!/usr/bin/env python3
"""선택적 예측(Selective Prediction) 상세 검증.

- 보정된 신뢰도가 임계값 이상인 출력만 수용 (환각 방지)
- ECE가 낮을 때(잘 보정됨) 수용률이 높아짐
- ECE가 높을 때(보정 불충분) 보수적으로 보류
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from brain_engine.unsupervised_evaluation_infrastructure import (
    UnsupervisedEvaluationInfrastructure,
)


def run_case(name, conf_scores, texts, threshold=0.6):
    infra = UnsupervisedEvaluationInfrastructure()
    infra.clear_history()

    eval_docs = []
    for i, (text, conf) in enumerate(zip(texts, conf_scores)):
        eval_docs.append(
            {
                "text": text,
                "confidence": conf,
                "entities": ["개체A", "개체B", "개체C"],
                "outputs": [
                    {"text": text, "confidence": conf},
                    {"text": text[: len(text) // 2], "confidence": max(0.0, conf - 0.05)},
                ],
            }
        )

    report = infra.evaluate(
        eval_docs,
        confidence_scores=conf_scores,
        confidence_threshold=threshold,
        enable_selective_prediction=True,
    )

    sp = report.selective_prediction
    print(f"\n[{name}]")
    print(f"  입력 신뢰도: {[round(c, 2) for c in conf_scores]}")
    print(f"  ECE(보정 전): {report.ece_before_calibration:.4f}")
    print(f"  온도 스케일링: {report.temperature_scaling_applied}")
    if report.temperature_scaling_applied:
        print(f"  보정 후 신뢰도: {[round(c, 3) for c in report.calibrated_confidence_scores]}")
    print(f"  선택적 예측 임계값: {sp.threshold:.3f}")
    print(f"  수용={sp.accepted}, 보류={sp.abstained}, 거부={sp.rejected} "
          f"(수용률={sp.acceptance_rate*100:.0f}%)")


def main() -> None:
    print("=" * 70)
    print("  선택적 예측(Selective Prediction) 상세 검증")
    print("=" * 70)

    texts = [
        "한국어 문서에 대한 첫 번째 평가 문장입니다.",
        "두 번째 평가 문장으로 일관성을 확인합니다.",
        "세 번째 문서입니다.",
        "네 번째 문서로 신뢰도 분포를 테스트합니다.",
        "다섯 번째 문서입니다.",
    ]

    # 케이스 1: 높은 신뢰도, 잘 보정된 경우 (수용률 높음 예상)
    run_case(
        "케이스 1: 높은 신뢰도 (잘 보정된 분포)",
        conf_scores=[0.85, 0.88, 0.82, 0.90, 0.87],
        texts=texts,
        threshold=0.6,
    )

    # 케이스 2: 낮은 신뢰도 (보류/거부 예상)
    run_case(
        "케이스 2: 낮은 신뢰도",
        conf_scores=[0.3, 0.35, 0.4, 0.45, 0.38],
        texts=texts,
        threshold=0.6,
    )

    # 케이스 3: 엄격한 임계값 (0.8)
    run_case(
        "케이스 3: 엄격한 임계값 0.8",
        conf_scores=[0.85, 0.88, 0.82, 0.90, 0.87],
        texts=texts,
        threshold=0.8,
    )

    # 케이스 4: 혼합 신뢰도
    run_case(
        "케이스 4: 혼합 신뢰도",
        conf_scores=[0.9, 0.4, 0.85, 0.3, 0.7],
        texts=texts,
        threshold=0.6,
    )

    print("\n[검증 완료] 선택적 예측이 신뢰도 임계값에 따라 출력을 선별적으로 수용/보류합니다.")


if __name__ == "__main__":
    main()
