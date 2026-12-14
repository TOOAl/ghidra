"""Regression tests for whole-context, confidence, and lightweight evaluation APIs."""

from __future__ import annotations

from brain_engine.confidence_threshold_optimizer import (
    ConfidenceThresholdOptimizer,
    get_confidence_threshold_optimizer,
)
from brain_engine.hallucination_prevention_pipeline import (
    HallucinationPreventionPipeline,
)
from brain_engine.unsupervised_evaluation_infrastructure import (
    UnsupervisedEvaluationInfrastructure,
)
from brain_engine.whole_context_integrator import (
    WholeContextIntegrator,
    get_whole_context_integrator,
)


def test_whole_context_frame_and_assessment():
    integrator = WholeContextIntegrator()
    frame = integrator.build_context_frame(
        text="서울이 대한민국의 수도이다. 세종대왕이 한글을 창제하였다.",
        language="ko",
        entities=["서울", "대한민국", "세종대왕", "한글"],
        causal_relations=[("세종대왕", "한글 창제", 0.95)],
    )

    assessment = integrator.assess_whole_context()
    serialized = frame.to_dict()

    assert 0.0 <= frame.context_completeness <= 1.0
    assert assessment.total_frames == 1
    assert "situation_binding" in serialized
    assert "coreference_links" in serialized
    assert "causal_chains" in serialized
    assert "context_completeness" in serialized


def test_confidence_threshold_optimizer_records_and_fits(tmp_path):
    pipeline = HallucinationPreventionPipeline()
    pipeline.infrastructure = UnsupervisedEvaluationInfrastructure(
        history_path=str(tmp_path / "evaluation_history.json")
    )
    optimizer = ConfidenceThresholdOptimizer(pipeline=pipeline)
    decision = optimizer.decide(
        text="서울은 대한민국의 수도이다.",
        confidence=0.9,
        domain="일반",
    )
    assert decision.decision is not None
    assert 0.0 <= decision.threshold <= 1.0

    for index in range(10):
        confidence = 0.9 - index * 0.05
        optimizer._conformal_confidences.append(confidence)
        optimizer._conformal_accuracies.append(1.0 if confidence > 0.5 else 0.0)
    optimizer.fit_conformal()
    report = optimizer.evaluate_batch()

    assert optimizer._conformal_fitted
    assert report.total_decisions == 1
    assert 0.0 <= report.participation_rate <= 1.0


def test_evaluate_light_uses_isolated_history(tmp_path):
    history_path = tmp_path / "evaluation_history.json"
    evaluator = UnsupervisedEvaluationInfrastructure(history_path=str(history_path))
    report = evaluator.evaluate_light(
        documents=[
            {"text": "서울은 대한민국의 수도이다.", "confidence": 0.9},
            {
                "text": "광합성은 식물이 빛 에너지를 화학 에너지로 변환한다.",
                "confidence": 0.85,
            },
        ],
        confidence_scores=[0.9, 0.85],
        enable_selective_prediction=True,
        save_history=False,
    )

    assert 0.0 <= report.consistency.consistency_ratio <= 1.0
    assert 0.0 <= report.context_completeness <= 1.0
    assert 0.0 <= report.selective_prediction.acceptance_rate <= 1.0
    assert not history_path.exists()


def test_shared_integrator_factories_are_stable():
    assert get_whole_context_integrator() is get_whole_context_integrator()
    assert get_confidence_threshold_optimizer() is get_confidence_threshold_optimizer()
