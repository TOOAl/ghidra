#!/usr/bin/env python3
"""신규 모듈 기능 테스트 (whole_context_integrator, confidence_threshold_optimizer, evaluate_light)."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from brain_engine.whole_context_integrator import (
    WholeContextIntegrator, get_whole_context_integrator,
    ContextFrame, WholeContextAssessment
)
from brain_engine.confidence_threshold_optimizer import (
    ConfidenceThresholdOptimizer, get_confidence_threshold_optimizer,
    ThresholdDecision, ThresholdOptimizationReport
)
from brain_engine.unsupervised_evaluation_infrastructure import (
    get_unsupervised_evaluation_infrastructure
)

print("=== 신규 모듈 import 성공 ===")

# 1. WholeContextIntegrator 테스트
integrator = WholeContextIntegrator()
frame = integrator.build_context_frame(
    text="서울이 대한민국의 수도이다. 세종대왕이 한글을 창제하였다.",
    language="ko",
    entities=["서울", "대한민국", "세종대왕", "한글"],
    causal_relations=[("세종대왕", "한글 창제", 0.95)]
)
print(f"[맥락 프레임] context_completeness={frame.context_completeness}, "
      f"var_ratio={frame.situation_variable_ratio}, "
      f"coref={frame.coreference_confidence_avg}, "
      f"causal_depth={frame.causal_chain_max_depth}, "
      f"ekg={frame.ekg_context_coherence}")

assessment = integrator.assess_whole_context()
print(f"[전체 맥락 평가] overall={assessment.overall_context_completeness}, "
      f"frames={assessment.total_frames}")
print(f"  결손 지표: {assessment.missing_context_indicators}")
print(f"  모순 지표: {assessment.contradiction_indicators}")
print(f"  권장사항: {assessment.recommendations[:2]}")

# 2. ContextFrame to_dict
d = frame.to_dict()
assert "situation_binding" in d
assert "coreference_links" in d
assert "causal_chains" in d
assert "context_completeness" in d
print("[ContextFrame.to_dict] 성공")

# 3. ConfidenceThresholdOptimizer 테스트
optimizer = ConfidenceThresholdOptimizer()
decision = optimizer.decide(
    text="서울은 대한민국의 수도이다.",
    confidence=0.9,
    domain="일반"
)
print(f"[임계값 결정] decision={decision.decision.value}, "
      f"threshold={decision.threshold}, "
      f"cal_conf={decision.calibrated_confidence:.3f}, "
      f"domain_base={decision.domain_base}, "
      f"ece_factor={decision.ece_factor}, "
      f"consistency_factor={decision.consistency_factor}, "
      f"factual_factor={decision.factual_factor}, "
      f"geometry_factor={decision.geometry_factor}")

# Conformal 데이터 누적 및 fit
for i in range(10):
    conf = 0.9 - i * 0.05
    acc = 1.0 if conf > 0.5 else 0.0
    optimizer._conformal_confidences.append(conf)
    optimizer._conformal_accuracies.append(acc)
optimizer.fit_conformal()
print(f"[Conformal fit] fitted={optimizer._conformal_fitted}, "
      f"threshold={optimizer._conformal_threshold:.4f}")

report = optimizer.evaluate_batch()
print(f"[배치 평가] total={report.total_decisions}, "
      f"accept_rate={report.accept_rate:.3f}, "
      f"participation_rate={report.participation_rate:.3f}")

# 4. evaluate_light 테스트
infra = get_unsupervised_evaluation_infrastructure()
light_report = infra.evaluate_light(
    documents=[
        {"text": "서울은 대한민국의 수도이다.", "confidence": 0.9},
        {"text": "광합성은 식물이 빛 에너지를 화학 에너지로 변환한다.", "confidence": 0.85},
    ],
    confidence_scores=[0.9, 0.85],
    enable_selective_prediction=True,
)
print(f"[evaluate_light] consistency={light_report.consistency.consistency_ratio:.3f}, "
      f"completeness={light_report.context_completeness:.3f}, "
      f"selective_accept={light_report.selective_prediction.acceptance_rate:.3f}")

# 5. get_whole_context_integrator 싱글톤
integrator2 = get_whole_context_integrator()
assert integrator2 is not None
print("[싱글톤 get_whole_context_integrator] 성공")

# 6. get_confidence_threshold_optimizer 싱글톤
optimizer2 = get_confidence_threshold_optimizer()
assert optimizer2 is not None
print("[싱글톤 get_confidence_threshold_optimizer] 성공")

print("\n=== 모든 신규 모듈 기능 테스트 성공 ===")
