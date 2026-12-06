"""예측 파이프라인 모듈.

PredictionAggregator: 규칙/KB/일반화자/신경망 후보를 통합해 최종 예측을 결정.
hybrid_predict: 하이브리드 모델 엔드투엔드 예측 함수.
TestTimeReasoner: 테스트 타임 추론 (임계값 완화 기반 재추론).
"""

from __future__ import annotations

from typing import Optional

import torch

from brain_engine.config_loader import ConfigLoader
from brain_engine.kb_manager import KnowledgeBaseManager  # noqa: F401  (type hint compatibility)
from brain_engine.model import HybridConfig, HybridRuleNeuralModel  # noqa: F401
from brain_engine.static_verifier import StaticVerificationLayer, verify_extraction


def _kb_lookup(
    model: HybridRuleNeuralModel,
    text: Optional[str],
    lang: str,
    var_name: str,
    kb_conf_thresh: Optional[float] = None,
) -> tuple[Optional[str], float, bool]:
    """지식 베이스에서 항목을 조회한다. (하위 호환성을 위해 KnowledgeBaseManager.lookup에 위임)"""
    kb = getattr(model, "kb_manager", None)
    if kb is None:
        return None, 0.0, False
    return kb.lookup(text, lang, var_name, kb_conf_thresh)


class PredictionAggregator:
    """규칙/KB/일반화자/신경망 후보를 통합해 최종 예측을 결정하는 집계자.

    우선순위:
      1. 규칙 (높은 정밀도)
      2. 지식 베이스
      3. 규칙 일반화자
      4. 하이브리드 (규칙 존재 + 신경망 존재 임계값 이상)
      5. 순수 신경망
    """

    def __init__(self, model: HybridRuleNeuralModel) -> None:
        self.model = model
        self.cfg = model.config

    def compute_calibrated_rule_confidence(
        self, rule_conf: float, rule_value: Optional[str]
    ) -> float:
        """규칙 신뢰도를 캘리브레이터로 보정."""
        rule_calibrator = getattr(self.model, "rule_calibrator", None)
        if rule_calibrator is not None and rule_calibrator._trained and rule_value is not None:
            cw = self.cfg.cross_calibration_weight
            return rule_calibrator.calibrate_with_cross_correction(rule_conf, cross_weight=cw)
        return rule_conf

    def compute_neural_confidence(
        self, calibrated_prob_exist: float, confidence_head_val: float
    ) -> float:
        """신경망 존재 확률과 confidence head 값을 결합해 최종 신경망 신뢰도 산출."""
        ch_weight = self.cfg.confidence_head_weight
        neural_conf_raw = (
            (1.0 - ch_weight) * calibrated_prob_exist + ch_weight * confidence_head_val
        )
        return max(1.0 - neural_conf_raw, neural_conf_raw)

    def determine_final_prediction(
        self,
        var_name: str,
        rule_value: Optional[str],
        calibrated_rule_conf: float,
        rule_conf_thresh: float,
        kb_found: bool,
        kb_conf: float,
        generalizer_found: bool,
        generalizer_conf: float,
        calibrated_prob_exist: float,
        neural_conf: float,
    ) -> tuple[int, float, str]:
        """규칙/KB/일반화자/신경망 후보 중 최종 예측 태그, 신뢰도, 소스를 결정."""
        final_tag = 0
        final_conf = 0.0
        source = "none"
        abstract_set = {"목적", "조건", "결과"}
        thr = (
            self.cfg.abstract_threshold
            if var_name in abstract_set
            else self.cfg.entity_threshold
        )

        # 1순위: 규칙 (높은 정밀도)
        if rule_value is not None and calibrated_rule_conf >= rule_conf_thresh:
            return 1, calibrated_rule_conf, "rule"

        # 2순위: 지식 베이스
        if kb_found:
            return 1, kb_conf, "knowledge_base"

        # 3순위: 규칙 일반화자
        if generalizer_found and generalizer_conf >= rule_conf_thresh:
            return 1, generalizer_conf, "rule_generalizer"

        # 4순위: 하이브리드 (규칙 존재 + 신경망 존재 임계값 이상)
        if rule_value is not None and calibrated_rule_conf >= self.cfg.kb_conf_thresh:
            if calibrated_prob_exist >= thr:
                return 1, max(calibrated_rule_conf, neural_conf * 0.8), "hybrid"

        # 5순위: 순수 신경망
        if rule_value is None and not generalizer_found:
            if calibrated_prob_exist >= thr:
                return 1, neural_conf, "neural"

        return 0, 0.0, "none"

    def build_prediction_item(
        self,
        var_name: str,
        final_tag: int,
        final_conf: float,
        source: str,
        rule_value: Optional[str],
        rule_conf: float,
        calibrated_rule_conf: float,
        calibrated_prob_exist: float,
        neural_conf: float,
        confidence_head_val: float,
        prob_o: float,
        prob_bi: float,
        prob_exist: float,
    ) -> dict:
        """단일 변수에 대한 예측 결과 딕셔너리를 구성."""
        abstract_set = {"목적", "조건", "결과"}
        thr = (
            self.cfg.abstract_threshold
            if var_name in abstract_set
            else self.cfg.entity_threshold
        )
        return {
            "predicted_tag": final_tag,
            "confidence": final_conf,
            "source": source,
            "rule_value": rule_value,
            "rule_confidence": rule_conf,
            "calibrated_rule_confidence": calibrated_rule_conf,
            "neural_tag": 1 if calibrated_prob_exist >= thr else 0,
            "neural_confidence": neural_conf,
            "confidence_head_val": confidence_head_val,
            "prob_o": prob_o,
            "prob_bi": prob_bi,
            "prob_exist": prob_exist,
            "prob_no_exist": 1.0 - prob_exist,
        }


def hybrid_predict(
    model: HybridRuleNeuralModel,
    input_ids: torch.Tensor,
    mask: torch.Tensor,
    texts: list[str],
    langs: list[str],
    entity_threshold: Optional[float] = None,
    rule_conf_thresh: Optional[float] = None,
    abstract_threshold: Optional[float] = None,
    temperature: float = 1.0,
    explicit_vars: Optional[list[str]] = None,
    abstract_vars: Optional[list[str]] = None,
    test_time_reasoner: Optional["TestTimeReasoner"] = None,
) -> list[dict]:
    """하이브리드 모델 엔드투엔드 예측.

    Args:
        model: 하이브리드 모델 인스턴스
        input_ids: 입력 토큰 ID 텐서 (batch, seq_len)
        mask: 어텐션 마스크 (batch, seq_len)
        texts: 입력 텍스트 리스트
        langs: 언어 코드 리스트
        entity_threshold: 개체 변수 임계값 (설정 기본값 사용 시 None)
        rule_conf_thresh: 규칙 신뢰도 임계값 (설정 기본값 사용 시 None)
        abstract_threshold: 추상 변수 임계값 (설정 기본값 사용 시 None)
        temperature: 소프트맥스 온도
        explicit_vars: 명시적 변수 목록
        abstract_vars: 추상 변수 목록
        test_time_reasoner: 테스트 타임 추론기 (선택)

    Returns:
        샘플별 예측 결과 딕셔너리 리스트
    """
    model.eval()
    cfg = model.config
    # 입력 검증
    batch_size = input_ids.size(0)
    if texts is not None and len(texts) != batch_size:
        raise ValueError(f"texts 길이({len(texts)})가 배치 크기({batch_size})와 일치하지 않습니다")
    if langs is not None and len(langs) != batch_size:
        raise ValueError(f"langs 길이({len(langs)})가 배치 크기({batch_size})와 일치하지 않습니다")
    if input_ids.dim() != 2:
        raise ValueError(
            f"input_ids는 2차원이어야 합니다 (batch, seq_len), 받은 값: {input_ids.dim()}차원"
        )
    if mask.dim() != 2:
        raise ValueError(
            f"mask는 2차원이어야 합니다 (batch, seq_len), 받은 값: {mask.dim()}차원"
        )
    # 설정 기본값 적용 (명시적 인자가 우선)
    entity_threshold = entity_threshold if entity_threshold is not None else cfg.entity_threshold
    rule_conf_thresh = rule_conf_thresh if rule_conf_thresh is not None else cfg.rule_conf_thresh
    abstract_threshold = abstract_threshold if abstract_threshold is not None else cfg.abstract_threshold
    var_names = model.var_names
    if explicit_vars is None:
        explicit_vars = ["시간", "장소", "행위자", "수단"]
    if abstract_vars is None:
        abstract_vars = ["목적", "조건", "결과"]
    abstract_set = set(abstract_vars)
    aggregator = PredictionAggregator(model)
    with torch.no_grad():
        output = model(input_ids, mask, texts=texts, langs=langs)
    neural_logits = output["variable_outputs"]
    exist_logits = output["exist_logits"]
    rule_preds = output["rule_predictions"]
    confidences = output["confidence"]
    batch_size = input_ids.size(0)
    predictions = []
    rule_calibrator = getattr(model, "rule_calibrator", None)
    exist_calibrator = getattr(model, "exist_calibrator", None)
    use_rule_calibration = rule_calibrator is not None and rule_calibrator._trained
    use_exist_calibration = exist_calibrator is not None and exist_calibrator._trained
    # 정적 분석 검증 레이어 (OpenCodeReview 하이브리드 패턴:
    # 확정적 정적 분석이 신경망 일반화기 이전에 오탐지를 걸러냄)
    # 모델의 정적 검증기 인스턴스를 재사용해 통계가 누적되도록 함
    static_verifier = model.static_verifier

    for i in range(batch_size):
        pred_item = {}
        text_i = texts[i] if texts is not None and i < len(texts) else None
        lang_i = langs[i] if langs is not None and i < len(langs) else "ko"

        # 1단계: 모든 변수에 대한 규칙 추출 결과 수집
        raw_rule_results: dict[str, tuple[Optional[str], float]] = {}
        for var_name in var_names:
            if var_name in rule_preds and i < len(rule_preds[var_name]):
                raw_rule_results[var_name] = rule_preds[var_name][i]
            else:
                raw_rule_results[var_name] = (None, 0.0)

        # 2단계: 정적 분석 검증 레이어 적용 (확정적 검증)
        verified_rule_results = verify_extraction(
            raw_rule_results, text_i or "", lang_i, static_verifier
        )

        for var_name in var_names:
            kb_found = False
            kb_conf = 0.0
            kb_value = None
            # 검증된 규칙 결과 사용 (무효화된 항목은 None, 0.0)
            rule_value, rule_conf = verified_rule_results[var_name]

            calibrated_rule_conf = aggregator.compute_calibrated_rule_confidence(
                rule_conf, rule_value
            )

            generalizer_value = None
            generalizer_conf = 0.0
            generalizer_found = False
            if text_i is not None:
                rule_generalizer = getattr(model, "rule_generalizer", None)
                if rule_generalizer is not None:
                    generalizer_value, generalizer_conf, generalizer_found = (
                        rule_generalizer.generalize_lookup(text_i, var_name, lang_i)
                    )

            exist_logit = exist_logits[var_name][i]
            exist_probs = torch.softmax(exist_logit, dim=-1)
            prob_exist = exist_probs[1].item()
            calibrated_prob_exist = prob_exist
            if use_exist_calibration:
                cw = model.config.cross_calibration_weight
                calibrated_prob_exist = exist_calibrator.calibrate_with_cross_correction(
                    prob_exist, cross_weight=cw
                )

            confidence_head_val = confidences[i].item()
            neural_conf = aggregator.compute_neural_confidence(
                calibrated_prob_exist, confidence_head_val
            )
            # 기분 상태 기반 추론 보너스 적용 (BrainState)
            if hasattr(model, "brain_state") and model.brain_state is not None:
                m = model.brain_state.mood
                config_loader = model.config_loader
                focus_weight = config_loader.get_float("mood", "inference_bonus.focus_weight", 0.3)
                focus_center = config_loader.get_float("mood", "inference_bonus.focus_center", 0.5)
                fatigue_weight = config_loader.get_float("mood", "inference_bonus.fatigue_weight", 0.4)
                fatigue_center = config_loader.get_float("mood", "inference_bonus.fatigue_center", 0.3)
                bonus_min = config_loader.get_float("mood", "inference_bonus.min", 0.5)
                bonus_max = config_loader.get_float("mood", "inference_bonus.max", 1.5)
                bonus = (
                    1.0
                    + focus_weight * (m.focus - focus_center)
                    - fatigue_weight * (m.fatigue - fatigue_center)
                )
                neural_conf *= max(bonus_min, min(bonus_max, bonus))

            # 호기심 기반 적응형 임계값 조정
            curiosity_score = 0.0
            if hasattr(model, "curiosity_engine") and model.curiosity_engine is not None:
                # 현재 변수의 임계값을 호기심에 맞게 조정
                var_threshold = (
                    abstract_threshold if var_name in abstract_set else entity_threshold
                )
                curiosity_score = 1.0 - neural_conf  # 신뢰도가 낮을수록 호기심 상승
                adapted_threshold = model.curiosity_engine.get_adaptive_threshold(
                    lang_i, var_threshold, curiosity_score
                )
                # 호기심이 높으면 임계값을 낮춰 더 많은 후보 허용
                if adapted_threshold < var_threshold:
                    pass  # generalize_lookup 내부에서 이미 적응형 임계값 사용

            logits = neural_logits[var_name][i]
            probs = torch.softmax(logits / temperature, dim=-1)
            prob_o = probs[:, 0].mean().item()
            prob_bi = (probs[:, 1] + probs[:, 2]).mean().item()

            if text_i is not None:
                kb_value, kb_conf, kb_found = _kb_lookup(
                    model, text_i, lang_i, var_name
                )

            final_tag, final_conf, source = aggregator.determine_final_prediction(
                var_name,
                rule_value,
                calibrated_rule_conf,
                rule_conf_thresh,
                kb_found,
                kb_conf,
                generalizer_found,
                generalizer_conf,
                calibrated_prob_exist,
                neural_conf,
            )

            rlvr_candidates = []
            if rule_value is not None:
                rlvr_candidates.append(("rule", calibrated_rule_conf, 1))
            if kb_found:
                rlvr_candidates.append(("knowledge_base", kb_conf, 1))
            if generalizer_found:
                rlvr_candidates.append(("rule_generalizer", generalizer_conf, 1))
            thr_neural = abstract_threshold if var_name in abstract_set else entity_threshold
            if calibrated_prob_exist >= thr_neural:
                rlvr_candidates.append(("neural", neural_conf, 1))
            rlvr_candidates.append((source, final_conf, final_tag))
            if model.rlvr_calibrator is not None and len(rlvr_candidates) > 1:
                rlvr_source, rlvr_conf, rlvr_tag = model.rlvr_calibrator.grpo_style_select(
                    rlvr_candidates
                )
                final_tag = rlvr_tag
                final_conf = rlvr_conf
                source = rlvr_source

            pred_item[var_name] = aggregator.build_prediction_item(
                var_name,
                final_tag,
                final_conf,
                source,
                rule_value,
                rule_conf,
                calibrated_rule_conf,
                calibrated_prob_exist,
                neural_conf,
                confidence_head_val,
                prob_o,
                prob_bi,
                prob_exist,
            )
        pred_item["confidence"] = confidences[i].item()
        predictions.append(pred_item)
    if test_time_reasoner is not None:
        predictions = test_time_reasoner.refine(
            model=model,
            input_ids=input_ids,
            mask=mask,
            texts=texts,
            langs=langs,
            initial_preds=predictions,
            entity_threshold=entity_threshold,
            rule_conf_thresh=rule_conf_thresh,
            abstract_threshold=abstract_threshold,
        )

    # 언어 학습 공방 활동 기록 (유휴 시간 배경 훈련용)
    if getattr(model, "idle_trainer", None) is not None:
        model.idle_trainer.record_activity()

    # 기분 상태 업데이트 (예측 결과 기반, BrainState)
    if hasattr(model, "brain_state") and model.brain_state is not None:
        avg_conf = sum(
            p.get("confidence", 0.0) for p in predictions
        ) / max(len(predictions), 1)
        m = model.brain_state.mood
        config_loader = model.config_loader
        mood_cfg = config_loader.get_section("mood")
        success = mood_cfg.get("inference_success", {})
        failure = mood_cfg.get("inference_failure", {})
        if avg_conf > 0.5:
            model.brain_state.update_mood(
                focus=min(1.0, m.focus + success.get("focus_bonus", 0.05) * avg_conf),
                fatigue=min(1.0, m.fatigue + success.get("fatigue_penalty", 0.02) * len(model.var_names) / 8.0),
                curiosity=min(1.0, m.curiosity + success.get("curiosity_bonus", 0.02)),
                stability=min(1.0, m.stability + success.get("stability_bonus", 0.01)),
            )
        else:
            model.brain_state.update_mood(
                focus=max(0.0, m.focus - failure.get("focus_penalty", 0.08)),
                fatigue=min(1.0, m.fatigue + failure.get("fatigue_penalty", 0.05)),
                curiosity=max(0.0, m.curiosity - failure.get("curiosity_penalty", 0.02)),
                stability=max(0.0, m.stability - failure.get("stability_penalty", 0.03)),
            )

    # 호기심 버퍼: 낮은 신뢰도 예측을 탐색 대상으로 추가 (BrainState)
    if hasattr(model, "curiosity_engine") and model.curiosity_engine is not None:
        for i, pred in enumerate(predictions):
            text_i = texts[i] if texts is not None and i < len(texts) else ""
            lang_i = langs[i] if langs is not None and i < len(langs) else "ko"
            conf = pred.get("confidence", 0.0)
            if conf < 0.5 and text_i:
                model.curiosity_engine.add_item(
                    text=text_i,
                    lang=lang_i,
                    curiosity_score=1.0 - conf,
                    source="hybrid_predict",
                )

    return predictions


class TestTimeReasoner:
    """테스트 타임 추론기.

    임계값을 점진적으로 완화하면서 재추론을 수행해
    신뢰도가 낮은 예측을 보완한다.
    """

    def __init__(
        self,
        max_iterations: int = 3,
        thinking_budget: float = 0.5,
        threshold_decay: float = 0.1,
    ) -> None:
        self.max_iterations = max_iterations
        self.thinking_budget = thinking_budget
        self.threshold_decay = threshold_decay

    def refine(
        self,
        model: HybridRuleNeuralModel,
        input_ids: torch.Tensor,
        mask: torch.Tensor,
        texts: list[str],
        langs: list[str],
        initial_preds: list[dict],
        entity_threshold: float,
        rule_conf_thresh: float,
        abstract_threshold: float,
    ) -> list[dict]:
        """초기 예측을 테스트 타임 추론으로 정제한다."""
        model.eval()
        var_names = model.var_names
        batch_size = input_ids.size(0)
        refined_preds = [dict(p) for p in initial_preds]
        for i in range(batch_size):
            text_i = texts[i] if texts is not None and i < len(texts) else None
            lang_i = langs[i] if langs is not None and i < len(langs) else "ko"
            for iteration in range(self.max_iterations):
                improved = False
                for var_name in var_names:
                    current = refined_preds[i][var_name]
                    current_conf = current["confidence"]
                    current_tag = current["predicted_tag"]
                    if current_conf >= self.thinking_budget:
                        continue
                    relaxed_entity = max(0.1, entity_threshold - iteration * self.threshold_decay)
                    relaxed_abstract = max(0.1, abstract_threshold - iteration * self.threshold_decay)
                    thr = relaxed_abstract if var_name in {"목적", "조건", "결과"} else relaxed_entity
                    neural_conf = current.get("neural_confidence", 0.0)
                    if neural_conf >= thr and current_tag == 0:
                        new_conf = min(neural_conf * 0.9, self.thinking_budget + 0.1)
                        refined_preds[i][var_name]["predicted_tag"] = 1
                        refined_preds[i][var_name]["confidence"] = new_conf
                        refined_preds[i][var_name]["source"] = "test_time_refined"
                        refined_preds[i][var_name]["neural_tag"] = 1
                        improved = True
                    elif current.get("rule_value") is not None and current_conf < self.thinking_budget:
                        kb_value, kb_conf, kb_found = _kb_lookup(
                            model,
                            text_i,
                            lang_i,
                            var_name,
                            kb_conf_thresh=max(
                                0.1, model.config.kb_conf_thresh - iteration * self.threshold_decay
                            ),
                        )
                        if kb_found and kb_conf > current_conf:
                            refined_preds[i][var_name]["predicted_tag"] = 1
                            refined_preds[i][var_name]["confidence"] = kb_conf
                            refined_preds[i][var_name]["source"] = "test_time_kb_refined"
                            improved = True
                if not improved:
                    break
        return refined_preds
