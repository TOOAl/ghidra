"""모델 구성 및 하이브리드 규칙-신경망 모델 모듈.

HybridConfig: 모델 설정 데이터 클래스.
HybridRuleNeuralModel: 메인 하이브리드 규칙+신경망 모델.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

import torch
import torch.nn as nn

from brain_engine.attention import TransformerBlock
from brain_engine.calibration import RuleConfidenceCalibrator, RLVRCalibrator
from brain_engine.cognitive_cycle import (
    CognitiveCycleEngine,
    CycleResult,
    StageResult,
    create_cognitive_cycle_engine,
)
from brain_engine.encoder import NeuralEncoder
from brain_engine.extractor import NeuralRuleGeneralizer, RuleBasedExtractor, TernaryLinear
from brain_engine.curiosity import CuriosityEngine, get_global_curiosity_engine
from brain_engine.idle_trainer import IdleTrainer, attach_idle_trainer
from brain_engine.kb_manager import KnowledgeBaseManager
from brain_engine.mood_state import MoodState, MoodDynamics
from brain_engine.social import SocialInteractionManager, get_global_social_manager
from brain_engine.static_verifier import StaticVerificationLayer


@dataclass
class HybridConfig:
    """하이브리드 모델 구성 설정."""

    vocab_size: int = 3000
    d_model: int = 64
    n_heads: int = 4
    n_layers: int = 2
    d_ff: int = 256
    max_len: int = 128
    dropout: float = 0.1
    num_vars: int = 7
    variable_names: Optional[list[str]] = None
    bio_classes: int = 3
    bio_loss_weight: float = 0.5
    confidence_head_weight: float = 0.3
    cross_calibration_weight: float = 0.3
    checkpoint_version: str = "1.0.0"
    # 임계값 설정 (매직 넘버 제거)
    rule_conf_thresh: float = 0.45
    entity_threshold: float = 0.5
    abstract_threshold: float = 0.5
    kb_conf_thresh: float = 0.3
    similarity_threshold: float = 0.75
    centroid_sim_threshold: float = 0.3
    # CompactKnowledgeIndex 사용 여부
    use_compact_index: bool = False


class HybridRuleNeuralModel(nn.Module):
    """규칙 기반 + 신경망 하이브리드 모델.

    규칙 기반 추출기(명시적 변수)와 신경망 모델(추상적 변수)을 결합하여,
    다국어 엔티티 추출을 수행한다.
    """

    def __init__(
        self,
        config: HybridConfig,
        rule_extractor: Optional[RuleBasedExtractor] = None,
        encoder: Optional[NeuralEncoder] = None,
        var_layers: Optional[nn.ModuleList] = None,
        exist_heads: Optional[nn.ModuleList] = None,
        confidence_head: Optional[nn.Sequential] = None,
        rule_calibrator: Optional[RuleConfidenceCalibrator] = None,
        exist_calibrator: Optional[RuleConfidenceCalibrator] = None,
        rlvr_calibrator: Optional[RLVRCalibrator] = None,
        kb_manager: Optional[KnowledgeBaseManager] = None,
        rule_generalizer: Optional["NeuralRuleGeneralizer"] = None,
    ) -> None:
        super().__init__()
        self.config = config
        self.rule_extractor = rule_extractor if rule_extractor is not None else RuleBasedExtractor()
        self.rule_generalizer = (
            rule_generalizer
            if rule_generalizer is not None
            else NeuralRuleGeneralizer(
                encoder=self.encoder if encoder is not None else None,
                tokenizer=None,
                d_model=config.d_model,
                similarity_threshold=config.similarity_threshold,
                centroid_sim_threshold=config.centroid_sim_threshold,
                max_patterns_per_var=200,
                device=None,
            )
        )
        self.var_names = config.variable_names if config.variable_names is not None else [
            "시간", "장소", "행위자", "목적", "수단", "조건", "결과",
        ]
        if len(self.var_names) != config.num_vars:
            raise ValueError(
                f"variable_names 길이({len(self.var_names)})가 "
                f"num_vars({config.num_vars})와 일치하지 않음"
            )
        self.rule_calibrator = (
            rule_calibrator if rule_calibrator is not None else RuleConfidenceCalibrator(method="platt")
        )
        self.exist_calibrator = (
            exist_calibrator if exist_calibrator is not None else RuleConfidenceCalibrator(method="platt")
        )
        self.rlvr_calibrator = rlvr_calibrator if rlvr_calibrator is not None else RLVRCalibrator()
        self.encoder = encoder if encoder is not None else NeuralEncoder(config)
        self.kb_manager = (
            kb_manager
            if kb_manager is not None
            else KnowledgeBaseManager(
                tokenizer=None,
                d_model=config.d_model,
                enable_ternary=True,
                encoder=self.encoder,
                device=None,
                use_compact_index=config.use_compact_index,
            )
        )
        self.var_layers = (
            var_layers
            if var_layers is not None
            else nn.ModuleList([nn.Linear(config.d_model, config.bio_classes) for _ in range(config.num_vars)])
        )
        self.exist_heads = (
            exist_heads
            if exist_heads is not None
            else nn.ModuleList(
                [
                    nn.Sequential(
                        nn.Linear(config.d_model, config.d_model // 2),
                        nn.ReLU(),
                        nn.Dropout(config.dropout),
                        nn.Linear(config.d_model // 2, 2),
                    )
                    for _ in range(config.num_vars)
                ]
            )
        )
        self.confidence_head = (
            confidence_head
            if confidence_head is not None
            else nn.Sequential(
                nn.Linear(config.d_model, config.d_model // 2),
                nn.ReLU(),
                nn.Dropout(config.dropout),
                nn.Linear(config.d_model // 2, 1),
                nn.Sigmoid(),
            )
        )
        # 정적 분석 검증 레이어 (OpenCodeReview 하이브리드 패턴)
        self.static_verifier = StaticVerificationLayer(
            enabled=True,
            min_confidence_threshold=0.3,
            negation_penalty=0.3,
            hypothesis_penalty=0.5,
            format_mismatch_penalty=0.4,
            cross_variable_penalty=0.5,
        )
        # 유휴 시간 배경 훈련 관리자 (언어 학습 공방 접목)
        self.idle_trainer: Optional[IdleTrainer] = None
        # 인지 사이클 엔진 (문제 인식 → 해결 → 모순 → 결과 전체 흐름)
        self.cognitive_cycle_engine: Optional[CognitiveCycleEngine] = None
        # 감정/기분 상태 모델링 (두뇌의 내적 상태)
        self.mood_state = MoodState()
        self.mood_dynamics = MoodDynamics(self.mood_state)
        # 호기심 기반 탐색 엔진 (미지 표현 탐색, 적응형 임계값)
        self.curiosity_engine = CuriosityEngine()
        # 사회적 상호작용 관리자 (에이전트 간 지식 공유, 협업)
        self.social_manager = get_global_social_manager()
        self._init_weights()

    def _init_weights(self) -> None:
        for module in self.modules():
            if isinstance(module, nn.Linear):
                nn.init.xavier_uniform_(module.weight)
                if module.bias is not None:
                    nn.init.zeros_(module.bias)
            elif isinstance(module, nn.Embedding):
                nn.init.normal_(module.weight, mean=0, std=0.02)

    def quantize(self) -> None:
        import torch.ao.quantization as quantization

        quantization.quantize_dynamic(
            self,
            qconfig_spec={nn.Linear},
        )

    def is_quantized(self) -> bool:
        return any(
            isinstance(m, torch.ao.quantization.QuantizedModule) for m in self.modules()
        )

    def get_quantization_info(self) -> dict:
        return {
            "quantized": self.is_quantized(),
            "method": "dynamic_int8",
            "target_modules": ["nn.Linear"],
            "excluded_modules": ["nn.Embedding", "calibrator (plain class)"],
        }

    def get_extra_state(self) -> dict:
        """비텐서 상태(캘리브레이터, 규칙 일반화자, 기분 상태 등)를 직렬화 가능한 딕셔너리로 반환."""
        return {
            "rule_calibrator_state": self.rule_calibrator.get_state(),
            "exist_calibrator_state": self.exist_calibrator.get_state(),
            "rlvr_calibrator_state": self.rlvr_calibrator.get_state(),
            "rule_generalizer_state": self.rule_generalizer.get_state(),
            "mood_state": {
                "focus": self.mood_state.focus,
                "fatigue": self.mood_state.fatigue,
                "curiosity": self.mood_state.curiosity,
                "stability": self.mood_state.stability,
            },
            "curiosity_engine": {
                "curiosity_threshold": self.curiosity_engine.curiosity_threshold,
                "stats": self.curiosity_engine.stats,
            },
        }

    def load_extra_state(self, extra_state: dict) -> None:
        """직렬화된 비텐서 상태를 모델에 복원."""
        rule_cal_state = extra_state.get("rule_calibrator_state")
        if rule_cal_state is not None:
            self.rule_calibrator.load_state(rule_cal_state)
        exist_cal_state = extra_state.get("exist_calibrator_state")
        if exist_cal_state is not None:
            self.exist_calibrator.load_state(exist_cal_state)
        rlvr_cal_state = extra_state.get("rlvr_calibrator_state")
        if rlvr_cal_state is not None:
            self.rlvr_calibrator.load_state(rlvr_cal_state)
        rg_state = extra_state.get("rule_generalizer_state")
        if rg_state is not None:
            self.rule_generalizer.load_state(rg_state)
        mood_state = extra_state.get("mood_state")
        if mood_state is not None:
            self.mood_state.focus = mood_state.get("focus", 0.7)
            self.mood_state.fatigue = mood_state.get("fatigue", 0.3)
            self.mood_state.curiosity = mood_state.get("curiosity", 0.6)
            self.mood_state.stability = mood_state.get("stability", 0.7)

        curiosity_state = extra_state.get("curiosity_engine")
        if curiosity_state is not None and self.curiosity_engine is not None:
            self.curiosity_engine.curiosity_threshold = curiosity_state.get(
                "curiosity_threshold", 0.6
            )
            self.curiosity_engine.stats = curiosity_state.get("stats", self.curiosity_engine.stats)

    def start_idle_trainer(
        self, idle_threshold_seconds: float = 30.0
    ) -> Optional[IdleTrainer]:
        """유휴 시간 배경 훈련을 시작한다.

        Args:
            idle_threshold_seconds: 유휴 상태로 간주할 시간 (초)

        Returns:
            시작된 IdleTrainer 인스턴스 (이미 실행 중이면 None)
        """
        if self.idle_trainer is not None and self.idle_trainer.is_running():
            return None
        self.idle_trainer = attach_idle_trainer(
            self, idle_threshold_seconds=idle_threshold_seconds
        )
        # 추출기에도 idle_trainer 연결 (직접 호출 시 활동 기록용)
        self.rule_extractor.idle_trainer = self.idle_trainer
        return self.idle_trainer

    def stop_idle_trainer(self) -> None:
        """유휴 시간 배경 훈련을 중지한다.

        중지 시 기분 상태에서 휴식 효과를 반영한다.
        """
        if self.idle_trainer is not None:
            # 유휴 기간 동안의 휴식 효과 반영
            idle_duration = self.idle_trainer.idle_detector.get_idle_duration()
            self.mood_dynamics.on_idle_period(idle_duration)
            self.idle_trainer.stop()
            self.idle_trainer = None

    def init_cognitive_cycle_engine(self, lang: str = "ko") -> CognitiveCycleEngine:
        """인지 사이클 엔진을 초기화하고 모델에 연결합니다.

        Args:
            lang: 기본 언어 코드

        Returns:
            생성된 CognitiveCycleEngine 인스턴스
        """
        self.cognitive_cycle_engine = create_cognitive_cycle_engine(self, lang=lang)
        return self.cognitive_cycle_engine

    def run_cognitive_cycle(
        self,
        problem_text: str,
        lang: Optional[str] = None,
    ) -> CycleResult:
        """
        인지 사이클 8단계를 순차적으로 실행합니다.

        두뇌의 인지 사이클:
          문제 인식 → 해결 방법 분석 → 프로세스 설계 → 데이터 수집 →
          분석 → 모순 분석 → 모순 해결 → 결과 분석

        Args:
            problem_text: 분석할 문제 텍스트
            lang: 언어 코드 (None이면 모델 기본 언어 사용)

        Returns:
            CycleResult: 전체 실행 결과 (단계별 결과, 최종 결과, 신뢰도 등)
        """
        if self.cognitive_cycle_engine is None:
            self.init_cognitive_cycle_engine(lang=lang or "ko")

        # 기분 상태 기반 추론 보너스 적용
        inference_bonus = self.mood_dynamics.get_inference_bonus()

        # 언어 학습 공방 활동 기록 (유휴 시간 배경 훈련용)
        if self.idle_trainer is not None:
            self.idle_trainer.record_activity()

        result = self.cognitive_cycle_engine.run_cycle(
            problem_text, lang=lang or self.cognitive_cycle_engine.lang
        )

        # 기분 상태 업데이트 (추론 결과 반영)
        reasoning_steps = len(result.stages)
        if result.success and result.final_confidence > 0.5:
            self.mood_dynamics.on_inference_success(
                confidence=result.final_confidence,
                reasoning_steps=reasoning_steps,
            )
        else:
            self.mood_dynamics.on_inference_failure(
                error_type="low_confidence_or_failure"
            )

        # 기분 상태 정보를 결과 메타데이터에 추가
        if result.stages:
            result.stages[-1].metadata["mood_state"] = self.mood_dynamics.get_summary()
            result.stages[-1].metadata["inference_bonus"] = inference_bonus

        # 호기심 엔진: 낮은 신뢰도 결과를 탐색 버퍼에 추가
        if (
            not result.success
            or result.final_confidence < 0.5
        ) and self.curiosity_engine is not None:
            self.curiosity_engine.add_item(
                text=problem_text,
                lang=lang or "ko",
                curiosity_score=1.0 - result.final_confidence,
                source="cognitive_cycle",
            )

        # 사회적 상호작용: 인지 사이클 결과를 지식 공유 및 협업 세션에 기록
        if self.social_manager is not None and result.stages:
            final_stage = result.stages[-1]
            final_result = final_stage.metadata.get("final_result", "")
            if final_result and final_result != "분석 결과 불충분":
                # 지식 공유: 최종 결과를 다른 에이전트와 공유
                for var_part in final_result.split(";"):
                    var_part = var_part.strip()
                    if "=" in var_part:
                        var_name, var_value = var_part.split("=", 1)
                        self.social_manager.share_knowledge(
                            sender_id="self",
                            var_name=var_name.strip(),
                            value=var_value.strip(),
                            confidence=result.final_confidence,
                            source_text=problem_text,
                            lang=lang or "ko",
                        )

            # 협업 세션에 기여 기록
            collab_session_id = final_stage.metadata.get("collaboration_session_id")
            if collab_session_id:
                self.social_manager.add_collaboration_contribution(
                    session_id=collab_session_id,
                    agent_id="self",
                    contribution_type="cognitive_cycle_result",
                    content=final_result or "",
                    confidence=result.final_confidence,
                )

        return result

    def forward(
        self,
        input_ids: torch.Tensor,
        mask: Optional[torch.Tensor] = None,
        texts: Optional[list[str]] = None,
        langs: Optional[list[str]] = None,
    ) -> dict:
        batch_size = input_ids.size(0)
        device = input_ids.device
        seq_output = self.encoder(input_ids, mask, return_sequence=True)
        pooled = seq_output.mean(dim=1)
        neural_logits = {}
        for i, layer in enumerate(self.var_layers):
            neural_logits[self.var_names[i]] = layer(seq_output)
        exist_logits = {}
        for i, head in enumerate(self.exist_heads):
            exist_logits[self.var_names[i]] = head(pooled)
        confidence = self.confidence_head(pooled)
        rule_predictions = {}
        if texts is not None and langs is not None:
            for i in range(batch_size):
                text = texts[i]
                lang = langs[i] if i < len(langs) else "ko"
                rule_result = self.rule_extractor.extract(text, lang)
                for vn in self.var_names:
                    if vn not in rule_predictions:
                        rule_predictions[vn] = []
                    rule_predictions[vn].append(rule_result[vn])
        return {
            "variable_outputs": neural_logits,
            "exist_logits": exist_logits,
            "confidence": confidence,
            "rule_predictions": rule_predictions,
        }
