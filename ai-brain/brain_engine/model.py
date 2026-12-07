"""
모델 구성 및 하이브리드 규칙-신경망 모델 모듈.

HybridConfig: 모델 설정 데이터 클래스.
HybridRuleNeuralModel: 메인 하이브리드 규칙+신경망 모델.

모든 뇌 상태는 BrainState를 통해 중앙 집중 관리된다.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Optional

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
from brain_engine.config_loader import ConfigLoader
from brain_engine.encoder import NeuralEncoder
from brain_engine.extractor import NeuralRuleGeneralizer, RuleBasedExtractor, TernaryLinear
from brain_engine.curiosity import CuriosityEngine
from brain_engine.idle_trainer import IdleTrainer, attach_idle_trainer
from brain_engine.kb_manager import KnowledgeBaseManager
from brain_engine.state import BrainState
from brain_engine.static_verifier import StaticVerificationLayer


@dataclass
class HybridConfig:
    """하이브리드 모델 구성 설정.

    설정 파일(brain_config.json)의 값을 기본값으로 사용한다.
    명시적으로 전달된 인자가 설정 파일 값보다 우선한다.
    """

    def __init__(
        self,
        config_loader: ConfigLoader,
        vocab_size: Optional[int] = None,
        d_model: Optional[int] = None,
        n_heads: Optional[int] = None,
        n_layers: Optional[int] = None,
        d_ff: Optional[int] = None,
        max_len: Optional[int] = None,
        dropout: Optional[float] = None,
        num_vars: Optional[int] = None,
        variable_names: Optional[list[str]] = None,
        bio_classes: Optional[int] = None,
        bio_loss_weight: Optional[float] = None,
        confidence_head_weight: Optional[float] = None,
        cross_calibration_weight: Optional[float] = None,
        checkpoint_version: Optional[str] = None,
        rule_conf_thresh: Optional[float] = None,
        entity_threshold: Optional[float] = None,
        abstract_threshold: Optional[float] = None,
        kb_conf_thresh: Optional[float] = None,
        similarity_threshold: Optional[float] = None,
        centroid_sim_threshold: Optional[float] = None,
        use_compact_index: Optional[bool] = None,
        nli_classes: Optional[int] = None,
        low_rank_factorization: Optional[bool] = None,
        ffn_rank: Optional[int] = None,
    ) -> None:
        if config_loader is None:
            raise ValueError(
                "HybridConfig requires a config_loader instance. "
                "Pass config_loader=ConfigLoader(...)."
            )
        self._config_loader = config_loader

        def _get(section: str, key: str, default: Any) -> Any:
            return self._config_loader.get(section, key, default)

        self.vocab_size = vocab_size if vocab_size is not None else _get("model", "vocab_size", 3000)
        self.d_model = d_model if d_model is not None else _get("model", "d_model", 64)
        self.n_heads = n_heads if n_heads is not None else _get("model", "n_heads", 4)
        self.n_layers = n_layers if n_layers is not None else _get("model", "n_layers", 2)
        self.d_ff = d_ff if d_ff is not None else _get("model", "d_ff", 256)
        self.max_len = max_len if max_len is not None else _get("model", "max_len", 128)
        self.dropout = dropout if dropout is not None else _get("model", "dropout", 0.1)
        self.num_vars = num_vars if num_vars is not None else _get("model", "num_vars", 7)
        self.variable_names = (
            variable_names
            if variable_names is not None
            else _get("model", "variable_names", ["시간", "장소", "행위자", "목적", "수단", "조건", "결과"])
        )
        self.bio_classes = bio_classes if bio_classes is not None else _get("model", "bio_classes", 3)
        self.bio_loss_weight = bio_loss_weight if bio_loss_weight is not None else _get("model", "bio_loss_weight", 0.5)
        self.confidence_head_weight = confidence_head_weight if confidence_head_weight is not None else _get("model", "confidence_head_weight", 0.3)
        self.cross_calibration_weight = cross_calibration_weight if cross_calibration_weight is not None else _get("model", "cross_calibration_weight", 0.3)
        self.checkpoint_version = checkpoint_version if checkpoint_version is not None else _get("model", "checkpoint_version", "1.0.0")
        self.rule_conf_thresh = rule_conf_thresh if rule_conf_thresh is not None else _get("model", "rule_conf_thresh", 0.45)
        self.entity_threshold = entity_threshold if entity_threshold is not None else _get("model", "entity_threshold", 0.5)
        self.abstract_threshold = abstract_threshold if abstract_threshold is not None else _get("model", "abstract_threshold", 0.5)
        self.kb_conf_thresh = kb_conf_thresh if kb_conf_thresh is not None else _get("model", "kb_conf_thresh", 0.3)
        self.similarity_threshold = similarity_threshold if similarity_threshold is not None else _get("model", "similarity_threshold", 0.75)
        self.centroid_sim_threshold = centroid_sim_threshold if centroid_sim_threshold is not None else _get("model", "centroid_sim_threshold", 0.3)
        self.use_compact_index = use_compact_index if use_compact_index is not None else _get("model", "use_compact_index", False)
        self.nli_classes = nli_classes if nli_classes is not None else _get("model", "nli_classes", 3)
        self.low_rank_factorization = low_rank_factorization if low_rank_factorization is not None else _get("model", "low_rank_factorization", False)
        self.ffn_rank = ffn_rank if ffn_rank is not None else _get("model", "ffn_rank", None)


from brain_engine.efficient_layers import (
    LowRankLinear,
    EfficientFeedForward,
    distill_loss,
)


class HybridRuleNeuralModel(nn.Module):
    """규칙 기반 + 신경망 하이브리드 모델.

    규칙 기반 추출기(명시적 변수)와 신경망 모델(추상적 변수)을 결합하여,
    다국어 엔티티 추출을 수행한다.

    모든 뇌 상태는 self.brain_state (BrainState)를 통해 중앙 집중 관리된다.
    모듈 간 상태 분산, 싱글톤 남용, 순환 import 문제를 근본적으로 해결한다.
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
        config_loader: Optional[ConfigLoader] = None,
        nli_head: Optional[nn.Module] = None,
        qa_span_head: Optional[nn.Module] = None,
        nli_calibrator: Optional[RuleConfidenceCalibrator] = None,
    ) -> None:
        if config_loader is None:
            raise ValueError(
                "HybridRuleNeuralModel requires a config_loader instance. "
                "Pass config_loader=ConfigLoader(...)."
            )
        super().__init__()
        self.config = config
        self.config_loader = config_loader

        # ---- 통합 상태 관리 (BrainState) ----
        self.brain_state = BrainState()

        # ---- 모듈 인스턴스 (BrainState + ConfigLoader 주입) ----
        self.rule_extractor = (
            rule_extractor
            if rule_extractor is not None
            else RuleBasedExtractor(config_loader=self.config_loader)
        )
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
                config_loader=self.config_loader,
            )
        )
        self.brain_state.generalizer_similarity_threshold = config.similarity_threshold

        self.var_names = config.variable_names if config.variable_names is not None else [
            "시간", "장소", "행위자", "목적", "수단", "조건", "결과",
        ]
        if len(self.var_names) != config.num_vars:
            raise ValueError(
                f"variable_names 길이({len(self.var_names)})가 "
                f"num_vars({config.num_vars})와 일치하지 않음"
            )

        # BrainState 일반화기 패턴 초기화 (var_names 기준)
        self.brain_state.generalizer_patterns = {vn: [] for vn in self.var_names}
        self.brain_state.generalizer_centroids = {vn: [] for vn in self.var_names}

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
        # NLI 분류 헤드 (entailment / contradiction / neutral)
        self.nli_labels = ["entailment", "contradiction", "neutral"]
        self.nli_head = (
            nli_head
            if nli_head is not None
            else nn.Sequential(
                nn.Linear(config.d_model, config.d_model // 2),
                nn.ReLU(),
                nn.Dropout(config.dropout),
                nn.Linear(config.d_model // 2, config.nli_classes),
            )
        )
        # QA span 추출 헤드 (인코더 시퀀스 출력 각 위치의 start/end 로짓)
        self.qa_span_head = (
            qa_span_head if qa_span_head is not None else nn.Linear(config.d_model, 2)
        )
        # 한국어 감성 분석 이진 분류 헤드 (긍정/부정) — NSMC 사전 학습용
        self.sentiment_head = nn.Linear(config.d_model, 2)
        # NLI 출력 신뢰도 플랫 스케일링 보정기
        self.nli_calibrator = (
            nli_calibrator
            if nli_calibrator is not None
            else RuleConfidenceCalibrator(method="platt")
        )
        # 정적 분석 검증 레이어 (OpenCodeReview 하이브리드 패턴)
        self.static_verifier = StaticVerificationLayer(
            enabled=True,
            config_loader=self.config_loader,
        )
        # BrainState에 검증기 상태 동기화
        self.brain_state.verifier_var_format_patterns = dict(
            self.static_verifier._var_format_patterns
        )

        # 유휴 시간 배경 훈련 관리자 (BrainState + ConfigLoader 주입)
        self.idle_trainer: Optional[IdleTrainer] = None

        # 인지 사이클 엔진 (BrainState 주입)
        self.cognitive_cycle_engine: Optional[CognitiveCycleEngine] = None

        # 호기심 엔진 (BrainState + ConfigLoader 주입)
        self.curiosity_engine = CuriosityEngine(
            brain_state=self.brain_state,
            config_loader=self.config_loader,
            curiosity_threshold=config.similarity_threshold,
        )

        # 사회적 상호작용 관리자 (BrainState + ConfigLoader 주입)
        from brain_engine.social import SocialInteractionManager

        self.social_manager = SocialInteractionManager(
            brain_state=self.brain_state,
            config_loader=self.config_loader,
        )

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
        """비텐서 상태를 직렬화 가능한 딕셔너리로 반환.

        BrainState.snapshot()을 통해 모든 모듈의 상태를 한 번에 캡처한다.
        """
        return {
            "brain_state": self.brain_state.snapshot(),
            "nli_calibrator": self.nli_calibrator.get_state(),
        }

    def load_extra_state(self, extra_state: dict) -> None:
        """직렬화된 비텐서 상태를 모델에 복원."""
        brain_state_data = extra_state.get("brain_state")
        if brain_state_data is not None:
            self.brain_state.restore(brain_state_data)

        nli_calibrator_state = extra_state.get("nli_calibrator")
        if nli_calibrator_state is not None:
            self.nli_calibrator.load_state(nli_calibrator_state)

            # 복원 후 모듈과 BrainState 동기화
            self.static_verifier._var_format_patterns = dict(
                self.brain_state.verifier_var_format_patterns
            )
            if self.rule_generalizer is not None:
                self.rule_generalizer.patterns = {
                    k: [
                        {
                            "value": p.value,
                            "embedding": torch.tensor(p.embedding, dtype=torch.float32),
                            "confidence": p.confidence,
                            "count": p.count,
                            "source_text": p.source_text,
                            "lang": p.lang,
                        }
                        for p in v
                    ]
                    for k, v in self.brain_state.generalizer_patterns.items()
                }
                self.rule_generalizer.centroids = {
                    k: torch.tensor(v, dtype=torch.float32)
                    for k, v in self.brain_state.generalizer_centroids.items()
                }
                self.rule_generalizer.similarity_threshold = (
                    self.brain_state.generalizer_similarity_threshold
                )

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
            self.brain_state,
            self,
            idle_threshold_seconds=idle_threshold_seconds,
            config_loader=self.config_loader,
        )
        # 추출기에도 idle_trainer 연결 (직접 호출 시 활동 기록용)
        self.rule_extractor.idle_trainer = self.idle_trainer
        return self.idle_trainer

    def stop_idle_trainer(self) -> None:
        """유휴 시간 배경 훈련을 중지한다.

        중지 시 BrainState에서 기분 상태의 휴식 효과를 반영한다.
        """
        if self.idle_trainer is not None:
            # 유휴 기간 동안의 휴식 효과 반영
            idle_duration = self.idle_trainer.idle_detector.get_idle_duration()
            current = self.brain_state.mood
            self.brain_state.update_mood(
                fatigue=max(0.0, current.fatigue - min(0.15, idle_duration / 600.0)),
                stability=min(1.0, current.stability + min(0.1, min(0.15, idle_duration / 600.0) * 0.8)),
                focus=min(1.0, current.focus + min(0.05, min(0.15, idle_duration / 600.0) * 0.5)),
            )
            self.idle_trainer.stop()
            self.idle_trainer = None

    def init_cognitive_cycle_engine(self, lang: str = "ko") -> CognitiveCycleEngine:
        """인지 사이클 엔진을 초기화하고 모델에 연결합니다.

        Args:
            lang: 기본 언어 코드

        Returns:
            생성된 CognitiveCycleEngine 인스턴스
        """
        self.cognitive_cycle_engine = create_cognitive_cycle_engine(
            self, lang=lang, brain_state=self.brain_state,
            config_loader=self.config_loader,
        )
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

        # 기분 상태 기반 추론 보너스
        current_mood = self.brain_state.mood
        inference_bonus = 1.0 + 0.3 * (current_mood.focus - 0.5) - 0.4 * (
            current_mood.fatigue - 0.3
        )
        inference_bonus = max(0.5, min(1.5, inference_bonus))

        # 언어 학습 공방 활동 기록 (유휴 시간 배경 훈련용)
        if self.idle_trainer is not None:
            self.idle_trainer.record_activity()

        result = self.cognitive_cycle_engine.run_cycle(
            problem_text, lang=lang or self.cognitive_cycle_engine.lang
        )

        # 기분 상태 업데이트 (추론 결과 반영)
        reasoning_steps = len(result.stages)
        if result.success and result.final_confidence > 0.5:
            self._update_mood_on_success(result.final_confidence, reasoning_steps)
        else:
            self._update_mood_on_failure("low_confidence_or_failure")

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

        # 사회적 상호작용: 인지 사이클 결과를 지식 공유
        if self.social_manager is not None and result.stages:
            final_stage = result.stages[-1]
            final_result = final_stage.metadata.get("final_result", "")
            if final_result and final_result != "분석 결과 불충분":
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

        # 기분 상태를 결과 메타데이터에 추가
        if result.stages:
            result.stages[-1].metadata["mood_state"] = {
                "focus": round(current_mood.focus, 3),
                "fatigue": round(current_mood.fatigue, 3),
                "curiosity": round(current_mood.curiosity, 3),
                "stability": round(current_mood.stability, 3),
                "overall_health": round(
                    0.35 * current_mood.focus
                    + 0.25 * current_mood.stability
                    + 0.25 * (1.0 - current_mood.fatigue)
                    + 0.15 * current_mood.curiosity,
                    3,
                ),
            }
            result.stages[-1].metadata["inference_bonus"] = inference_bonus

        return result

    def _update_mood_on_success(self, confidence: float, reasoning_steps: int) -> None:
        """추론 성공 시 기분 상태 업데이트."""
        current = self.brain_state.mood
        self.brain_state.update_mood(
            focus=min(1.0, current.focus + 0.05 * confidence),
            fatigue=min(1.0, current.fatigue + 0.02 * reasoning_steps / 8.0),
            curiosity=min(1.0, current.curiosity + 0.02),
            stability=min(1.0, current.stability + 0.01),
        )

    def _update_mood_on_failure(self, error_type: str) -> None:
        """추론 실패 시 기분 상태 업데이트."""
        current = self.brain_state.mood
        self.brain_state.update_mood(
            focus=max(0.0, current.focus - 0.08),
            fatigue=min(1.0, current.fatigue + 0.05),
            curiosity=max(0.0, current.curiosity - 0.02),
            stability=max(0.0, current.stability - 0.03),
        )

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
        nli_logits = self.nli_head(pooled)  # (batch, nli_classes)
        qa_span_logits = self.qa_span_head(seq_output)  # (batch, seq_len, 2)
        sentiment_logits = self.sentiment_head(pooled)  # (batch, 2)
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
            "pooled": pooled,  # 인코더 풀링 출력 (멀티태스크 회귀 헤드 등에서 활용)
            "nli_logits": nli_logits,
            "qa_span_logits": qa_span_logits,
            "sentiment_logits": sentiment_logits,
            "rule_predictions": rule_predictions,
        }

    # ------------------------------------------------------------------
    # NLI 신뢰도 보정 (Platt Scaling)
    # ------------------------------------------------------------------

    def fit_nli_calibrator(self, raw_confidences: list[float], accuracies: list[float]) -> None:
        """NLI 예측 신뢰도를 실제 정확도에 맞춰 플랫 스케일링으로 보정한다.

        Args:
            raw_confidences: 신경망 NLI 헤드의 최대 소프트맥스 신뢰도 리스트
            accuracies: 각 예측의 정확도 (0.0 또는 1.0)
        """
        self.nli_calibrator.fit(raw_confidences, accuracies)

    def calibrate_nli_confidence(self, raw_confidence: float) -> float:
        """플랫 스케일링으로 보정된 NLI 신뢰도를 반환한다. 미학습 시 원본 값을 반환한다."""
        return self.nli_calibrator.calibrate(float(raw_confidence))

    # ------------------------------------------------------------------
    # 지식 증류 (Knowledge Distillation) 지원
    # ------------------------------------------------------------------

    @classmethod
    def create_student_model(
        cls,
        config_loader: ConfigLoader,
        teacher_config: Optional[HybridConfig] = None,
    ) -> "HybridRuleNeuralModel":
        """
        지식 증류용 학생 모델을 생성한다.

        교사 모델보다 작게 설정하여 파라미터 수를 줄이고,
        저랭크 분해 FFN을 적용해 CPU-only 학습에 최적화한다.

        Args:
            config_loader: 설정 로더
            teacher_config: 교사 모델 설정 (None이면 기본 교사 설정 사용)

        Returns:
            학생 모델 인스턴스
        """
        if teacher_config is None:
            # 교사 모델: 더 큰 설정 (vocab_size는 config_loader 값 사용)
            teacher_config = HybridConfig(
                config_loader=config_loader,
                d_model=192,
                n_heads=6,
                n_layers=6,
                d_ff=384,
                max_len=256,
                dropout=0.1,
                low_rank_factorization=False,
                ffn_rank=None,
            )

        # 학생 모델: 더 작은 설정 + 저랭크 분해
        # vocab_size는 config_loader 값(예: 8000)을 그대로 사용
        student_config = HybridConfig(
            config_loader=config_loader,
            d_model=128,
            n_heads=4,
            n_layers=4,
            d_ff=256,
            max_len=256,
            dropout=0.1,
            low_rank_factorization=True,
            ffn_rank=64,  # d_model // 2
        )

        return cls(config=student_config, config_loader=config_loader)

    def get_param_count(self) -> dict:
        """모델 파라미터 수를 반환한다."""
        total = sum(p.numel() for p in self.parameters())
        trainable = sum(p.numel() for p in self.parameters() if p.requires_grad)
        return {
            "total": total,
            "trainable": trainable,
            "frozen": total - trainable,
        }

    def distill_from_teacher(
        self,
        teacher_model: "HybridRuleNeuralModel",
        texts: list[str],
        labels: list[int],
        temperature: float = 2.0,
        alpha: float = 0.5,
        epochs: int = 3,
        lr: float = 3e-4,
        batch_size: int = 8,
        device: str = "cpu",
    ) -> dict:
        """
        교사 모델로부터 지식 증류를 수행한다.

        교사 모델의 소프트맥스 출력을 학생 모델이 모방하도록 학습하며,
        실제 라벨에 대한 태스크 손실도 함께 사용한다.

        Args:
            teacher_model: 교사 모델 (평가 모드)
            texts: 학습용 텍스트 리스트
            labels: NLI 라벨 리스트 (0=entailment, 1=contradiction, 2=neutral)
            temperature: 증류 온도
            alpha: 태스크 손실 가중치
            epochs: 학습 에포크 수
            lr: 학습률
            batch_size: 배치 크기
            device: 학습 장치

        Returns:
            학습 히스토리 딕셔너리
        """
        import time

        self.to(device)
        teacher_model.to(device)
        teacher_model.eval()
        self.train()

        # 인코더 + nli_head만 학습
        trainable = list(self.encoder.parameters()) + list(self.nli_head.parameters())
        optimizer = torch.optim.Adam(trainable, lr=lr)
        criterion = torch.nn.CrossEntropyLoss()

        # 간단한 데이터셋 (문자 기반 토크나이저)
        vocab_size = self.config.vocab_size
        max_len = self.config.max_len

        def _tokenize(text: str) -> list[int]:
            ids = []
            for ch in text:
                code = ord(ch)
                if 0xAC00 <= code <= 0xD7AF:
                    token_id = (code - 0xAC00) % vocab_size
                elif 0x4E00 <= code <= 0x9FFF:
                    token_id = (code - 0x4E00 + 10000) % vocab_size
                elif 0x3040 <= code <= 0x30FF:
                    token_id = (code - 0x3040 + 20000) % vocab_size
                elif code < 128:
                    token_id = code % vocab_size
                else:
                    token_id = 0
                ids.append(token_id)
            return ids or [0]

        def _pad_ids(ids: list[int]) -> tuple[torch.Tensor, torch.Tensor]:
            if len(ids) > max_len:
                ids = ids[:max_len]
            mask = [1] * len(ids)
            pad = max_len - len(ids)
            ids = ids + [0] * pad
            mask = mask + [0] * pad
            return torch.tensor([ids], dtype=torch.long), torch.tensor(
                [mask], dtype=torch.long
            )

        history = {
            "train_loss": [],
            "train_task_loss": [],
            "train_kd_loss": [],
            "train_acc": [],
        }

        n_samples = len(texts)
        n_batches = max(1, n_samples // batch_size)

        for epoch in range(epochs):
            epoch_loss = 0.0
            epoch_task_loss = 0.0
            epoch_kd_loss = 0.0
            correct = 0
            total = 0

            indices = list(range(n_samples))
            import random

            random.shuffle(indices)

            for b in range(n_batches):
                batch_idx = indices[b * batch_size : (b + 1) * batch_size]
                if not batch_idx:
                    continue

                optimizer.zero_grad()

                batch_task_loss = 0.0
                batch_kd_loss = 0.0
                batch_correct = 0
                batch_total = 0

                for idx in batch_idx:
                    input_ids, mask = _pad_ids(_tokenize(texts[idx]))
                    input_ids = input_ids.to(device)
                    mask = mask.to(device)
                    label = torch.tensor([labels[idx]], dtype=torch.long).to(device)

                    with torch.set_grad_enabled(True):
                        # 학생 모델 순전파
                        student_output = self(input_ids, mask)
                        student_logits = student_output["nli_logits"]

                        # 교사 모델 순전파 (그래디언트 없음)
                        with torch.no_grad():
                            teacher_output = teacher_model(input_ids, mask)
                            teacher_logits = teacher_output["nli_logits"]

                        # 태스크 손실 (실제 라벨)
                        task_loss = criterion(student_logits, label)

                        # 증류 손실 (교사 출력 모방)
                        kd_loss = distill_loss(
                            student_logits, teacher_logits,
                            temperature=temperature, alpha=alpha,
                        )

                        # 결합 손실: task_loss * alpha + kd_loss * (1-alpha)
                        # distill_loss already returns kd_loss * (1-alpha)
                        # So we need: task_loss * alpha + kd_loss
                        combined_loss = task_loss * alpha + kd_loss

                        combined_loss.backward()

                    batch_task_loss += task_loss.item()
                    batch_kd_loss += kd_loss.item()

                    preds = student_logits.argmax(dim=1)
                    batch_correct += (preds == label).sum().item()
                    batch_total += label.size(0)

                optimizer.step()

                epoch_loss += batch_task_loss + batch_kd_loss
                epoch_task_loss += batch_task_loss
                epoch_kd_loss += batch_kd_loss
                correct += batch_correct
                total += batch_total

            n_batches_actual = max(1, n_batches)
            history["train_loss"].append(round(epoch_loss / n_batches_actual, 4))
            history["train_task_loss"].append(round(epoch_task_loss / n_batches_actual, 4))
            history["train_kd_loss"].append(round(epoch_kd_loss / n_batches_actual, 4))
            history["train_acc"].append(round(correct / max(total, 1), 4))

            print(
                f"Distill Epoch {epoch+1}/{epochs}: "
                f"loss={history['train_loss'][-1]:.4f}, "
                f"task_loss={history['train_task_loss'][-1]:.4f}, "
                f"kd_loss={history['train_kd_loss'][-1]:.4f}, "
                f"acc={history['train_acc'][-1]:.4f}"
            )

        self.eval()
        return history