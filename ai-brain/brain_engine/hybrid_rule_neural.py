"""
규칙 기반 + 신경망 하이브리드 모델 (Hybrid Rule-Neural Model)
순수 Python 구현, 외부 사전 학습 모델 미사용.

이 모듈은 brain_engine 하위 모듈들을 재-export하여 하위 호환성을 유지한다.

구성 모듈:
- brain_engine.calibration: RuleConfidenceCalibrator, RLVRCalibrator
- brain_engine.attention: LNSAttention, TransformerBlock
- brain_engine.cognitive_cycle: CognitiveCycleEngine, CycleResult, StageResult, create_cognitive_cycle_engine
- brain_engine.encoder: NeuralEncoder
- brain_engine.extractor: RuleBasedExtractor, NeuralRuleGeneralizer, TernaryLinear
- brain_engine.kb_manager: KnowledgeBaseManager
- brain_engine.model: HybridConfig, HybridRuleNeuralModel
- brain_engine.predict: PredictionAggregator, hybrid_predict, TestTimeReasoner
- brain_engine.io_utils: save_model_safetensors, load_model_safetensors, load_model, migrate_checkpoint, find_optimal_weights
- brain_engine.data_utils: stratified_split, load_items_all, compute_hybrid_loss, items_to_tensors_hybrid
- brain_engine.label: BIOLabelGenerator
- brain_engine.main: main
- brain_engine.idle_trainer: IdleTrainer, IdleDetector, BackgroundPatternTrainer, IdleTrainerConfig, attach_idle_trainer
- brain_engine.static_verifier: StaticVerificationLayer, verify_extraction, get_verification_report
"""

from __future__ import annotations

# 재-export: 하위 호환성을 위해 모든 공인 인터페이스를 유지
from brain_engine.attention import LNSAttention, TransformerBlock
from brain_engine.calibration import RLVRCalibrator, RuleConfidenceCalibrator
from brain_engine.data_utils import (
    compute_hybrid_loss,
    items_to_tensors_hybrid,
    load_items_all,
    stratified_split,
)
from brain_engine.encoder import NeuralEncoder
from brain_engine.extractor import (
    NeuralRuleGeneralizer,
    RuleBasedExtractor,
    TernaryLinear,
)
from brain_engine.cognitive_cycle import (
    CognitiveCycleEngine,
    CycleResult,
    MetacognitionModule,
    StageResult,
    create_cognitive_cycle_engine,
)
from brain_engine.idle_trainer import (
    BackgroundPatternTrainer,
    IdleDetector,
    IdleTrainer,
    IdleTrainerConfig,
    LongTermMemoryConsolidator,
    attach_idle_trainer,
)
from brain_engine.brain_api import BrainAPI, BrainAPIResult
from brain_engine.curiosity import CuriosityEngine, get_global_curiosity_engine
from brain_engine.mood_state import MoodDynamics, MoodState
from brain_engine.social import SocialInteractionManager, get_global_social_manager
from brain_engine.io_utils import (
    find_optimal_weights,
    load_model,
    load_model_safetensors,
    migrate_checkpoint,
    save_model_safetensors,
)
from brain_engine.kb_manager import KnowledgeBaseManager
from brain_engine.label import BIOLabelGenerator
from brain_engine.static_verifier import (
    StaticVerificationLayer,
    get_verification_report,
    verify_extraction,
)
from brain_engine.main import main
from brain_engine.model import HybridConfig, HybridRuleNeuralModel
from brain_engine.predict import PredictionAggregator, TestTimeReasoner, hybrid_predict

__all__ = [
    # calibration
    "RuleConfidenceCalibrator",
    "RLVRCalibrator",
    # attention
    "LNSAttention",
    "TransformerBlock",
    # encoder
    "NeuralEncoder",
    # extractor
    "RuleBasedExtractor",
    "NeuralRuleGeneralizer",
    "TernaryLinear",
    # kb_manager
    "KnowledgeBaseManager",
    # model
    "HybridConfig",
    "HybridRuleNeuralModel",
    # predict
    "PredictionAggregator",
    "TestTimeReasoner",
    "hybrid_predict",
    # io_utils
    "save_model_safetensors",
    "load_model_safetensors",
    "load_model",
    "migrate_checkpoint",
    "find_optimal_weights",
    # data_utils
    "stratified_split",
    "load_items_all",
    "compute_hybrid_loss",
    "items_to_tensors_hybrid",
    # label
    "BIOLabelGenerator",
    # main
    "main",
    # idle_trainer
    "IdleTrainer",
    "IdleDetector",
    "BackgroundPatternTrainer",
    "IdleTrainerConfig",
    "attach_idle_trainer",
    # static_verifier
    "StaticVerificationLayer",
    "verify_extraction",
    "get_verification_report",
    # cognitive_cycle
    "CognitiveCycleEngine",
    "CycleResult",
    "StageResult",
    "create_cognitive_cycle_engine",
    "MetacognitionModule",
    # mood_state
    "MoodState",
    "MoodDynamics",
    # idle_trainer (extra)
    "LongTermMemoryConsolidator",
    # brain_api
    "BrainAPI",
    "BrainAPIResult",
    # curiosity
    "CuriosityEngine",
    "get_global_curiosity_engine",
    # social
    "SocialInteractionManager",
    "get_global_social_manager",
]
