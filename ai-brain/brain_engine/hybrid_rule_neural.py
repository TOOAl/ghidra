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
- brain_engine.idle_trainer: IdleTrainer, IdleDetector, BackgroundPatternTrainer, IdleTrainerConfig, attach_idle_trainer
- brain_engine.kb_manager: KnowledgeBaseManager
- brain_engine.model: HybridConfig, HybridRuleNeuralModel
- brain_engine.predict: PredictionAggregator, hybrid_predict, TestTimeReasoner
- brain_engine.curiosity: CuriosityEngine
- brain_engine.social: SocialInteractionManager
- brain_engine.state: BrainState
- brain_engine.static_verifier: StaticVerificationLayer, verify_extraction, get_verification_report

상태 관리:
  - 모든 뇌 상태는 BrainState를 통해 중앙 집중 관리된다.
  - CuriosityEngine, SocialInteractionManager는 인스턴스 기반이며,
    BrainState를 주입받아 사용한다. (전역 싱글톤 제거)
  - BrainAPI는 brain_engine.brain_api에서 직접 임포트할 수 있다.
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
from brain_engine.curiosity import CuriosityEngine
from brain_engine.persistence import BrainPersistence, load_brain, save_brain
from brain_engine.state import BrainState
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
from brain_engine.social import SocialInteractionManager

# mood_state는 하위 호환성을 위해 유지 (모델 내부에서는 BrainState.mood 사용)
from brain_engine.mood_state import MoodDynamics, MoodState  # noqa: F401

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
    # cognitive_cycle
    "CognitiveCycleEngine",
    "CycleResult",
    "StageResult",
    "MetacognitionModule",
    "create_cognitive_cycle_engine",
    # idle_trainer
    "IdleTrainer",
    "IdleDetector",
    "BackgroundPatternTrainer",
    "IdleTrainerConfig",
    "LongTermMemoryConsolidator",
    "attach_idle_trainer",
    # curiosity
    "CuriosityEngine",
    # persistence
    "BrainPersistence",
    "load_brain",
    "save_brain",
    # state
    "BrainState",
    # social
    "SocialInteractionManager",
    # mood_state (하위 호환성)
    "MoodState",
    "MoodDynamics",
    # static_verifier
    "StaticVerificationLayer",
    "verify_extraction",
    "get_verification_report",
    # io_utils
    "save_model_safetensors",
    "load_model_safetensors",
    "load_model",
    "migrate_checkpoint",
    "find_optimal_weights",
    # kb_manager
    "KnowledgeBaseManager",
    # label
    "BIOLabelGenerator",
    # data_utils
    "compute_hybrid_loss",
    "items_to_tensors_hybrid",
    "load_items_all",
    "stratified_split",
    # model
    "HybridConfig",
    "HybridRuleNeuralModel",
    # predict
    "PredictionAggregator",
    "TestTimeReasoner",
    "hybrid_predict",
    # main
    "main",
]

# 편의 함수: BrainAPI는 순환 import를 피하기 위해 직접 임포트 사용
# from brain_engine.brain_api import BrainAPI, BrainAPIResult
# 사용 시: from brain_engine.brain_api import BrainAPI