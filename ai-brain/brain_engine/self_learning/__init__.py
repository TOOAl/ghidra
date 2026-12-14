#!/usr/bin/env python3
"""
자기발전형 두뇌 학습 시스템 (Self-Learning System)

패키지 내용:
  - memory_system: 다중 시간축 기억 (STM + LTM, BrainCL/Hope 기반)
  - consolidation: 위-수면 기억 통합 (Wake-Sleep, BrainCL 기반)
  - neurogenesis: 개념 세포 신경생성 (SERENA 기반)
  - meta_learner: 메타학습기 (MAML/Reptile/ProtoNet 기반)
  - self_evaluator: 자기평가기 (스스로 성능 측정 및 개선 제안)
  - homeostasis: 교차 홈스타시스 가소성 (흥분-억제 균형, Nature Communications 2025 기반)

연구 기반:
  - BrainCL: Semi-parametric Memory Consolidation (Chinese Academy of Sciences, 2025)
  - SERENA: Self-Regulated Neurogenesis (arXiv:2403.14684, 2025)
  - CH-HNN: Corticohippocampal Hybrid (Nature Communications, 2025)
  - Nested Learning/Hope (Google Research, NeurIPS 2025)
  - Infomorphic Neurons (Göttingen/Max Planck, 2025)
  - MIT ICoN (PNAS, 2026)
  - Cross-homeostatic Plasticity (Nature Communications, 2025)
"""

from brain_engine.self_learning.consolidation import (
    DEFAULT_WAKE_THRESHOLD,
    WakeSleepConsolidator,
    create_consolidator,
)
from brain_engine.self_learning.homeostasis import (
    DEFAULT_ACTIVITY_HISTORY_WINDOW,
    DEFAULT_EI_RATIO_TARGET,
    DEFAULT_EXC_SETPOINT,
    DEFAULT_HOMEOSTASIS_RATE,
    DEFAULT_LEARNING_RATE,
    DEFAULT_SETPOINT_ADAPT_RATE,
    DEFAULT_WEIGHT_BOUND,
    HomeostaticPlasticity,
    SynapticWeight,
    create_homeostatic_plasticity,
)
from brain_engine.self_learning.memory_system import (
    DEFAULT_CONSOLIDATE_INTERVAL,
    DEFAULT_FORGET_THRESHOLD,
    DEFAULT_STM_CAPACITY,
    MemoryItem,
    MultiTimescaleMemory,
    create_memory_system,
)
from brain_engine.self_learning.meta_learner import (
    DEFAULT_ADAPTATION_THRESHOLD,
    DEFAULT_INNER_STEPS,
    DEFAULT_META_LR,
    DEFAULT_QUERY_SIZE,
    DEFAULT_SUPPORT_SIZE,
    MetaLearner,
    TaskExperience,
    create_meta_learner,
)
from brain_engine.self_learning.neurogenesis import (
    DEFAULT_ACCURACY_WINDOW,
    DEFAULT_DRIFT_PROTECTION_SEC,
    DEFAULT_DRIFT_THRESHOLD,
    DEFAULT_FREEZE_CONFIDENCE,
    DEFAULT_MAX_CONCEPT_CELLS,
    DEFAULT_STABILITY_WINDOW,
    DEFAULT_UNFREEZE_DRIFT_THRESHOLD,
    ConceptCell,
    ConceptCellNeurogenesis,
    create_neurogenesis,
)
from brain_engine.self_learning.self_evaluator import (
    DEFAULT_DEGRADATION_PATIENCE,
    DEFAULT_IMPROVEMENT_INTERVAL,
    DEFAULT_PERFORMANCE_THRESHOLD,
    DEFAULT_PERFORMANCE_WINDOW,
    ImprovementSuggestion,
    PerformanceSnapshot,
    SelfEvaluator,
    create_self_evaluator,
)

__all__ = [
    # memory_system
    "MultiTimescaleMemory",
    "MemoryItem",
    "create_memory_system",
    "DEFAULT_STM_CAPACITY",
    "DEFAULT_CONSOLIDATE_INTERVAL",
    "DEFAULT_FORGET_THRESHOLD",
    # consolidation
    "WakeSleepConsolidator",
    "create_consolidator",
    "DEFAULT_WAKE_THRESHOLD",
    # neurogenesis
    "ConceptCellNeurogenesis",
    "ConceptCell",
    "create_neurogenesis",
    "DEFAULT_DRIFT_THRESHOLD",
    DEFAULT_ACCURACY_WINDOW,
    DEFAULT_DRIFT_PROTECTION_SEC,
    DEFAULT_FREEZE_CONFIDENCE,
    DEFAULT_MAX_CONCEPT_CELLS,
    DEFAULT_STABILITY_WINDOW,
    DEFAULT_UNFREEZE_DRIFT_THRESHOLD,
    # meta_learner
    "MetaLearner",
    "TaskExperience",
    "create_meta_learner",
    "DEFAULT_META_LR",
    DEFAULT_INNER_STEPS,
    DEFAULT_SUPPORT_SIZE,
    DEFAULT_QUERY_SIZE,
    DEFAULT_ADAPTATION_THRESHOLD,
    # self_evaluator
    "SelfEvaluator",
    "PerformanceSnapshot",
    "ImprovementSuggestion",
    "create_self_evaluator",
    DEFAULT_PERFORMANCE_WINDOW,
    DEFAULT_PERFORMANCE_THRESHOLD,
    DEFAULT_DEGRADATION_PATIENCE,
    DEFAULT_IMPROVEMENT_INTERVAL,
    # homeostasis
    "HomeostaticPlasticity",
    "SynapticWeight",
    "create_homeostatic_plasticity",
    DEFAULT_ACTIVITY_HISTORY_WINDOW,
    DEFAULT_EI_RATIO_TARGET,
    DEFAULT_EXC_SETPOINT,
    DEFAULT_HOMEOSTASIS_RATE,
    DEFAULT_LEARNING_RATE,
    DEFAULT_SETPOINT_ADAPT_RATE,
    DEFAULT_WEIGHT_BOUND,
]
