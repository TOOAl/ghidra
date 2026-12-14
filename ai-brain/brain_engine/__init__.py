"""Portable Living AI Brain Engine.

Public exports are loaded lazily so importing a lightweight ``brain_engine``
submodule does not eagerly import the optional PyTorch model stack.
"""

from __future__ import annotations

from importlib import import_module
from typing import Any

_EXPORT_MODULES = {
    "RuleConfidenceCalibrator": "calibration",
    "RLVRCalibrator": "calibration",
    "HybridConfig": "hybrid_rule_neural",
    "HybridRuleNeuralModel": "hybrid_rule_neural",
    "PredictionAggregator": "hybrid_rule_neural",
    "NeuralRuleGeneralizer": "hybrid_rule_neural",
    "RuleBasedExtractor": "hybrid_rule_neural",
    "hybrid_predict": "hybrid_rule_neural",
    "KnowledgeFragment": "quantized_knowledge_base",
    "TernaryVectorIndex": "quantized_knowledge_base",
    "InvertedIndex": "quantized_knowledge_base",
    "CognitiveKnowledgeBase": "quantized_knowledge_base",
    "CompactKnowledgeIndex": "quantized_knowledge_base",
}

__all__ = list(_EXPORT_MODULES)
_LAZY_SUBMODULES = frozenset(_EXPORT_MODULES.values())


def __getattr__(name: str) -> Any:
    """Resolve a re-export or public submodule only when requested."""
    module_name = _EXPORT_MODULES.get(name)
    if module_name is not None:
        value = getattr(import_module(f".{module_name}", __name__), name)
    elif name in _LAZY_SUBMODULES:
        value = import_module(f".{name}", __name__)
    else:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    globals()[name] = value
    return value


def __dir__() -> list[str]:
    return sorted(set(globals()) | set(__all__) | _LAZY_SUBMODULES)
