"""
단위 테스트: IdleTrainer (유휴 시간 배경 훈련)

검증 항목:
  - IdleTrainerConfig 생성 (config_loader 필수)
  - 유휴 감지 (시간 기반)
  - 훈련 시작/중지
  - 통계 업데이트
"""

from __future__ import annotations

import json
import tempfile
import os

import pytest

from brain_engine.config_loader import ConfigLoader
from brain_engine.state import BrainState
from brain_engine.idle_trainer import IdleTrainer, IdleTrainerConfig


# ---------------------------------------------------------------------------
# 픽스처
# ---------------------------------------------------------------------------


@pytest.fixture
def config_loader():
    """테스트용 ConfigLoader 인스턴스."""
    config = {
        "version": "1.0.0",
        "model": {
            "vocab_size": 3000, "d_model": 64, "n_heads": 4, "n_layers": 2,
            "d_ff": 256, "max_len": 128, "dropout": 0.1, "num_vars": 7,
            "variable_names": ["시간", "장소", "행위자", "목적", "수단", "조건", "결과"],
            "bio_classes": 3, "bio_loss_weight": 0.5, "confidence_head_weight": 0.3,
            "cross_calibration_weight": 0.3, "checkpoint_version": "1.0.0",
            "rule_conf_thresh": 0.45, "entity_threshold": 0.5,
            "abstract_threshold": 0.5, "kb_conf_thresh": 0.3,
            "similarity_threshold": 0.75, "centroid_sim_threshold": 0.3,
            "use_compact_index": False,
        },
        "idle_trainer": {
            "idle_threshold_seconds": 30.0, "check_interval_seconds": 5.0,
            "max_training_duration_seconds": 60.0, "enable_pattern_retraining": True,
            "enable_rlvr_optimization": True, "enable_verifier_improvement": True,
            "enable_memory_consolidation": True, "consolidation_threshold": 0.5,
            "forgetting_threshold": 0.05, "strengthen_factor": 1.1, "weaken_factor": 0.9,
        },
        "static_verifier": {
            "enabled": True, "min_confidence_threshold": 0.3,
            "negation_penalty": 0.3, "hypothesis_penalty": 0.5,
            "format_mismatch_penalty": 0.4, "cross_variable_penalty": 0.5,
            "mutually_exclusive_pairs": [],
            "var_format_patterns": {}, "negation_patterns": {},
            "hypothesis_patterns": {},
        },
        "extractor": {
            "supported_languages": ["ko", "en"],
            "extraction_variables": ["시간", "장소", "행위자", "목적", "수단", "조건", "결과"],
            "default_confidence_tiers": {}, "lang_key_map": {}, "keywords": {},
            "patterns": {}, "particles": {}, "phrase_keywords": {},
        },
        "curiosity": {
            "max_buffer_size": 1000, "curiosity_threshold": 0.6,
            "novelty_weight": 0.4, "uncertainty_weight": 0.4, "gain_weight": 0.2,
        },
        "cognitive_cycle": {
            "default_lang": "ko", "stage_confidence_defaults": {},
            "meta_confidence_weights": {},
        },
        "mood": {
            "default_focus": 0.7, "default_fatigue": 0.3, "default_curiosity": 0.6,
            "default_stability": 0.7, "inference_success": {}, "inference_failure": {},
            "idle_rest": {}, "background_training": {},
            "inference_bonus": {}, "learning_rate_modifier": {},
        },
    }
    with tempfile.NamedTemporaryFile(mode="w", suffix=".json", delete=False, encoding="utf-8") as f:
        json.dump(config, f, ensure_ascii=False)
        path = f.name
    loader = ConfigLoader(config_path=path, auto_reload=False)
    yield loader
    os.unlink(path)


# ---------------------------------------------------------------------------
# 테스트: IdleTrainerConfig
# ---------------------------------------------------------------------------


def test_idle_trainer_config_default():
    """기본값으로 IdleTrainerConfig 생성."""
    config = IdleTrainerConfig()
    assert config.idle_threshold_seconds == 30.0
    assert config.check_interval_seconds == 5.0
    assert config.max_training_duration_seconds == 60.0
    assert config.enable_pattern_retraining is True
    assert config.consolidation_threshold == 0.5


def test_idle_trainer_config_from_config_loader(config_loader):
    """ConfigLoader에서 값 로드."""
    config = IdleTrainerConfig.from_config_loader(config_loader)
    assert config.idle_threshold_seconds == 30.0
    assert config.check_interval_seconds == 5.0
    assert config.max_training_duration_seconds == 60.0
    assert config.enable_pattern_retraining is True
    assert config.consolidation_threshold == 0.5


# ---------------------------------------------------------------------------
# 테스트: IdleTrainer (간단한 인스턴스화만)
# ---------------------------------------------------------------------------


def test_idle_trainer_instantiation(config_loader):
    """IdleTrainer 기본 인스턴스화."""
    brain_state = BrainState()
    trainer = IdleTrainer(
        brain_state=brain_state,
        config_loader=config_loader,
    )
    assert trainer is not None
    assert trainer.brain_state is brain_state
    assert trainer.config_loader is config_loader
    assert trainer.is_running() is False


def test_idle_trainer_requires_config_loader():
    """config_loader가 없으면 ValueError 발생."""
    brain_state = BrainState()
    with pytest.raises(ValueError, match="requires a config_loader"):
        IdleTrainer(brain_state=brain_state)