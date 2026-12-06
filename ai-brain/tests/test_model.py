"""
단위 테스트: HybridRuleNeuralModel (하이브리드 모델)

검증 항목:
  - config_loader 필수 주입 (None 시 ValueError)
  - HybridConfig에서 config_loader 값 로드
  - 모든 서브모듈에 config_loader 주입
  - var_names 길이와 num_vars 일치 검증
  - BrainState 생성 및 모든 모듈 주입
  - 정적 검증기 생성
"""

from __future__ import annotations

import json
import tempfile
import os

import pytest

from brain_engine.config_loader import ConfigLoader
from brain_engine.model import HybridConfig, HybridRuleNeuralModel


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
        "static_verifier": {
            "enabled": True,
            "min_confidence_threshold": 0.3,
            "negation_penalty": 0.3,
            "hypothesis_penalty": 0.5,
            "format_mismatch_penalty": 0.4,
            "cross_variable_penalty": 0.5,
            "mutually_exclusive_pairs": [],
            "var_format_patterns": {},
            "negation_patterns": {},
            "hypothesis_patterns": {},
        },
        "extractor": {
            "supported_languages": ["ko", "en"],
            "extraction_variables": ["시간", "장소", "행위자", "목적", "수단", "조건", "결과"],
            "default_confidence_tiers": {},
            "lang_key_map": {
                "ko": {"시간": "시간", "장소": "장소", "행위자": "행위자",
                       "목적": "목적", "수단": "수단", "조건": "조건", "결과": "결과"},
                "en": {"시간": "시간", "장소": "장소", "행위자": "행위자",
                       "목적": "목적", "수단": "수단", "조건": "조건", "결과": "결과"},
            },
            "keywords": {
                "ko": {"시간": ["오늘", "내일"], "장소": ["학교", "도서관"],
                       "행위자": ["학생", "선생님"], "목적": ["공부", "운동"],
                       "수단": ["도보", "버스"], "조건": ["만약", "라면"],
                       "결과": ["성공했다", "끝났다"]},
                "en": {"시간": ["today", "tomorrow"], "장소": ["school", "library"],
                       "행위자": ["student", "teacher"], "목적": ["study", "exercise"],
                       "수단": ["walk", "bus"], "조건": ["if", "when"],
                       "결과": ["succeeded", "finished"]},
            },
            "patterns": {
                "ko": {"시간": ["오늘|내일"], "장소": ["학교|도서관"],
                       "행위자": ["학생|선생님"], "목적": ["공부|운동"],
                       "수단": ["도보|버스"], "조건": ["만약|라면"],
                       "결과": ["성공했다|끝났다"]},
                "en": {"시간": ["today|tomorrow"], "장소": ["school|library"],
                       "행위자": ["student|teacher"], "목적": ["study|exercise"],
                       "수단": ["walk|bus"], "조건": ["if|when"],
                       "결과": ["succeeded|finished"]},
            },
            "particles": {
                "ko": {"location": ["에서", "에"], "subject": ["가", "이"],
                       "object": ["을", "를"], "instrument": ["로", "으로"]},
                "en": {"location": ["at", "in", "on"], "subject": ["is", "are"],
                       "object": ["the", "a"], "instrument": ["with", "by"]},
            },
            "phrase_keywords": {
                "ko": {"장소": ["버스 정류장"], "수단": ["대중교통"]},
                "en": {"장소": ["bus stop"], "수단": ["public transportation"]},
            },
        },
        "idle_trainer": {
            "idle_threshold_seconds": 30.0, "check_interval_seconds": 5.0,
            "max_training_duration_seconds": 60.0, "enable_pattern_retraining": True,
            "enable_rlvr_optimization": True, "enable_verifier_improvement": True,
            "enable_memory_consolidation": True, "consolidation_threshold": 0.5,
            "forgetting_threshold": 0.05, "strengthen_factor": 1.1, "weaken_factor": 0.9,
        },
        "curiosity": {
            "max_buffer_size": 1000, "curiosity_threshold": 0.6,
            "novelty_weight": 0.4, "uncertainty_weight": 0.4, "gain_weight": 0.2,
        },
        "cognitive_cycle": {
            "default_lang": "ko",
            "stage_confidence_defaults": {},
            "meta_confidence_weights": {},
        },
        "mood": {
            "default_focus": 0.7, "default_fatigue": 0.3, "default_curiosity": 0.6,
            "default_stability": 0.7,
            "inference_success": {}, "inference_failure": {},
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
# 테스트: HybridConfig
# ---------------------------------------------------------------------------


def test_hybrid_config_requires_config_loader():
    """config_loader가 None이면 ValueError 발생."""
    with pytest.raises(ValueError, match="requires a config_loader"):
        HybridConfig(config_loader=None)


def test_hybrid_config_from_config_loader(config_loader):
    """ConfigLoader에서 값 로드."""
    config = HybridConfig(config_loader=config_loader)
    assert config.vocab_size == 3000
    assert config.d_model == 64
    assert config.n_heads == 4
    assert config.n_layers == 2
    assert config.num_vars == 7
    assert config.rule_conf_thresh == 0.45
    assert config.entity_threshold == 0.5
    assert config.similarity_threshold == 0.75


# ---------------------------------------------------------------------------
# 테스트: HybridRuleNeuralModel
# ---------------------------------------------------------------------------


def test_model_requires_config_loader(config_loader):
    """config_loader가 None이면 ValueError 발생."""
    config = HybridConfig(config_loader=config_loader)
    with pytest.raises(ValueError, match="requires a config_loader"):
        HybridRuleNeuralModel(config=config, config_loader=None)


def test_model_instantiation(config_loader):
    """정상적인 모델 인스턴스화."""
    config = HybridConfig(config_loader=config_loader)
    model = HybridRuleNeuralModel(config=config, config_loader=config_loader)

    assert model.config is config
    assert model.config_loader is config_loader
    assert model.brain_state is not None
    assert model.var_names == ["시간", "장소", "행위자", "목적", "수단", "조건", "결과"]
    assert len(model.var_names) == config.num_vars

    # 모든 서브모듈에 config_loader 주입 확인
    assert model.rule_extractor.config_loader is config_loader
    assert model.static_verifier.config_loader is config_loader
    assert model.curiosity_engine.config_loader is config_loader
    assert model.social_manager.config_loader is config_loader

    # 정적 검증기
    assert model.static_verifier is not None
    assert model.static_verifier.enabled is True

    # 호기심 엔진
    assert model.curiosity_engine is not None

    # 소셜 관리자
    assert model.social_manager is not None

    # 유휴 트레이너 (초기에는 None)
    assert model.idle_trainer is None

    # 인지 사이클 엔진 (초기에는 None)
    assert model.cognitive_cycle_engine is None


def test_model_var_names_mismatch(config_loader):
    """var_names 길이와 num_vars가 일치하지 않으면 ValueError."""
    config = HybridConfig(
        config_loader=config_loader,
        variable_names=["시간", "장소"],  # 2개만
        num_vars=7,  # 7개 예상
    )
    with pytest.raises(ValueError, match="일치하지 않음"):
        HybridRuleNeuralModel(config=config, config_loader=config_loader)


def test_model_get_extra_state(config_loader):
    """get_extra_state 반환 테스트."""
    config = HybridConfig(config_loader=config_loader)
    model = HybridRuleNeuralModel(config=config, config_loader=config_loader)
    extra_state = model.get_extra_state()
    assert "brain_state" in extra_state
    assert "mood" in extra_state["brain_state"]


def test_model_load_extra_state(config_loader):
    """load_extra_state 테스트."""
    config = HybridConfig(config_loader=config_loader)
    model = HybridRuleNeuralModel(config=config, config_loader=config_loader)

    # 기분 상태 변경
    model.brain_state.update_mood(focus=0.9, fatigue=0.1)

    # 스냅샷
    extra_state = model.get_extra_state()

    # 새로운 모델로 복원
    model2 = HybridRuleNeuralModel(config=config, config_loader=config_loader)
    model2.load_extra_state(extra_state)

    assert model2.brain_state.mood.focus == 0.9
    assert model2.brain_state.mood.fatigue == 0.1


# ---------------------------------------------------------------------------
# 테스트: forward (기본)
# ---------------------------------------------------------------------------


def test_forward_basic(config_loader):
    """기본 forward 통과 테스트."""
    import torch

    config = HybridConfig(config_loader=config_loader)
    model = HybridRuleNeuralModel(config=config, config_loader=config_loader)
    model.eval()

    input_ids = torch.tensor([[1, 2, 3, 4, 5]], dtype=torch.long)
    mask = torch.tensor([[1, 1, 1, 1, 1]], dtype=torch.long)

    with torch.no_grad():
        output = model(input_ids, mask, texts=["테스트"], langs=["ko"])

    assert "variable_outputs" in output
    assert "exist_logits" in output
    assert "confidence" in output
    assert "rule_predictions" in output

    for vn in model.var_names:
        assert vn in output["variable_outputs"]
        assert vn in output["exist_logits"]