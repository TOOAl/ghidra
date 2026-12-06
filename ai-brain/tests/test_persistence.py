"""
단위 테스트: BrainPersistence (영구 저장소)

검증 항목:
  - 저장소 사용 가능 여부
  - 저장/로드 (state.json, model.safetensors, model.json, tokenizer.json, manifest.json, config.json)
  - 무결성 검증 (체크섬)
  - 포터블 경로 처리
  - 설정 파일 포함 저장/로드
"""

from __future__ import annotations

import json
import os
import tempfile

import pytest

from brain_engine.config_loader import ConfigLoader
from brain_engine.model import HybridConfig, HybridRuleNeuralModel
from brain_engine.persistence import BrainPersistence
from brain_engine.subword_tokenizer import SubwordTokenizer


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
            "lang_key_map": {},
            "keywords": {},
            "patterns": {},
            "particles": {},
            "phrase_keywords": {},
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


@pytest.fixture
def model(config_loader):
    """테스트용 모델 인스턴스."""
    config = HybridConfig(config_loader=config_loader)
    return HybridRuleNeuralModel(config=config, config_loader=config_loader)


# ---------------------------------------------------------------------------
# 테스트: 인스턴스화
# ---------------------------------------------------------------------------


def test_persistence_requires_root_path():
    """루트 경로 없이 auto_detect=False이면 root_path는 None."""
    persistence = BrainPersistence(root_path=None, auto_detect=False)
    assert persistence.root_path is None
    assert persistence.brain_dir is None
    assert persistence.is_available() is False


def test_persistence_with_root_path():
    """루트 경로 지정 시 brain 디렉토리 생성."""
    with tempfile.TemporaryDirectory() as tmpdir:
        persistence = BrainPersistence(root_path=tmpdir, auto_detect=False)
        assert persistence.root_path is not None
        assert persistence.brain_dir is not None
        assert persistence.brain_dir.name == "brain"
        assert persistence.is_available() is True


# ---------------------------------------------------------------------------
# 테스트: 저장/로드
# ---------------------------------------------------------------------------


def test_save_load_cycle(model, config_loader):
    """저장 및 로드 사이클."""
    with tempfile.TemporaryDirectory() as tmpdir:
        save_path = os.path.join(tmpdir, "test_brain")
        persistence = BrainPersistence(root_path=save_path, auto_detect=False)

        # 토크나이저 생성 (모델의 rule_generalizer.tokenizer가 None일 수 있으므로)
        tokenizer = SubwordTokenizer(vocab_size=1000)
        tokenizer.vocab.update(tokenizer.special_tokens)
        tokenizer.inv_vocab.update({v: k for k, v in tokenizer.special_tokens.items()})

        # 저장 (tokenizer 전달)
        result = persistence.save(model, tokenizer=tokenizer)
        assert result["saved"] is True
        assert result["root_path"] == str(save_path)

        # 저장된 파일 확인
        brain_dir = persistence.brain_dir
        files = os.listdir(brain_dir)
        assert "state.json" in files
        assert "model.safetensors" in files
        assert "model.json" in files
        assert "tokenizer.json" in files
        assert "manifest.json" in files
        assert "config.json" in files  # 설정 파일 포함

        # 로드
        model2 = HybridRuleNeuralModel(
            config=HybridConfig(config_loader=config_loader),
            config_loader=config_loader,
        )
        persistence2 = BrainPersistence(root_path=save_path, auto_detect=False)
        persistence2.load(model2)

        # 상태 보존 확인
        assert model2.brain_state.mood.focus == model.brain_state.mood.focus
        assert model2.brain_state.mood.fatigue == model.brain_state.mood.fatigue
        assert model2.var_names == model.var_names


def test_verify_integrity(model, config_loader):
    """무결성 검증."""
    with tempfile.TemporaryDirectory() as tmpdir:
        save_path = os.path.join(tmpdir, "test_brain")
        persistence = BrainPersistence(root_path=save_path, auto_detect=False)
        persistence.save(model)

        integrity = persistence.verify_integrity()
        assert integrity["valid"] is True
        assert integrity["missing_files"] == []
        assert integrity["checksum_errors"] == []
        assert integrity["manifest_version"] == "1.0.0"


def test_get_info(model, config_loader):
    """저장소 정보 조회."""
    with tempfile.TemporaryDirectory() as tmpdir:
        save_path = os.path.join(tmpdir, "test_brain")
        persistence = BrainPersistence(root_path=save_path, auto_detect=False)
        persistence.save(model)

        info = persistence.get_info()
        assert info["available"] is True
        assert info["root_path"] == str(save_path)
        assert info["version"] == "1.0.0"
        assert info["integrity"]["valid"] is True
        assert "config.json" in info["files"]


# ---------------------------------------------------------------------------
# 테스트: 설정 파일 포함
# ---------------------------------------------------------------------------


def test_config_json_saved_and_loaded(model, config_loader):
    """config.json이 저장되고 로드되어 설정 값이 보존됨."""
    with tempfile.TemporaryDirectory() as tmpdir:
        save_path = os.path.join(tmpdir, "test_brain")
        persistence = BrainPersistence(root_path=save_path, auto_detect=False)
        persistence.save(model)

        # config.json 존재 확인
        config_json_path = persistence.brain_dir / "config.json"
        assert config_json_path.exists()

        # config.json 내용 확인
        with open(config_json_path, "r", encoding="utf-8") as f:
            saved_config = json.load(f)
        assert "model" in saved_config
        assert saved_config["model"]["vocab_size"] == 3000

        # 로드 후 설정 값 확인
        model2 = HybridRuleNeuralModel(
            config=HybridConfig(config_loader=config_loader),
            config_loader=config_loader,
        )
        persistence2 = BrainPersistence(root_path=save_path, auto_detect=False)
        persistence2.load(model2)

        # config_loader의 _config가 저장된 값으로 복원됨
        assert model2.config_loader.get_int("model", "vocab_size") == 3000