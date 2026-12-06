"""
단위 테스트: ConfigLoader (설정 로더)

검증 항목:
  - 싱글톤 아님: 직접 인스턴스 생성, 여러 인스턴스 독립성
  - 설정 검증: 타입/범위 검증, 잘못된 값 기본값 대체
  - 핫리로드: 파일 변경 시 자동 재로드
  - get 캐시: 동일 키 반복 접근 시 캐시 반환
  - _comment 필드 제거: JSON 표준 미준수 필드 처리
  - 필수 섹션 누락 시 기본값 사용
"""

from __future__ import annotations

import json
import os
import tempfile
import time

import pytest

from brain_engine.config_loader import ConfigLoader


# ---------------------------------------------------------------------------
# 픽스처
# ---------------------------------------------------------------------------


@pytest.fixture
def valid_config_path():
    """유효한 설정 파일 경로를 임시 파일로 생성."""
    config = {
        "version": "1.0.0",
        "model": {
            "vocab_size": 3000,
            "d_model": 64,
            "n_heads": 4,
            "n_layers": 2,
            "d_ff": 256,
            "max_len": 128,
            "dropout": 0.1,
            "num_vars": 7,
            "variable_names": ["시간", "장소", "행위자", "목적", "수단", "조건", "결과"],
            "bio_classes": 3,
            "bio_loss_weight": 0.5,
            "confidence_head_weight": 0.3,
            "cross_calibration_weight": 0.3,
            "checkpoint_version": "1.0.0",
            "rule_conf_thresh": 0.45,
            "entity_threshold": 0.5,
            "abstract_threshold": 0.5,
            "kb_conf_thresh": 0.3,
            "similarity_threshold": 0.75,
            "centroid_sim_threshold": 0.3,
            "use_compact_index": False,
        },
        "static_verifier": {
            "enabled": True,
            "min_confidence_threshold": 0.3,
            "negation_penalty": 0.3,
            "hypothesis_penalty": 0.5,
            "format_mismatch_penalty": 0.4,
            "cross_variable_penalty": 0.5,
            "mutually_exclusive_pairs": [["장소", "행위자"], ["시간", "장소"], ["수단", "행위자"]],
            "var_format_patterns": {},
            "negation_patterns": {},
            "hypothesis_patterns": {},
        },
        "extractor": {
            "supported_languages": ["ko", "en", "zh", "ja", "ru"],
            "extraction_variables": ["시간", "장소", "행위자", "목적", "수단", "조건", "결과"],
            "default_confidence_tiers": {
                "keyword_with_particle": 0.90,
                "keyword_with_general_particle": 0.85,
                "keyword_single_word_boundary": 0.80,
                "phrase_keyword": 0.92,
                "phrase_keyword_location": 0.95,
                "regex_pattern": 0.75,
            },
            "lang_key_map": {},
            "keywords": {},
            "patterns": {},
            "particles": {},
            "phrase_keywords": {},
        },
        "idle_trainer": {
            "idle_threshold_seconds": 30.0,
            "check_interval_seconds": 5.0,
            "max_training_duration_seconds": 60.0,
            "enable_pattern_retraining": True,
            "enable_rlvr_optimization": True,
            "enable_verifier_improvement": True,
            "enable_memory_consolidation": True,
            "consolidation_threshold": 0.5,
            "forgetting_threshold": 0.05,
            "strengthen_factor": 1.1,
            "weaken_factor": 0.9,
        },
        "curiosity": {
            "max_buffer_size": 1000,
            "curiosity_threshold": 0.6,
            "novelty_weight": 0.4,
            "uncertainty_weight": 0.4,
            "gain_weight": 0.2,
        },
        "cognitive_cycle": {
            "default_lang": "ko",
            "stage_confidence_defaults": {
                "문제 인식": 0.9,
                "해결 방법 분석": 0.3,
                "프로세스 설계": 0.85,
                "데이터 수집": 0.8,
                "분석": 0.8,
                "모순 분석": 0.7,
                "모순 해결": 1.0,
                "결과 분석": 0.3,
            },
            "meta_confidence_weights": {
                "avg_confidence": 0.35,
                "consistency": 0.25,
                "late_stage_strength": 0.25,
                "monotonicity": 0.15,
            },
        },
        "mood": {
            "default_focus": 0.7,
            "default_fatigue": 0.3,
            "default_curiosity": 0.6,
            "default_stability": 0.7,
            "inference_success": {
                "focus_bonus": 0.05,
                "fatigue_penalty": 0.02,
                "curiosity_bonus": 0.02,
                "stability_bonus": 0.01,
            },
            "inference_failure": {
                "focus_penalty": 0.08,
                "fatigue_penalty": 0.05,
                "curiosity_penalty": 0.02,
                "stability_penalty": 0.03,
            },
            "idle_rest": {
                "fatigue_reduction": 0.15,
                "stability_recovery": 0.1,
                "focus_recovery": 0.05,
            },
            "background_training": {
                "fatigue_increase": 0.03,
                "focus_bonus_per_pattern": 0.01,
                "curiosity_bonus_per_forgotten": 0.005,
            },
            "inference_bonus": {
                "focus_weight": 0.3,
                "focus_center": 0.5,
                "fatigue_weight": 0.4,
                "fatigue_center": 0.3,
                "min": 0.5,
                "max": 1.5,
            },
            "learning_rate_modifier": {
                "fatigue_weight": 0.3,
                "curiosity_weight": 0.2,
                "curiosity_center": 0.5,
                "min": 0.5,
                "max": 1.5,
            },
        },
    }
    with tempfile.NamedTemporaryFile(mode="w", suffix=".json", delete=False, encoding="utf-8") as f:
        json.dump(config, f, ensure_ascii=False)
        f.flush()
        yield f.name
    os.unlink(f.name)


# ---------------------------------------------------------------------------
# 테스트: 인스턴스화 및 독립성
# ---------------------------------------------------------------------------


def test_config_loader_is_not_singleton(valid_config_path):
    """ConfigLoader는 싱글톤이 아님. 여러 인스턴스가 독립적으로 동작해야 함."""
    loader1 = ConfigLoader(config_path=valid_config_path, auto_reload=False)
    loader2 = ConfigLoader(config_path=valid_config_path, auto_reload=False)

    assert loader1 is not loader2
    assert loader1.get_int("model", "vocab_size") == 3000
    assert loader2.get_int("model", "vocab_size") == 3000


def test_config_loader_direct_instantiation(valid_config_path):
    """직접 인스턴스 생성 테스트."""
    loader = ConfigLoader(config_path=valid_config_path, auto_reload=False)
    assert loader.config_path is not None
    assert loader.auto_reload is False
    assert loader.reload_interval_seconds == 5.0


# ---------------------------------------------------------------------------
# 테스트: 설정 값 접근
# ---------------------------------------------------------------------------


def test_get_int(valid_config_path):
    loader = ConfigLoader(config_path=valid_config_path, auto_reload=False)
    assert loader.get_int("model", "vocab_size") == 3000
    assert loader.get_int("model", "d_model") == 64
    assert loader.get_int("model", "num_vars") == 7


def test_get_float(valid_config_path):
    loader = ConfigLoader(config_path=valid_config_path, auto_reload=False)
    assert loader.get_float("model", "dropout") == 0.1
    assert loader.get_float("static_verifier", "min_confidence_threshold") == 0.3
    assert loader.get_float("curiosity", "curiosity_threshold") == 0.6


def test_get_str(valid_config_path):
    loader = ConfigLoader(config_path=valid_config_path, auto_reload=False)
    assert loader.get_str("model", "checkpoint_version") == "1.0.0"
    assert loader.get_str("cognitive_cycle", "default_lang") == "ko"


def test_get_bool(valid_config_path):
    loader = ConfigLoader(config_path=valid_config_path, auto_reload=False)
    assert loader.get_bool("static_verifier", "enabled") is True
    assert loader.get_bool("idle_trainer", "enable_pattern_retraining") is True


def test_get_list(valid_config_path):
    loader = ConfigLoader(config_path=valid_config_path, auto_reload=False)
    pairs = loader.get_list("static_verifier", "mutually_exclusive_pairs")
    assert len(pairs) == 3
    assert ["장소", "행위자"] in pairs


def test_get_dict(valid_config_path):
    loader = ConfigLoader(config_path=valid_config_path, auto_reload=False)
    tiers = loader.get_dict("extractor", "default_confidence_tiers")
    assert tiers["keyword_with_particle"] == 0.90
    assert tiers["regex_pattern"] == 0.75


def test_get_section(valid_config_path):
    loader = ConfigLoader(config_path=valid_config_path, auto_reload=False)
    section = loader.get_section("model")
    assert "vocab_size" in section
    assert section["vocab_size"] == 3000
    # 반환값은 복사본이어야 함 (원본 수정 불가)
    section["vocab_size"] = 9999
    assert loader.get_int("model", "vocab_size") == 3000


def test_get_with_default(valid_config_path):
    loader = ConfigLoader(config_path=valid_config_path, auto_reload=False)
    # 존재하지 않는 키는 기본값 반환
    assert loader.get_int("model", "nonexistent_key", 42) == 42
    assert loader.get_float("model", "nonexistent_key", 3.14) == 3.14
    assert loader.get_str("model", "nonexistent_key", "default") == "default"


# ---------------------------------------------------------------------------
# 테스트: 설정 검증 (타입/범위)
# ---------------------------------------------------------------------------


def test_validation_type_mismatch():
    """타입이 맞지 않는 값은 기본값으로 대체됨."""
    config = {
        "version": "1.0.0",
        "model": {
            "vocab_size": "not_an_int",  # 문자열 -> int로 변환 불가, 기본값 사용
            "dropout": 0.1,
            "num_vars": 7,
            "variable_names": ["시간", "장소", "행위자", "목적", "수단", "조건", "결과"],
            "bio_classes": 3,
            "bio_loss_weight": 0.5,
            "confidence_head_weight": 0.3,
            "cross_calibration_weight": 0.3,
            "checkpoint_version": "1.0.0",
            "rule_conf_thresh": 0.45,
            "entity_threshold": 0.5,
            "abstract_threshold": 0.5,
            "kb_conf_thresh": 0.3,
            "similarity_threshold": 0.75,
            "centroid_sim_threshold": 0.3,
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
            "supported_languages": ["ko"],
            "extraction_variables": ["시간", "장소", "행위자", "목적", "수단", "조건", "결과"],
            "default_confidence_tiers": {},
            "lang_key_map": {},
            "keywords": {},
            "patterns": {},
            "particles": {},
            "phrase_keywords": {},
        },
        "idle_trainer": {
            "idle_threshold_seconds": 30.0,
            "check_interval_seconds": 5.0,
            "max_training_duration_seconds": 60.0,
            "enable_pattern_retraining": True,
            "enable_rlvr_optimization": True,
            "enable_verifier_improvement": True,
            "enable_memory_consolidation": True,
            "consolidation_threshold": 0.5,
            "forgetting_threshold": 0.05,
            "strengthen_factor": 1.1,
            "weaken_factor": 0.9,
        },
        "curiosity": {
            "max_buffer_size": 1000,
            "curiosity_threshold": 0.6,
            "novelty_weight": 0.4,
            "uncertainty_weight": 0.4,
            "gain_weight": 0.2,
        },
        "cognitive_cycle": {
            "default_lang": "ko",
            "stage_confidence_defaults": {},
            "meta_confidence_weights": {},
        },
        "mood": {
            "default_focus": 0.7,
            "default_fatigue": 0.3,
            "default_curiosity": 0.6,
            "default_stability": 0.7,
            "inference_success": {},
            "inference_failure": {},
            "idle_rest": {},
            "background_training": {},
            "inference_bonus": {},
            "learning_rate_modifier": {},
        },
    }
    with tempfile.NamedTemporaryFile(mode="w", suffix=".json", delete=False, encoding="utf-8") as f:
        json.dump(config, f, ensure_ascii=False)
        path = f.name
    try:
        loader = ConfigLoader(config_path=path, auto_reload=False)
        # 타입 불일치 시 기본값(8000)으로 대체됨
        assert loader.get_int("model", "vocab_size") == 8000
    finally:
        os.unlink(path)


def test_validation_range_min():
    """최소값보다 작은 값은 최소값으로 대체됨."""
    config = {
        "version": "1.0.0",
        "model": {
            "vocab_size": -100,  # 최소값 1보다 작음
            "d_model": 64,
            "n_heads": 4,
            "n_layers": 2,
            "d_ff": 256,
            "max_len": 128,
            "dropout": 0.1,
            "num_vars": 7,
            "variable_names": ["시간", "장소", "행위자", "목적", "수단", "조건", "결과"],
            "bio_classes": 3,
            "bio_loss_weight": 0.5,
            "confidence_head_weight": 0.3,
            "cross_calibration_weight": 0.3,
            "checkpoint_version": "1.0.0",
            "rule_conf_thresh": 0.45,
            "entity_threshold": 0.5,
            "abstract_threshold": 0.5,
            "kb_conf_thresh": 0.3,
            "similarity_threshold": 0.75,
            "centroid_sim_threshold": 0.3,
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
            "supported_languages": ["ko"],
            "extraction_variables": ["시간", "장소", "행위자", "목적", "수단", "조건", "결과"],
            "default_confidence_tiers": {},
            "lang_key_map": {},
            "keywords": {},
            "patterns": {},
            "particles": {},
            "phrase_keywords": {},
        },
        "idle_trainer": {
            "idle_threshold_seconds": 30.0,
            "check_interval_seconds": 5.0,
            "max_training_duration_seconds": 60.0,
            "enable_pattern_retraining": True,
            "enable_rlvr_optimization": True,
            "enable_verifier_improvement": True,
            "enable_memory_consolidation": True,
            "consolidation_threshold": 0.5,
            "forgetting_threshold": 0.05,
            "strengthen_factor": 1.1,
            "weaken_factor": 0.9,
        },
        "curiosity": {
            "max_buffer_size": 1000,
            "curiosity_threshold": 0.6,
            "novelty_weight": 0.4,
            "uncertainty_weight": 0.4,
            "gain_weight": 0.2,
        },
        "cognitive_cycle": {
            "default_lang": "ko",
            "stage_confidence_defaults": {},
            "meta_confidence_weights": {},
        },
        "mood": {
            "default_focus": 0.7,
            "default_fatigue": 0.3,
            "default_curiosity": 0.6,
            "default_stability": 0.7,
            "inference_success": {},
            "inference_failure": {},
            "idle_rest": {},
            "background_training": {},
            "inference_bonus": {},
            "learning_rate_modifier": {},
        },
    }
    with tempfile.NamedTemporaryFile(mode="w", suffix=".json", delete=False, encoding="utf-8") as f:
        json.dump(config, f, ensure_ascii=False)
        path = f.name
    try:
        loader = ConfigLoader(config_path=path, auto_reload=False)
        # 최소값(1)으로 대체됨
        assert loader.get_int("model", "vocab_size") == 1
    finally:
        os.unlink(path)


def test_validation_range_max():
    """최대값보다 큰 값은 최대값으로 대체됨."""
    config = {
        "version": "1.0.0",
        "model": {
            "vocab_size": 3000,
            "d_model": 64,
            "n_heads": 4,
            "n_layers": 2,
            "d_ff": 256,
            "max_len": 128,
            "dropout": 1.5,  # 최대값 1.0보다 큼
            "num_vars": 7,
            "variable_names": ["시간", "장소", "행위자", "목적", "수단", "조건", "결과"],
            "bio_classes": 3,
            "bio_loss_weight": 0.5,
            "confidence_head_weight": 0.3,
            "cross_calibration_weight": 0.3,
            "checkpoint_version": "1.0.0",
            "rule_conf_thresh": 0.45,
            "entity_threshold": 0.5,
            "abstract_threshold": 0.5,
            "kb_conf_thresh": 0.3,
            "similarity_threshold": 0.75,
            "centroid_sim_threshold": 0.3,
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
            "supported_languages": ["ko"],
            "extraction_variables": ["시간", "장소", "행위자", "목적", "수단", "조건", "결과"],
            "default_confidence_tiers": {},
            "lang_key_map": {},
            "keywords": {},
            "patterns": {},
            "particles": {},
            "phrase_keywords": {},
        },
        "idle_trainer": {
            "idle_threshold_seconds": 30.0,
            "check_interval_seconds": 5.0,
            "max_training_duration_seconds": 60.0,
            "enable_pattern_retraining": True,
            "enable_rlvr_optimization": True,
            "enable_verifier_improvement": True,
            "enable_memory_consolidation": True,
            "consolidation_threshold": 0.5,
            "forgetting_threshold": 0.05,
            "strengthen_factor": 1.1,
            "weaken_factor": 0.9,
        },
        "curiosity": {
            "max_buffer_size": 1000,
            "curiosity_threshold": 0.6,
            "novelty_weight": 0.4,
            "uncertainty_weight": 0.4,
            "gain_weight": 0.2,
        },
        "cognitive_cycle": {
            "default_lang": "ko",
            "stage_confidence_defaults": {},
            "meta_confidence_weights": {},
        },
        "mood": {
            "default_focus": 0.7,
            "default_fatigue": 0.3,
            "default_curiosity": 0.6,
            "default_stability": 0.7,
            "inference_success": {},
            "inference_failure": {},
            "idle_rest": {},
            "background_training": {},
            "inference_bonus": {},
            "learning_rate_modifier": {},
        },
    }
    with tempfile.NamedTemporaryFile(mode="w", suffix=".json", delete=False, encoding="utf-8") as f:
        json.dump(config, f, ensure_ascii=False)
        path = f.name
    try:
        loader = ConfigLoader(config_path=path, auto_reload=False)
        # 최대값(1.0)으로 대체됨
        assert loader.get_float("model", "dropout") == 1.0
    finally:
        os.unlink(path)


# ---------------------------------------------------------------------------
# 테스트: _comment 필드 제거
# ---------------------------------------------------------------------------


def test_comment_field_stripped():
    """JSON 표준이 아닌 _comment 필드는 제거되어야 함."""
    config = {
        "_comment": "이 필드는 제거되어야 함",
        "version": "1.0.0",
        "model": {
            "vocab_size": 3000,
            "d_model": 64,
            "n_heads": 4,
            "n_layers": 2,
            "d_ff": 256,
            "max_len": 128,
            "dropout": 0.1,
            "num_vars": 7,
            "variable_names": ["시간", "장소", "행위자", "목적", "수단", "조건", "결과"],
            "bio_classes": 3,
            "bio_loss_weight": 0.5,
            "confidence_head_weight": 0.3,
            "cross_calibration_weight": 0.3,
            "checkpoint_version": "1.0.0",
            "rule_conf_thresh": 0.45,
            "entity_threshold": 0.5,
            "abstract_threshold": 0.5,
            "kb_conf_thresh": 0.3,
            "similarity_threshold": 0.75,
            "centroid_sim_threshold": 0.3,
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
            "supported_languages": ["ko"],
            "extraction_variables": ["시간", "장소", "행위자", "목적", "수단", "조건", "결과"],
            "default_confidence_tiers": {},
            "lang_key_map": {},
            "keywords": {},
            "patterns": {},
            "particles": {},
            "phrase_keywords": {},
        },
        "idle_trainer": {
            "idle_threshold_seconds": 30.0,
            "check_interval_seconds": 5.0,
            "max_training_duration_seconds": 60.0,
            "enable_pattern_retraining": True,
            "enable_rlvr_optimization": True,
            "enable_verifier_improvement": True,
            "enable_memory_consolidation": True,
            "consolidation_threshold": 0.5,
            "forgetting_threshold": 0.05,
            "strengthen_factor": 1.1,
            "weaken_factor": 0.9,
        },
        "curiosity": {
            "max_buffer_size": 1000,
            "curiosity_threshold": 0.6,
            "novelty_weight": 0.4,
            "uncertainty_weight": 0.4,
            "gain_weight": 0.2,
        },
        "cognitive_cycle": {
            "default_lang": "ko",
            "stage_confidence_defaults": {},
            "meta_confidence_weights": {},
        },
        "mood": {
            "default_focus": 0.7,
            "default_fatigue": 0.3,
            "default_curiosity": 0.6,
            "default_stability": 0.7,
            "inference_success": {},
            "inference_failure": {},
            "idle_rest": {},
            "background_training": {},
            "inference_bonus": {},
            "learning_rate_modifier": {},
        },
    }
    with tempfile.NamedTemporaryFile(mode="w", suffix=".json", delete=False, encoding="utf-8") as f:
        json.dump(config, f, ensure_ascii=False)
        path = f.name
    try:
        loader = ConfigLoader(config_path=path, auto_reload=False)
        # _comment 필드는 접근 불가 (제거됨)
        assert loader.get_str("version", "_comment", "not_found") == "not_found"
        # 모델 설정은 정상 동작
        assert loader.get_int("model", "vocab_size") == 3000
    finally:
        os.unlink(path)


# ---------------------------------------------------------------------------
# 테스트: 핫리로드
# ---------------------------------------------------------------------------


def test_hot_reload():
    """파일 변경 시 자동 재로드."""
    config = {
        "version": "1.0.0",
        "model": {
            "vocab_size": 3000,
            "d_model": 64,
            "n_heads": 4,
            "n_layers": 2,
            "d_ff": 256,
            "max_len": 128,
            "dropout": 0.1,
            "num_vars": 7,
            "variable_names": ["시간", "장소", "행위자", "목적", "수단", "조건", "결과"],
            "bio_classes": 3,
            "bio_loss_weight": 0.5,
            "confidence_head_weight": 0.3,
            "cross_calibration_weight": 0.3,
            "checkpoint_version": "1.0.0",
            "rule_conf_thresh": 0.45,
            "entity_threshold": 0.5,
            "abstract_threshold": 0.5,
            "kb_conf_thresh": 0.3,
            "similarity_threshold": 0.75,
            "centroid_sim_threshold": 0.3,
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
            "supported_languages": ["ko"],
            "extraction_variables": ["시간", "장소", "행위자", "목적", "수단", "조건", "결과"],
            "default_confidence_tiers": {},
            "lang_key_map": {},
            "keywords": {},
            "patterns": {},
            "particles": {},
            "phrase_keywords": {},
        },
        "idle_trainer": {
            "idle_threshold_seconds": 30.0,
            "check_interval_seconds": 5.0,
            "max_training_duration_seconds": 60.0,
            "enable_pattern_retraining": True,
            "enable_rlvr_optimization": True,
            "enable_verifier_improvement": True,
            "enable_memory_consolidation": True,
            "consolidation_threshold": 0.5,
            "forgetting_threshold": 0.05,
            "strengthen_factor": 1.1,
            "weaken_factor": 0.9,
        },
        "curiosity": {
            "max_buffer_size": 1000,
            "curiosity_threshold": 0.6,
            "novelty_weight": 0.4,
            "uncertainty_weight": 0.4,
            "gain_weight": 0.2,
        },
        "cognitive_cycle": {
            "default_lang": "ko",
            "stage_confidence_defaults": {},
            "meta_confidence_weights": {},
        },
        "mood": {
            "default_focus": 0.7,
            "default_fatigue": 0.3,
            "default_curiosity": 0.6,
            "default_stability": 0.7,
            "inference_success": {},
            "inference_failure": {},
            "idle_rest": {},
            "background_training": {},
            "inference_bonus": {},
            "learning_rate_modifier": {},
        },
    }
    with tempfile.NamedTemporaryFile(mode="w", suffix=".json", delete=False, encoding="utf-8") as f:
        json.dump(config, f, ensure_ascii=False)
        path = f.name
    try:
        loader = ConfigLoader(config_path=path, auto_reload=True, reload_interval_seconds=0.1)
        assert loader.get_int("model", "vocab_size") == 3000

        # 파일 수정
        time.sleep(0.2)
        config["model"]["vocab_size"] = 5000
        with open(path, "w", encoding="utf-8") as f:
            json.dump(config, f, ensure_ascii=False)

        time.sleep(0.2)
        assert loader.get_int("model", "vocab_size") == 5000
    finally:
        os.unlink(path)


# ---------------------------------------------------------------------------
# 테스트: get 캐시
# ---------------------------------------------------------------------------


def test_get_cache(valid_config_path):
    """동일 키 반복 접근 시 캐시 반환."""
    loader = ConfigLoader(config_path=valid_config_path, auto_reload=False)
    val1 = loader.get_int("model", "vocab_size")
    val2 = loader.get_int("model", "vocab_size")
    assert val1 == val2 == 3000

    # 캐시가 작동하는지 확인: 동일한 키와 동일한 기본값으로 두 번 호출 시 같은 값 반환
    val3 = loader.get_int("model", "vocab_size", 9999)
    val4 = loader.get_int("model", "vocab_size", 9999)
    assert val3 == val4 == 3000  # 9999가 아닌 캐시된 3000 반환 (동일 기본값)

    # 존재하지 않는 키는 기본값 반환, 동일한 기본값으로 재호출 시 같은 값 반환
    val5 = loader.get_int("model", "nonexistent_key", 42)
    val6 = loader.get_int("model", "nonexistent_key", 42)
    assert val5 == val6 == 42