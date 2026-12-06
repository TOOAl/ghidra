"""
단위 테스트: CuriosityEngine (호기심 기반 탐색)

검증 항목:
  - 엔진 생성 (config_loader 필수)
  - 호기심 아이템 추가
  - 호기심 점수 계산
  - 아이템 해결 표시
"""

from __future__ import annotations

import json
import tempfile
import os

import pytest

from brain_engine.config_loader import ConfigLoader
from brain_engine.state import BrainState, CuriosityItemRecord
from brain_engine.curiosity import CuriosityEngine, CuriosityItem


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
        "curiosity": {
            "max_buffer_size": 1000, "curiosity_threshold": 0.6,
            "novelty_weight": 0.4, "uncertainty_weight": 0.4, "gain_weight": 0.2,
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
# 테스트: CuriosityEngine 생성
# ---------------------------------------------------------------------------


def test_curiosity_engine_creation(config_loader):
    """CuriosityEngine 정상 생성."""
    brain_state = BrainState()
    engine = CuriosityEngine(
        brain_state=brain_state,
        config_loader=config_loader,
        curiosity_threshold=0.6,
    )
    assert engine is not None
    assert engine.brain_state is brain_state
    assert engine.config_loader is config_loader


def test_curiosity_item_creation():
    """CuriosityItem 생성."""
    item = CuriosityItem(
        text="테스트 텍스트",
        lang="ko",
        curiosity_score=0.8,
        timestamp=1000.0,
        source="test",
    )
    assert item.text == "테스트 텍스트"
    assert item.lang == "ko"
    assert item.curiosity_score == 0.8
    assert item.resolved is False
    assert item.exploration_count == 0


def test_curiosity_item_to_record():
    """CuriosityItem.to_record() 변환."""
    item = CuriosityItem(
        text="테스트",
        lang="ko",
        curiosity_score=0.7,
        timestamp=1000.0,
        source="test",
    )
    record = item.to_record()
    assert isinstance(record, CuriosityItemRecord)
    assert record.text == "테스트"
    assert record.curiosity_score == 0.7
    assert record.resolved is False