"""
단위 테스트: SocialInteractionManager (사회적 상호작용)

검증 항목:
  - 매니저 생성 (config_loader 필수)
  - 에이전트 등록
  - 메시지 추가/조회
  - 신뢰도 행렬
  - 공유 패턴
"""

from __future__ import annotations

import json
import tempfile
import os

import pytest

from brain_engine.config_loader import ConfigLoader
from brain_engine.state import BrainState
from brain_engine.social import SocialInteractionManager, AgentProfile, Message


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
# 테스트: 데이터 클래스
# ---------------------------------------------------------------------------


def test_agent_profile_creation():
    """AgentProfile 생성."""
    profile = AgentProfile(
        agent_id="agent1",
        name="테스트 에이전트",
        specialization="general",
    )
    assert profile.agent_id == "agent1"
    assert profile.name == "테스트 에이전트"
    assert profile.specialization == "general"
    assert profile.reputation == 0.5
    assert profile.trust_score == 0.5


def test_message_creation():
    """Message 생성."""
    msg = Message(
        message_id="msg1",
        sender_id="agent1",
        receiver_id="agent2",
        content="안녕하세요",
        message_type="knowledge_share",
    )
    assert msg.message_id == "msg1"
    assert msg.sender_id == "agent1"
    assert msg.receiver_id == "agent2"
    assert msg.content == "안녕하세요"
    assert msg.read is False


# ---------------------------------------------------------------------------
# 테스트: SocialInteractionManager 생성
# ---------------------------------------------------------------------------


def test_social_manager_creation(config_loader):
    """SocialInteractionManager 정상 생성."""
    brain_state = BrainState()
    manager = SocialInteractionManager(
        brain_state=brain_state,
        config_loader=config_loader,
    )
    assert manager is not None
    assert manager.brain_state is brain_state
    assert manager.config_loader is config_loader