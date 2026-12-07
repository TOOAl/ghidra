#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
인간-컴퓨터 협업 E2E 검증 테스트

api_server.py의 협업 엔드포인트(/collaborate, /collaborate/uncertainty,
/adaptation/auto-retrain)가 정상 작동하는지 검증한다.

모든 테스트는 CPU-only 환경에서 실행 가능해야 하며,
FastAPI TestClient를 사용하여 서버를 실제로 띄우지 않고 테스트한다.
"""

from __future__ import annotations

import json
import os
import tempfile
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))

from api_server import app, _get_orchestrator, _load_model
from brain_engine.auth import auth_store, generate_api_key, ROLE_USER, ROLE_ADMIN
from brain_engine.config_loader import ConfigLoader
from brain_engine.model import HybridConfig, HybridRuleNeuralModel
from brain_engine.brain_orchestrator import BrainOrchestrator
from brain_engine.cognitive_cycle import create_cognitive_cycle_engine


# ---------------------------------------------------------------------------
# 픽스처
# ---------------------------------------------------------------------------


@pytest.fixture
def efficient_config_loader():
    """협업 테스트용 효율적 모델 ConfigLoader."""
    config = {
        "version": "2.0.0",
        "model": {
            "vocab_size": 4000, "d_model": 128, "n_heads": 4, "n_layers": 4,
            "d_ff": 256, "max_len": 256, "dropout": 0.1, "num_vars": 7,
            "variable_names": ["시간", "장소", "행위자", "목적", "수단", "조건", "결과"],
            "bio_classes": 3, "bio_loss_weight": 0.5, "confidence_head_weight": 0.3,
            "cross_calibration_weight": 0.3, "checkpoint_version": "2.0.0",
            "rule_conf_thresh": 0.45, "entity_threshold": 0.5,
            "abstract_threshold": 0.5, "kb_conf_thresh": 0.3,
            "similarity_threshold": 0.75, "centroid_sim_threshold": 0.3,
            "use_compact_index": False, "nli_classes": 3,
            "low_rank_factorization": True, "ffn_rank": 64,
        },
        "static_verifier": {
            "enabled": True, "min_confidence_threshold": 0.3,
            "negation_penalty": 0.3, "hypothesis_penalty": 0.5,
            "format_mismatch_penalty": 0.4, "cross_variable_penalty": 0.5,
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
            "stage_confidence_defaults": {
                "문제 인식": 0.9, "해결 방법 분석": 0.3, "프로세스 설계": 0.85,
                "데이터 수집": 0.8, "분석": 0.8, "모순 분석": 0.7,
                "모순 해결": 1.0, "결과 분석": 0.3,
            },
            "meta_confidence_weights": {
                "avg_confidence": 0.35, "consistency": 0.25,
                "late_stage_strength": 0.25, "monotonicity": 0.15,
            },
        },
        "mood": {
            "default_focus": 0.7, "default_fatigue": 0.3, "default_curiosity": 0.6,
            "default_stability": 0.7, "inference_success": {},
            "inference_failure": {}, "idle_rest": {},
            "background_training": {}, "inference_bonus": {},
            "learning_rate_modifier": {},
        },
    }
    with tempfile.NamedTemporaryFile(mode="w", suffix=".json", delete=False, encoding="utf-8") as f:
        json.dump(config, f, ensure_ascii=False)
        path = f.name
    loader = ConfigLoader(config_path=path, auto_reload=False)
    yield loader
    os.unlink(path)


@pytest.fixture
def efficient_model_and_orchestrator(efficient_config_loader):
    """효율적 모델과 오케스트레이터를 생성한다."""
    config = HybridConfig(config_loader=efficient_config_loader)
    model = HybridRuleNeuralModel(config=config, config_loader=efficient_config_loader)

    engine = create_cognitive_cycle_engine(
        model, lang="ko",
        brain_state=model.brain_state, config_loader=efficient_config_loader,
    )

    orch = BrainOrchestrator(
        config_loader=efficient_config_loader,
        enable_persistence=False,
    )
    orch.bind_cognitive_cycle_engine(engine)
    orch.bind_neural_model(model)

    yield model, orch


@pytest.fixture
def auth_token():
    """테스트용 인증 토큰을 발급한다 (일반 사용자)."""
    auth_store.register_user("test_user", role=ROLE_USER)
    return auth_store.issue_token("test_user", role=ROLE_USER)


@pytest.fixture
def admin_token():
    """테스트용 인증 토큰을 발급한다 (관리자)."""
    auth_store.register_user("test_admin", role=ROLE_ADMIN)
    return auth_store.issue_token("test_admin", role=ROLE_ADMIN)


@pytest.fixture
def auth_headers(auth_token):
    """인증 헤더를 반환한다."""
    return {"Authorization": f"Bearer {auth_token}"}


@pytest.fixture
def admin_auth_headers(admin_token):
    """관리자 인증 헤더를 반환한다."""
    return {"Authorization": f"Bearer {admin_token}"}


@pytest.fixture
def client():
    """FastAPI TestClient."""
    return TestClient(app)


# ---------------------------------------------------------------------------
# 1. /collaborate 엔드포인트 테스트
# ---------------------------------------------------------------------------


def test_collaborate_basic(client, auth_headers, efficient_model_and_orchestrator):
    """기본 협업 요청이 정상 처리되어야 한다."""
    model, orch = efficient_model_and_orchestrator

    # 오케스트레이터를 앱의 전역 객체로 주입
    import api_server
    api_server._orchestrator = orch

    response = client.post("/collaborate", json={
        "problem_text": "오늘 회의는 성공했다",
        "lang": "ko",
    }, headers=auth_headers)

    assert response.status_code == 200
    data = response.json()
    assert data["session_id"] is not None
    assert data["output_id"] is not None
    assert len(data["brain_proposal"]) == 8  # 8단계
    assert data["final_result"] != ""
    assert 0.0 <= data["confidence"] <= 1.0
    assert 0.0 <= data["meta_confidence"] <= 1.0
    assert isinstance(data["uncertainty_areas"], list)
    assert isinstance(data["contradictions"], list)
    assert data["human_correction_applied"] is False
    assert data["feedback_id"] is None
    assert "retrain_needed" in data
    assert "adaptation_signal" in data


def test_collaborate_with_human_correction(client, auth_headers, efficient_model_and_orchestrator):
    """인간 수정 사항이 포함된 협업 요청이 정상 처리되어야 한다."""
    model, orch = efficient_model_and_orchestrator

    import api_server
    api_server._orchestrator = orch

    response = client.post("/collaborate", json={
        "problem_text": "오늘 회의는 성공했다",
        "lang": "ko",
        "human_correction": "오늘 회의는 성공적으로 끝났다",
        "user_id": "test_user",
    }, headers=auth_headers)

    assert response.status_code == 200
    data = response.json()
    assert data["human_correction_applied"] is True
    assert data["feedback_id"] is not None
    assert data["feedback_id"].startswith("fb_")


def test_collaborate_contradiction_input(client, auth_headers, efficient_model_and_orchestrator):
    """모순이 포함된 입력으로 협업 요청이 정상 처리되어야 한다."""
    model, orch = efficient_model_and_orchestrator

    import api_server
    api_server._orchestrator = orch

    response = client.post("/collaborate", json={
        "problem_text": "오늘 회의는 성공했다. 하지만 오늘 회의는 실패했다.",
        "lang": "ko",
    }, headers=auth_headers)

    assert response.status_code == 200
    data = response.json()
    assert data["session_id"] is not None
    assert data["final_result"] != ""
    # 모순이 탐지되어야 함 (인지 사이클 6단계, 텍스트 기반 모순 탐지)
    assert len(data["uncertainty_areas"]) >= 1, (
        f"모순 관련 불확실성 영역이 탐지되지 않음: {data['uncertainty_areas']}"
    )
    # 모순 정보가 포함되어야 함
    assert isinstance(data["contradictions"], list)


# ---------------------------------------------------------------------------
# 2. /collaborate/uncertainty 엔드포인트 테스트
# ---------------------------------------------------------------------------


def test_collaborate_uncertainty(client, auth_headers, efficient_model_and_orchestrator):
    """불확실성 영역 조회가 정상 작동해야 한다."""
    model, orch = efficient_model_and_orchestrator

    import api_server
    api_server._orchestrator = orch

    response = client.post("/collaborate/uncertainty", json={
        "problem_text": "오늘 회의는 성공했다. 하지만 오늘 회의는 실패했다.",
        "lang": "ko",
    }, headers=auth_headers)

    assert response.status_code == 200
    data = response.json()
    assert data["problem_text"] == "오늘 회의는 성공했다. 하지만 오늘 회의는 실패했다."
    assert isinstance(data["uncertainty_areas"], list)
    assert 0.0 <= data["overall_confidence"] <= 1.0
    assert isinstance(data["needs_human_review"], bool)


# ---------------------------------------------------------------------------
# 3. /adaptation/auto-retrain 엔드포인트 테스트
# ---------------------------------------------------------------------------


def test_adaptation_auto_retrain(client, admin_auth_headers, efficient_model_and_orchestrator):
    """자동 재학습 엔드포인트가 정상 작동해야 한다."""
    model, orch = efficient_model_and_orchestrator

    import api_server
    api_server._orchestrator = orch

    response = client.post("/adaptation/auto-retrain", json={
        "force": False,
    }, headers=admin_auth_headers)

    assert response.status_code == 200
    data = response.json()
    assert "should_retrain" in data
    assert "signal" in data
    assert "retrain_scheduled" in data
    assert "message" in data
    assert isinstance(data["should_retrain"], bool)


def test_adaptation_auto_retrain_force(client, admin_auth_headers, efficient_model_and_orchestrator):
    """강제 재학습 요청이 정상 처리되어야 한다."""
    model, orch = efficient_model_and_orchestrator

    import api_server
    api_server._orchestrator = orch

    response = client.post("/adaptation/auto-retrain", json={
        "force": True,
    }, headers=admin_auth_headers)

    assert response.status_code == 200
    data = response.json()
    assert data["should_retrain"] is True
    assert data["retrain_scheduled"] is True


# ---------------------------------------------------------------------------
# 4. 협업 피드백 루프 테스트 (인간 피드백 → 재학습 신호)
# ---------------------------------------------------------------------------


def test_collaboration_feedback_triggers_retrain_signal(
    client, auth_headers, efficient_model_and_orchestrator
):
    """협업 피드백이 온라인 러너의 재학습 신호를 트리거해야 한다."""
    model, orch = efficient_model_and_orchestrator

    import api_server
    api_server._orchestrator = orch

    # 협업 요청 실행
    response = client.post("/collaborate", json={
        "problem_text": "학생이 도서관에서 책을 읽는다",
        "lang": "ko",
    }, headers=auth_headers)
    assert response.status_code == 200
    data = response.json()

    # 적응 신호 확인
    signal = data["adaptation_signal"]
    assert "should_retrain" in signal
    assert "total_attempts" in signal
    assert "avg_reward" in signal
    assert signal["total_attempts"] >= 1


# ---------------------------------------------------------------------------
# 5. 협업 + 인지 사이클 통합 테스트
# ---------------------------------------------------------------------------


def test_collaborate_integrates_cognitive_cycle(client, auth_headers, efficient_model_and_orchestrator):
    """협업 엔드포인트가 인지 사이클 8단계를 포함해야 한다."""
    model, orch = efficient_model_and_orchestrator

    import api_server
    api_server._orchestrator = orch

    response = client.post("/collaborate", json={
        "problem_text": "학생이 도서관에서 책을 읽는다",
        "lang": "ko",
    }, headers=auth_headers)

    assert response.status_code == 200
    data = response.json()

    # 8단계 모두 포함되어야 함
    assert len(data["brain_proposal"]) == 8
    stage_names = [p["stage_name"] for p in data["brain_proposal"]]
    expected = [
        "문제 인식", "해결 방법 분석", "프로세스 설계", "데이터 수집",
        "분석", "모순 분석", "모순 해결", "결과 분석",
    ]
    assert stage_names == expected
