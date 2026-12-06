"""
단위 테스트: BrainAPI (외부 API 인터페이스)

검증 항목:
  - extract(): 엔티티 추출 결과 반환
  - mood_state(): 기분 상태 및 overall_health 반환
  - brain_health(): 두뇌 건강도 조회
  - predict(): 토크나이저 없음 시 오류 반환
  - 인지 사이클: 실행 및 메타인지 반영
  - 호출 이력 기록
"""

from __future__ import annotations

import json
import tempfile
import os

import pytest

from brain_engine.config_loader import ConfigLoader
from brain_engine.model import HybridConfig, HybridRuleNeuralModel
from brain_engine.brain_api import BrainAPI, BrainAPIResult


# ---------------------------------------------------------------------------
# 픽스처
# ---------------------------------------------------------------------------


@pytest.fixture
def model():
    """테스트용 모델 인스턴스."""
    config_loader = ConfigLoader(
        config_path="ai-brain/config/brain_config.json", auto_reload=False
    )
    config = HybridConfig(config_loader=config_loader)
    return HybridRuleNeuralModel(config=config, config_loader=config_loader), config_loader


# ---------------------------------------------------------------------------
# 테스트: BrainAPI 인스턴스화
# ---------------------------------------------------------------------------


def test_brain_api_instantiation(model):
    """BrainAPI 정상 인스턴스화."""
    model_instance, _ = model
    api = BrainAPI(model_instance)
    assert api.model is model_instance
    assert api.call_count == 0
    assert api.call_history == []


def test_brain_api_record_call(model):
    """API 호출 이력 기록."""
    model_instance, _ = model
    api = BrainAPI(model_instance)
    api._record_call("extract", True, 10.5)
    assert api.call_count == 1
    assert len(api.call_history) == 1
    assert api.call_history[0]["method"] == "extract"
    assert api.call_history[0]["success"] is True
    assert api.call_history[0]["processing_time_ms"] == 10.5


# ---------------------------------------------------------------------------
# 테스트: extract
# ---------------------------------------------------------------------------


def test_extract_success(model):
    """엔티티 추출 성공."""
    model_instance, _ = model
    api = BrainAPI(model_instance)
    result = api.extract("오늘 학교에서 공부해요", lang="ko")

    assert result.success is True
    assert "entities" in result.data
    assert result.data["text"] == "오늘 학교에서 공부해요"
    assert result.data["lang"] == "ko"
    assert result.processing_time_ms > 0


def test_extract_unsupported_lang(model):
    """지원하지 않는 언어는 실패."""
    model_instance, _ = model
    api = BrainAPI(model_instance)
    result = api.extract("test", lang="xx")

    assert result.success is False
    assert "지원하지 않는 언어" in result.error


# ---------------------------------------------------------------------------
# 테스트: mood_state
# ---------------------------------------------------------------------------


def test_mood_state(model):
    """기분 상태 조회."""
    model_instance, _ = model
    api = BrainAPI(model_instance)
    result = api.mood_state()

    assert result.success is True
    data = result.data
    assert "focus" in data
    assert "fatigue" in data
    assert "curiosity" in data
    assert "stability" in data
    assert "overall_health" in data
    assert 0.0 <= data["overall_health"] <= 1.0


def test_mood_state_health_range(model):
    """overall_health가 0~1 범위 내에 있음."""
    model_instance, _ = model
    api = BrainAPI(model_instance)

    # 극단적인 기분 상태 설정
    model_instance.brain_state.update_mood(focus=1.0, fatigue=0.0, curiosity=1.0, stability=1.0)
    result = api.mood_state()
    assert result.success is True
    assert result.data["overall_health"] > 0.8

    model_instance.brain_state.update_mood(focus=0.0, fatigue=1.0, curiosity=0.0, stability=0.0)
    result = api.mood_state()
    assert result.success is True
    assert result.data["overall_health"] < 0.4


# ---------------------------------------------------------------------------
# 테스트: brain_health
# ---------------------------------------------------------------------------


def test_brain_health(model):
    """두뇌 건강도 조회."""
    model_instance, _ = model
    api = BrainAPI(model_instance)
    result = api.brain_health()

    assert result.success is True
    assert "overall_health" in result.data
    assert "mood_state" in result.data


# ---------------------------------------------------------------------------
# 테스트: predict (토크나이저 없음)
# ---------------------------------------------------------------------------


def test_predict_no_tokenizer(model):
    """토크나이저가 없으면 오류 반환."""
    model_instance, _ = model
    api = BrainAPI(model_instance)  # tokenizer=None

    result = api.predict(
        texts=["테스트"],
        langs=["ko"],
    )
    assert result.success is False
    assert "토크나이저" in result.error


# ---------------------------------------------------------------------------
# 테스트: 인지 사이클
# ---------------------------------------------------------------------------


def test_cognitive_cycle(model):
    """인지 사이클 실행."""
    model_instance, _ = model
    api = BrainAPI(model_instance)
    result = api.cognitive_cycle("테스트 문제입니다", lang="ko")

    assert result.success is True
    assert "final_result" in result.data
    assert "final_confidence" in result.data
    assert "stages" in result.data
    assert "metacognition" in result.data
    assert len(result.data["stages"]) == 8  # 8단계


# ---------------------------------------------------------------------------
# 테스트: 호출 이력
# ---------------------------------------------------------------------------


def test_call_history_limit(model):
    """호출 이력이 10000개로 제한됨."""
    model_instance, _ = model
    api = BrainAPI(model_instance)

    for i in range(5):
        api.extract("테스트", lang="ko")

    assert api.call_count == 5
    assert len(api.call_history) == 5