"""
단위 테스트: CognitiveCycleEngine (인지 사이클 엔진)

검증 항목:
  - 엔진 생성 (create_cognitive_cycle_engine)
  - 8단계 사이클 실행
  - StageResult 생성 및 필드 검증
  - CycleResult 생성 및 필드 검증
  - 단계별 신뢰도 값 검증
  - 메타인지 가중치
"""

from __future__ import annotations

import json
import tempfile
import os

import pytest

from brain_engine.config_loader import ConfigLoader
from brain_engine.model import HybridConfig, HybridRuleNeuralModel
from brain_engine.cognitive_cycle import (
    CognitiveCycleEngine,
    CycleResult,
    StageResult,
    create_cognitive_cycle_engine,
)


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
# 테스트: 엔진 생성
# ---------------------------------------------------------------------------


def test_create_cognitive_cycle_engine(model):
    """인지 사이클 엔진 생성."""
    model_instance, config_loader = model
    engine = create_cognitive_cycle_engine(
        model_instance, lang="ko",
        brain_state=model_instance.brain_state, config_loader=config_loader,
    )
    assert engine is not None
    assert engine.extractor is model_instance.rule_extractor
    assert engine.generalizer is model_instance.rule_generalizer
    assert engine.verifier is model_instance.static_verifier
    assert engine.lang == "ko"
    assert engine.config_loader is config_loader
    assert engine.brain_state is model_instance.brain_state


# ---------------------------------------------------------------------------
# 테스트: StageResult
# ---------------------------------------------------------------------------


def test_stage_result_creation():
    """StageResult 생성."""
    stage = StageResult(
        stage_name="문제 인식",
        stage_type="problem",
        confidence=0.9,
        reasoning="테스트 문제 인식",
    )
    assert stage.stage_name == "문제 인식"
    assert stage.stage_type == "problem"
    assert stage.confidence == 0.9
    assert stage.reasoning == "테스트 문제 인식"
    assert stage.fragment_ids == []
    assert stage.extracted_entities == {}


# ---------------------------------------------------------------------------
# 테스트: CycleResult
# ---------------------------------------------------------------------------


def test_cycle_result_creation():
    """CycleResult 생성."""
    result = CycleResult(
        problem_text="테스트 문제",
        lang="ko",
        cycle_id="test-123",
        success=True,
        final_confidence=0.85,
        total_time_ms=100.0,
    )
    assert result.problem_text == "테스트 문제"
    assert result.lang == "ko"
    assert result.cycle_id == "test-123"
    assert result.success is True
    assert result.final_confidence == 0.85
    assert result.total_time_ms == 100.0
    assert result.stages == []


# ---------------------------------------------------------------------------
# 테스트: 사이클 실행
# ---------------------------------------------------------------------------


def test_run_cycle_success(model):
    """인지 사이클 8단계 실행 성공."""
    model_instance, config_loader = model
    engine = create_cognitive_cycle_engine(
        model_instance, lang="ko",
        brain_state=model_instance.brain_state, config_loader=config_loader,
    )
    result = engine.run_cycle("오늘 학교에서 공부하는 학생이 문제를 해결해야 합니다", lang="ko")

    assert result.success is True
    assert result.final_confidence > 0
    assert len(result.stages) == 8  # 8단계 모두 실행
    assert result.cycle_id is not None
    assert result.total_time_ms > 0


def test_run_cycle_stages(model):
    """8단계 이름 검증."""
    model_instance, config_loader = model
    engine = create_cognitive_cycle_engine(
        model_instance, lang="ko",
        brain_state=model_instance.brain_state, config_loader=config_loader,
    )
    result = engine.run_cycle("테스트 문제", lang="ko")

    expected_stages = [
        "문제 인식", "해결 방법 분석", "프로세스 설계", "데이터 수집",
        "분석", "모순 분석", "모순 해결", "결과 분석",
    ]
    actual_stages = [s.stage_name for s in result.stages]
    assert actual_stages == expected_stages


def test_run_cycle_confidence_range(model):
    """모든 단계의 신뢰도가 0~1 범위 내에 있음."""
    model_instance, config_loader = model
    engine = create_cognitive_cycle_engine(
        model_instance, lang="ko",
        brain_state=model_instance.brain_state, config_loader=config_loader,
    )
    result = engine.run_cycle("테스트 문제", lang="ko")

    for stage in result.stages:
        assert 0.0 <= stage.confidence <= 1.0, f"단계 '{stage.stage_name}'의 신뢰도가 범위를 벗어남: {stage.confidence}"