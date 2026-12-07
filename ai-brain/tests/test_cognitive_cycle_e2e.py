#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
인지 사이클 8단계 E2E 검증 테스트

인지 사이클 8단계가 저랭크 효율적 신경망 모델과 함께
엔드투엔드로 정상 작동하는지 검증한다.

검증 항목:
  1. 8단계 전체 실행 (문제 인식 → 결과 분석)
  2. 모순 탐지 → 모순 해결 파이프라인
  3. 저랭크 신경망 모델 연동 (효율적 모델)
  4. 단계별 신뢰도 범위 및 메타신뢰도
  5. 오케스트레이터 파이프라인 연동 (인지 사이클 + 신경망 추론)
  6. 인간-컴퓨터 협업 시나리오 (피드백 루프 연동)

모든 테스트는 CPU-only 환경에서 실행 가능해야 한다.
"""

from __future__ import annotations

import json
import os
import tempfile
from pathlib import Path

import pytest
import torch

from brain_engine.brain_orchestrator import BrainOrchestrator, PipelineResult
from brain_engine.config_loader import ConfigLoader
from brain_engine.cognitive_cycle import (
    CognitiveCycleEngine,
    CycleResult,
    StageResult,
    create_cognitive_cycle_engine,
)
from brain_engine.efficient_layers import LowRankLinear, EfficientFeedForward
from brain_engine.hybrid_strategy import HybridStrategy
from brain_engine.logical_reasoner import LogicalReasoner
from brain_engine.model import HybridConfig, HybridRuleNeuralModel


# ---------------------------------------------------------------------------
# 픽스처: 효율적 저랭크 모델 + ConfigLoader
# ---------------------------------------------------------------------------


@pytest.fixture
def efficient_model_and_loader():
    """효율적 저랭크 모델과 ConfigLoader를 생성한다."""
    config = {
        "version": "2.0.0",
        "model": {
            "vocab_size": 4000,
            "d_model": 128,
            "n_heads": 4,
            "n_layers": 4,
            "d_ff": 256,
            "max_len": 256,
            "dropout": 0.1,
            "num_vars": 7,
            "variable_names": ["시간", "장소", "행위자", "목적", "수단", "조건", "결과"],
            "bio_classes": 3,
            "bio_loss_weight": 0.5,
            "confidence_head_weight": 0.3,
            "cross_calibration_weight": 0.3,
            "checkpoint_version": "2.0.0",
            "rule_conf_thresh": 0.45,
            "entity_threshold": 0.5,
            "abstract_threshold": 0.5,
            "kb_conf_thresh": 0.3,
            "similarity_threshold": 0.75,
            "centroid_sim_threshold": 0.3,
            "use_compact_index": False,
            "nli_classes": 3,
            "low_rank_factorization": True,
            "ffn_rank": 64,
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
    config_obj = HybridConfig(config_loader=loader)
    model = HybridRuleNeuralModel(config=config_obj, config_loader=loader)
    yield model, loader
    os.unlink(path)


# ---------------------------------------------------------------------------
# 1. 인지 사이클 8단계 전체 실행 검증
# ---------------------------------------------------------------------------


def test_cognitive_cycle_8stages_execute(efficient_model_and_loader):
    """인지 사이클 8단계가 모두 실행되어야 한다."""
    model, config_loader = efficient_model_and_loader
    engine = create_cognitive_cycle_engine(
        model, lang="ko",
        brain_state=model.brain_state, config_loader=config_loader,
    )

    result = engine.run_cycle(
        "오늘 학교에서 공부하는 학생이 문제를 해결해야 합니다",
        lang="ko",
    )

    assert isinstance(result, CycleResult)
    assert result.success is True
    assert result.cycle_id is not None
    assert result.problem_text == "오늘 학교에서 공부하는 학생이 문제를 해결해야 합니다"
    assert result.lang == "ko"
    assert result.total_time_ms > 0
    assert result.final_confidence > 0

    # 8단계 모두 실행됨
    assert len(result.stages) == 8
    expected_stages = [
        "문제 인식", "해결 방법 분석", "프로세스 설계", "데이터 수집",
        "분석", "모순 분석", "모순 해결", "결과 분석",
    ]
    actual_stages = [s.stage_name for s in result.stages]
    assert actual_stages == expected_stages


def test_cognitive_cycle_stage_confidence_range(efficient_model_and_loader):
    """모든 단계의 신뢰도가 0~1 범위 내에 있어야 한다."""
    model, config_loader = efficient_model_and_loader
    engine = create_cognitive_cycle_engine(
        model, lang="ko",
        brain_state=model.brain_state, config_loader=config_loader,
    )

    result = engine.run_cycle("테스트 문제", lang="ko")

    for stage in result.stages:
        assert 0.0 <= stage.confidence <= 1.0, (
            f"단계 '{stage.stage_name}'의 신뢰도가 범위를 벗어남: {stage.confidence}"
        )


def test_cognitive_cycle_meta_confidence(efficient_model_and_loader):
    """메타신뢰도가 결과에 포함되어야 한다."""
    model, config_loader = efficient_model_and_loader
    engine = create_cognitive_cycle_engine(
        model, lang="ko",
        brain_state=model.brain_state, config_loader=config_loader,
    )

    result = engine.run_cycle("테스트 문제", lang="ko")

    final_stage = result.stages[-1]
    assert "meta_confidence" in final_stage.metadata
    assert 0.0 <= final_stage.metadata["meta_confidence"] <= 1.0


# ---------------------------------------------------------------------------
# 2. 모순 탐지 → 모순 해결 파이프라인 검증
# ---------------------------------------------------------------------------


def test_contradiction_detection_and_resolution_with_text(efficient_model_and_loader):
    """입력 텍스트에 반대어 쌍이 있을 때 모순 분석과 해결이 실행되어야 한다."""
    model, config_loader = efficient_model_and_loader
    engine = create_cognitive_cycle_engine(
        model, lang="ko",
        brain_state=model.brain_state, config_loader=config_loader,
    )

    # 모순이 포함된 한국어 텍스트 (성공했다 vs 실패했다 - 반대어 쌍)
    result = engine.run_cycle(
        "오늘 회의는 성공했다. 하지만 오늘 회의는 실패했다.",
        lang="ko",
    )

    assert result.success is True
    assert len(result.stages) == 8

    # 모순 분석 단계 (6단계, 인덱스 5)
    contra_stage = result.stages[5]
    assert contra_stage.stage_name == "모순 분석"
    # 텍스트 기반 모순 탐지로 감지되어야 함
    contra_count = contra_stage.metadata.get("contradiction_count", 0)
    assert contra_count >= 1, (
        f"텍스트 기반 모순이 감지되지 않음: {contra_stage.metadata}"
    )
    assert "contradictions" in contra_stage.metadata

    # 모순 해결 단계 (7단계, 인덱스 6)
    resolution_stage = result.stages[6]
    assert resolution_stage.stage_name == "모순 해결"
    res_count = resolution_stage.metadata.get("resolution_count", 0)
    assert res_count >= 1, (
        f"모순 해결이 수행되지 않음: {resolution_stage.metadata}"
    )
    assert "resolutions" in resolution_stage.metadata

    # 결과 분석 단계 (8단계, 인덱스 7)
    result_stage = result.stages[7]
    assert result_stage.stage_name == "결과 분석"
    assert "final_result" in result_stage.metadata
    assert result_stage.metadata["final_result"] != ""


def test_contradiction_detection_kb_based(efficient_model_and_loader):
    """KB에 동일한 의미적 키(예: '장소')를 가진 충돌 데이터가 있을 때 모순이 감지되어야 한다."""
    model, config_loader = efficient_model_and_loader
    engine = create_cognitive_cycle_engine(
        model, lang="ko",
        brain_state=model.brain_state, config_loader=config_loader,
    )

    kb = engine.kb
    from brain_engine.quantized_knowledge_base import KnowledgeFragment

    # 동일한 의미적 키("장소")를 가진 충돌 데이터 등록
    # 태그에 "장소"를 포함해야 _extract_semantic_key가 "장소"를 반환함
    frag_a = KnowledgeFragment(
        id="frag_place_a",
        type="data_source",
        content="학교",
        confidence=0.8,
        source="test",
        tags={"장소", "학교", "ko", "data_source"},
    )
    frag_b = KnowledgeFragment(
        id="frag_place_b",
        type="data_source",
        content="도서관",
        confidence=0.7,
        source="test",
        tags={"장소", "도서관", "ko", "data_source"},
    )
    kb.add_fragment(frag_a, source_text="테스트 모순 입력")
    kb.add_fragment(frag_b, source_text="테스트 모순 입력")

    # "장소" 단독 단어가 포함된 입력으로 검색 (역색인 exact 매칭용)
    result = engine.run_cycle(
        "장소 학교 도서관",
        lang="ko",
    )

    assert result.success is True
    assert len(result.stages) == 8

    # 모순 분석 단계 (6단계, 인덱스 5)
    contra_stage = result.stages[5]
    assert contra_stage.stage_name == "모순 분석"
    # KB 기반 모순 탐지로 감지되어야 함 (동일 semantic_key "장소", 서로 다른 값)
    contra_count = contra_stage.metadata.get("contradiction_count", 0)
    assert contra_count >= 1, (
        f"KB 기반 모순이 감지되지 않음: {contra_stage.metadata}"
    )
    assert "contradictions" in contra_stage.metadata

    # 모순 해결 단계 (7단계, 인덱스 6)
    resolution_stage = result.stages[6]
    assert resolution_stage.stage_name == "모순 해결"
    res_count = resolution_stage.metadata.get("resolution_count", 0)
    assert res_count >= 1, (
        f"모순 해결이 수행되지 않음: {resolution_stage.metadata}"
    )
    assert "resolutions" in resolution_stage.metadata

    # 결과 분석 단계 (8단계, 인덱스 7)
    result_stage = result.stages[7]
    assert result_stage.stage_name == "결과 분석"
    assert "final_result" in result_stage.metadata
    assert result_stage.metadata["final_result"] != ""


def test_logical_reasoner_text_contradiction_detection(efficient_model_and_loader):
    """LogicalReasoner의 텍스트 기반 모순 탐지가 반대어 쌍으로 작동해야 한다."""
    model, config_loader = efficient_model_and_loader
    reasoner = LogicalReasoner(config_loader=config_loader)

    test_cases = [
        ("오늘 회의는 성공했다", "오늘 회의는 실패했다"),
        ("참이다", "거짓이다"),
        ("가능하다", "불가능하다"),
    ]

    for stmt_a, stmt_b in test_cases:
        contradictions = reasoner.detect_contradictions([stmt_a, stmt_b])
        assert len(contradictions) >= 1, (
            f"텍스트 모순 탐지 실패: '{stmt_a}' vs '{stmt_b}'"
        )
        assert contradictions[0].confidence > 0
        assert "반대어" in contradictions[0].reason or "부정" in contradictions[0].reason


def test_no_contradiction_passes_cleanly(efficient_model_and_loader):
    """모순이 없는 입력은 깨끗하게 통과해야 한다."""
    model, config_loader = efficient_model_and_loader
    engine = create_cognitive_cycle_engine(
        model, lang="ko",
        brain_state=model.brain_state, config_loader=config_loader,
    )

    result = engine.run_cycle(
        "학생이 도서관에서 책을 읽는다.",
        lang="ko",
    )

    assert result.success is True
    assert len(result.stages) == 8

    # 모순이 없으면 contradiction_count는 0이거나 resolutions도 0
    contra_stage = result.stages[5]
    assert contra_stage.metadata.get("contradiction_count", 0) == 0

    resolution_stage = result.stages[6]
    assert resolution_stage.metadata.get("resolution_count", 0) == 0


def test_no_contradiction_passes_cleanly(efficient_model_and_loader):
    """모순이 없는 입력은 깨끗하게 통과해야 한다."""
    model, config_loader = efficient_model_and_loader
    engine = create_cognitive_cycle_engine(
        model, lang="ko",
        brain_state=model.brain_state, config_loader=config_loader,
    )

    result = engine.run_cycle(
        "학생이 도서관에서 책을 읽는다.",
        lang="ko",
    )

    assert result.success is True
    assert len(result.stages) == 8

    # 모순이 없으면 contradiction_count는 0이거나 resolutions도 0
    contra_stage = result.stages[5]
    assert contra_stage.metadata.get("contradiction_count", 0) == 0

    resolution_stage = result.stages[6]
    assert resolution_stage.metadata.get("resolution_count", 0) == 0


# ---------------------------------------------------------------------------
# 3. 저랭크 신경망 모델 연동 검증
# ---------------------------------------------------------------------------


def test_low_rank_linear_parameter_efficiency():
    """저랭크 선형 계층이 파라미터 수를 감소시켜야 한다."""
    d_in, d_out, rank = 128, 256, 64

    full = torch.nn.Linear(d_in, d_out)
    low_rank = LowRankLinear(d_in, d_out, rank)

    full_params = sum(p.numel() for p in full.parameters())
    low_rank_params = sum(p.numel() for p in low_rank.parameters())

    assert low_rank_params < full_params
    reduction = (1 - low_rank_params / full_params) * 100
    print(f"  저랭크 파라미터 감소: {full_params:,} → {low_rank_params:,} ({reduction:.1f}% 감소)")


def test_efficient_feed_forward_forward(efficient_model_and_loader):
    """저랭크 FFN이 정상 forward를 수행해야 한다."""
    model, _ = efficient_model_and_loader

    # 모델의 인코더가 저랭크 FFN을 사용하는지 확인
    assert model.config.low_rank_factorization is True
    assert model.config.ffn_rank == 64

    # 인코더 forward 통과
    input_ids = torch.tensor([[1, 2, 3, 4, 5]], dtype=torch.long)
    mask = torch.tensor([[1, 1, 1, 1, 1]], dtype=torch.long)

    model.eval()
    with torch.no_grad():
        output = model(input_ids, mask, texts=["테스트"], langs=["ko"])

    assert "nli_logits" in output
    assert "sentiment_logits" in output
    assert "pooled" in output
    assert output["nli_logits"].shape == (1, 3)
    assert output["pooled"].shape == (1, 128)


def test_efficient_model_param_count(efficient_model_and_loader):
    """효율적 모델 파라미터 수가 200만 개 이하여야 한다 (CPU 친화적)."""
    model, _ = efficient_model_and_loader
    count = model.get_param_count()
    assert count["total"] < 2_000_000, f"파라미터 수가 너무 많음: {count['total']:,}"
    print(f"  효율적 모델 파라미터: {count['total']:,}개")


# ---------------------------------------------------------------------------
# 4. 오케스트레이터 파이프라인 연동 (인지 사이클 + 신경망 추론)
# ---------------------------------------------------------------------------


def test_orchestrator_pipeline_with_cognitive_cycle(efficient_model_and_loader):
    """오케스트레이터 전체 파이프라인이 인지 사이클과 신경망 모델을 연동해야 한다."""
    model, config_loader = efficient_model_and_loader

    # 인지 사이클 엔진 생성 및 바인딩
    engine = create_cognitive_cycle_engine(
        model, lang="ko",
        brain_state=model.brain_state, config_loader=config_loader,
    )

    orch = BrainOrchestrator(
        config_loader=config_loader,
        enable_persistence=False,
    )
    orch.bind_cognitive_cycle_engine(engine)
    orch.bind_neural_model(model)

    result = orch.run_full_pipeline(
        problem_text="오늘 회의는 성공했다",
        lang="ko",
        use_external_tools=False,
    )

    assert isinstance(result, PipelineResult)
    assert result.context.session_id is not None
    assert result.context.problem_text == "오늘 회의는 성공했다"
    assert isinstance(result.overall_success, bool)

    # 인지 사이클 결과가 포함되어야 함
    assert "cognitive_cycle" in result.context.results or \
           "cognitive_cycle_error" in result.context.results

    # 신경망 추론 결과가 포함되어야 함
    assert "neural_inference" in result.context.results or \
           "neural_inference_error" in result.context.results


def test_orchestrator_pipeline_contradiction_input(efficient_model_and_loader):
    """모순이 포함된 입력으로 오케스트레이터 파이프라인이 정상 동작해야 한다.

    모순 탐지는 인지 사이클 6단계(모순 분석)에서 KB 기반으로 수행됨.
    입력 텍스트만으로는 KB에 충돌 데이터가 없으므로 모순이 감지되지 않을 수 있음.
    """
    model, config_loader = efficient_model_and_loader

    engine = create_cognitive_cycle_engine(
        model, lang="ko",
        brain_state=model.brain_state, config_loader=config_loader,
    )

    orch = BrainOrchestrator(
        config_loader=config_loader,
        enable_persistence=False,
    )
    orch.bind_cognitive_cycle_engine(engine)
    orch.bind_neural_model(model)

    result = orch.run_full_pipeline(
        problem_text="오늘 회의는 성공했다. 하지만 오늘 회의는 실패했다.",
        lang="ko",
        use_external_tools=False,
    )

    assert isinstance(result, PipelineResult)
    assert result.context.session_id is not None
    assert isinstance(result.overall_success, bool)

    # 인지 사이클이 성공해야 함 (모순이 없어도 파이프라인은 정상 동작)
    cc_result = result.context.results.get("cognitive_cycle", {})
    assert cc_result.get("success") is True, \
        f"인지 사이클 실패: {cc_result} or error: {result.context.results.get('cognitive_cycle_error')}"

    # 신경망 추론 결과도 포함되어야 함
    assert "neural_inference" in result.context.results or \
           "neural_inference_error" in result.context.results

    # 메타인지 평가도 포함되어야 함
    assert result.metacognition_assessment is not None


# ---------------------------------------------------------------------------
# 5. 인간-컴퓨터 협업 시나리오 (피드백 루프 연동)
# ---------------------------------------------------------------------------


def test_human_feedback_triggers_retrain_signal(efficient_model_and_loader):
    """인간 피드백이 온라인 러너의 재학습 신호를 트리거해야 한다."""
    model, config_loader = efficient_model_and_loader

    orch = BrainOrchestrator(
        config_loader=config_loader,
        enable_persistence=False,
    )

    # 파이프라인 실행
    result = orch.run_full_pipeline(
        problem_text="학생이 도서관에서 책을 읽는다",
        lang="ko",
    )

    # 인간 피드백 제출
    feedback_id = orch.submit_human_feedback(
        output_id=f"output_{result.context.session_id}",
        rating=4.0,
        accuracy_rating=4.0,
        context="e2e_human_feedback_test",
    )

    assert feedback_id is not None
    assert feedback_id.startswith("fb_")

    # 온라인 러너에 보상이 기록되었는지 확인
    signal = orch.online_learner.get_neural_adaptation_signal()
    assert signal["total_attempts"] >= 1
    assert "should_retrain" in signal


# ---------------------------------------------------------------------------
# 6. 저랭크 모델 + 인지 사이클 통합 검증
# ---------------------------------------------------------------------------


def test_low_rank_model_with_cognitive_cycle_end_to_end(efficient_model_and_loader):
    """저랭크 모델의 출력과 인지 사이클 결과가 통합되어야 한다."""
    model, config_loader = efficient_model_and_loader

    # 저랭크 모델 forward
    input_ids = torch.tensor([[1, 2, 3, 4, 5]], dtype=torch.long)
    mask = torch.tensor([[1, 1, 1, 1, 1]], dtype=torch.long)

    model.eval()
    with torch.no_grad():
        neural_output = model(input_ids, mask, texts=["테스트"], langs=["ko"])

    # 인지 사이클 실행
    engine = create_cognitive_cycle_engine(
        model, lang="ko",
        brain_state=model.brain_state, config_loader=config_loader,
    )
    cycle_result = engine.run_cycle("테스트 문제", lang="ko")

    # 두 결과 모두 유효해야 함
    assert neural_output["nli_logits"].shape == (1, 3)
    assert cycle_result.success is True
    assert cycle_result.final_confidence > 0

    # 모델 파라미터 수 확인 (효율성)
    param_count = model.get_param_count()
    assert param_count["total"] < 2_000_000

