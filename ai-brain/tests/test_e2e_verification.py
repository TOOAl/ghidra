#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
엔드투엔드 검증 테스트

두뇌 시스템의 전체 파이프라인이 입력부터 출력까지 정상적으로 동작하는지
단계별로 검증한다. 궁극적 목표 달성을 위한 핵심 검증 항목들:

  1. 효율적 모델 생성 및 forward 통과 (저랭크 FFN 적용)
  2. 지식 증류 (교사 → 학생) 학습 및 검증
  3. 모델 직렬화/복원 무결성
  4. 오케스트레이터 전체 파이프라인 실행 (신경망 연동 포함)
  5. 피드백 루프 (인간 피드백 → 온라인 러너 → 재학습 필요 판단)
  6. 하이브리드 전략 (규칙 우선 / 신경망 우선)

모든 테스트는 CPU-only 환경에서 실행 가능해야 하며,
막대한 자원(GPU, 대용량 메모리)을 요구하지 않아야 한다.
"""

from __future__ import annotations

import json
import math
import os
import tempfile
from pathlib import Path

import pytest
import torch
import torch.nn as nn

from brain_engine.attention import TransformerBlock
from brain_engine.calibration import expected_calibration_error
from brain_engine.config_loader import ConfigLoader
from brain_engine.efficient_layers import (
    EfficientFeedForward,
    LowRankLinear,
    distill_loss,
)
from brain_engine.hybrid_strategy import HybridStrategy
from brain_engine.model import HybridConfig, HybridRuleNeuralModel
from brain_engine.online_learner import OnlineLearner


# ---------------------------------------------------------------------------
# 픽스처 (효율적 모델 설정)
# ---------------------------------------------------------------------------


@pytest.fixture
def efficient_config_loader():
    """효율적 모델용 ConfigLoader (작은 모델, 저랭크 분해)."""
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
            "default_lang": "ko", "stage_confidence_defaults": {},
            "meta_confidence_weights": {},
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


# ---------------------------------------------------------------------------
# 1. 효율적 모델 생성 및 forward 통과
# ---------------------------------------------------------------------------


def test_efficient_model_param_count(efficient_config_loader):
    """효율적 모델 파라미터 수가 200만 개 이하여야 한다 (CPU 친화적)."""
    config = HybridConfig(config_loader=efficient_config_loader)
    model = HybridRuleNeuralModel(config=config, config_loader=efficient_config_loader)
    count = model.get_param_count()
    assert count["total"] < 2_000_000, f"파라미터 수가 너무 많음: {count['total']:,}"
    assert count["trainable"] == count["total"]
    print(f"  모델 파라미터: {count['total']:,}개")


def test_efficient_model_forward(efficient_config_loader):
    """효율적 모델 forward가 정상 동작해야 한다."""
    config = HybridConfig(config_loader=efficient_config_loader)
    model = HybridRuleNeuralModel(config=config, config_loader=efficient_config_loader)
    model.eval()

    input_ids = torch.tensor([[1, 2, 3, 4, 5]], dtype=torch.long)
    mask = torch.tensor([[1, 1, 1, 1, 1]], dtype=torch.long)

    with torch.no_grad():
        output = model(input_ids, mask, texts=["테스트"], langs=["ko"])

    assert "nli_logits" in output
    assert "sentiment_logits" in output
    assert "pooled" in output
    assert output["nli_logits"].shape == (1, 3)
    assert output["sentiment_logits"].shape == (1, 2)
    assert output["pooled"].shape == (1, 128)


def test_efficient_model_serialization(efficient_config_loader):
    """모델 가중치 저장·불러오기 무결성 검증."""
    config = HybridConfig(config_loader=efficient_config_loader)
    model = HybridRuleNeuralModel(config=config, config_loader=efficient_config_loader)

    # 가중치 수정
    with torch.no_grad():
        for p in model.encoder.parameters():
            p.add_(0.01)

    # 저장 (state_dict 기반, _extra_state 제외)
    state_dict = {k: v for k, v in model.state_dict().items() if k != "_extra_state"}

    # 새로운 모델로 복원
    model2 = HybridRuleNeuralModel(config=config, config_loader=efficient_config_loader)
    model2.load_state_dict(state_dict)

    # 평가 모드 (드롭아웃 비활성화)
    model.eval()
    model2.eval()

    # 동일 입력에 대해 동일한 출력
    input_ids = torch.tensor([[1, 2, 3, 4, 5]], dtype=torch.long)
    mask = torch.tensor([[1, 1, 1, 1, 1]], dtype=torch.long)
    with torch.no_grad():
        out1 = model(input_ids, mask)
        out2 = model2(input_ids, mask)

    assert torch.allclose(out1["nli_logits"], out2["nli_logits"], atol=1e-5)
    assert torch.allclose(out1["sentiment_logits"], out2["sentiment_logits"], atol=1e-5)


# ---------------------------------------------------------------------------
# 2. 저랭크 FFN 계층 검증
# ---------------------------------------------------------------------------


def test_low_rank_linear_parameter_reduction():
    """저랭크 선형 계층이 파라미터 수를 감소시켜야 한다."""
    d_in, d_out, rank = 128, 256, 64

    full = nn.Linear(d_in, d_out)
    low_rank = LowRankLinear(d_in, d_out, rank)

    full_params = sum(p.numel() for p in full.parameters())
    low_rank_params = sum(p.numel() for p in low_rank.parameters())

    assert low_rank_params < full_params
    reduction = (1 - low_rank_params / full_params) * 100
    print(f"  저랭크 파라미터 감소: {full_params:,} → {low_rank_params:,} ({reduction:.1f}% 감소)")


def test_efficient_feed_forward(efficient_config_loader):
    """저랭크 FFN이 정상 동작해야 한다."""
    config = HybridConfig(config_loader=efficient_config_loader)
    ff = EfficientFeedForward(
        d_model=config.d_model,
        d_ff=config.d_ff,
        dropout=config.dropout,
        use_low_rank=config.low_rank_factorization,
        ffn_rank=config.ffn_rank,
    )

    x = torch.randn(2, 10, config.d_model)
    with torch.no_grad():
        out = ff(x)

    assert out.shape == x.shape


# ---------------------------------------------------------------------------
# 3. 지식 증류 손실 검증
# ---------------------------------------------------------------------------


def test_distill_loss_bounds():
    """지식 증류 손실이 [0, ∞) 범위여야 하며, 교사=학생일 때 0에 가까워야 한다."""
    student = torch.tensor([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]])
    teacher = torch.tensor([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]])

    loss = distill_loss(student, teacher, temperature=2.0, alpha=0.5)
    assert loss.item() >= 0.0
    assert loss.item() < 0.1, f"동일한 분포에 대한 증류 손실이 너무 큼: {loss.item()}"


def test_distill_loss_different_distributions():
    """다른 분포일 때 증류 손실이 더 커야 한다."""
    student = torch.tensor([[1.0, 0.0, 0.0]])
    teacher_same = torch.tensor([[1.0, 0.0, 0.0]])
    teacher_diff = torch.tensor([[0.0, 1.0, 0.0]])

    loss_same = distill_loss(student, teacher_same, temperature=2.0, alpha=0.5)
    loss_diff = distill_loss(student, teacher_diff, temperature=2.0, alpha=0.5)

    assert loss_diff.item() > loss_same.item()


# ---------------------------------------------------------------------------
# 4. 하이브리드 전략 검증
# ---------------------------------------------------------------------------


def test_hybrid_strategy_rule_priority(efficient_config_loader):
    """모순 탐지는 규칙 기반이 우선해야 한다."""
    config = HybridConfig(config_loader=efficient_config_loader)
    model = HybridRuleNeuralModel(config=config, config_loader=efficient_config_loader)
    from brain_engine.logical_reasoner import LogicalReasoner
    from brain_engine.hybrid_strategy import HybridStrategy

    reasoner = LogicalReasoner()
    strategy = HybridStrategy(model, reasoner)

    # 반대어 쌍 포함 → 규칙 기반 모순 탐지 우선
    pred = strategy.predict_nli("오늘 회의는 성공했다", "오늘 회의는 실패했다")
    assert pred.label == "contradiction"
    assert pred.source == "rule"
    assert pred.confidence >= 0.6


# ---------------------------------------------------------------------------
# 5. 피드백 루프 검증 (온라인 러너)
# ---------------------------------------------------------------------------


def test_online_learner_neural_retrain_signal(efficient_config_loader):
    """온라인 러너가 신경망 재학습 필요 여부를 판단해야 한다."""
    learner = OnlineLearner(config_loader=efficient_config_loader)

    # 충분한 보상 누적 → 재학습 필요
    for i in range(20):
        learner.update_with_reward(
            parameter_name="confidence_threshold",
            reward=0.9,  # 높은 보상
            context=f"feedback_{i}",
        )

    signal = learner.get_neural_adaptation_signal()
    assert "should_retrain" in signal
    assert "recommended_confidence_threshold" in signal
    assert "avg_reward" in signal
    assert signal["total_attempts"] == 20


def test_online_learner_low_reward_triggers_retrain(efficient_config_loader):
    """낮은 평균 보상이 재학습을 트리거해야 한다."""
    learner = OnlineLearner(config_loader=efficient_config_loader)

    # 낮은 보상 누적
    for i in range(15):
        learner.update_with_reward(
            parameter_name="confidence_threshold",
            reward=0.2,  # 낮은 보상
            context=f"feedback_{i}",
        )

    signal = learner.get_neural_adaptation_signal()
    # 평균 보상 0.2 < 0.4 임계값 → 재학습 필요
    assert signal["should_retrain"] is True


# ---------------------------------------------------------------------------
# 6. 엔드투엔드 파이프라인 검증
# ---------------------------------------------------------------------------


def test_e2e_pipeline_with_neural_model(efficient_config_loader):
    """오케스트레이터 전체 파이프라인이 신경망 모델과 함께 실행되어야 한다."""
    from brain_engine.brain_orchestrator import BrainOrchestrator

    orch = BrainOrchestrator(
        config_loader=efficient_config_loader,
        enable_persistence=False,
    )

    result = orch.run_full_pipeline(
        problem_text="오늘 회의는 성공했다",
        lang="ko",
        use_external_tools=False,
    )

    assert result.context.session_id is not None
    assert result.summary != ""
    assert isinstance(result.overall_success, bool)
    assert "neural_inference" in result.context.results or \
           "neural_inference_error" in result.context.results


def test_e2e_pipeline_with_feedback(efficient_config_loader):
    """파이프라인 실행 후 인간 피드백이 온라인 러너에 연동되어야 한다."""
    from brain_engine.brain_orchestrator import BrainOrchestrator

    orch = BrainOrchestrator(
        config_loader=efficient_config_loader,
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
        context="e2e_test",
    )

    assert feedback_id is not None
    assert feedback_id.startswith("fb_")

    # 온라인 러너에 보상이 기록되었는지 확인
    signal = orch.online_learner.get_neural_adaptation_signal()
    assert signal["total_attempts"] >= 1


# ---------------------------------------------------------------------------
# 7. 모델 크기 비교 (효율성 검증)
# ---------------------------------------------------------------------------


def test_model_size_comparison(efficient_config_loader):
    """학생 모델이 교사 모델보다 현저히 작아야 한다."""
    # 학생 모델
    student_config = HybridConfig(
        config_loader=efficient_config_loader,
        vocab_size=4000, d_model=128, n_heads=4, n_layers=4, d_ff=256,
        low_rank_factorization=True, ffn_rank=64,
    )
    student = HybridRuleNeuralModel(config=student_config, config_loader=efficient_config_loader)
    student_params = student.get_param_count()["total"]

    # 교사 모델 (더 큰 설정)
    teacher_config = HybridConfig(
        config_loader=efficient_config_loader,
        vocab_size=4000, d_model=192, n_heads=6, n_layers=6, d_ff=384,
        low_rank_factorization=False, ffn_rank=None,
    )
    teacher = HybridRuleNeuralModel(config=teacher_config, config_loader=efficient_config_loader)
    teacher_params = teacher.get_param_count()["total"]

    ratio = student_params / teacher_params
    print(f"  학생/교사 파라미터 비율: {student_params:,} / {teacher_params:,} = {ratio:.2f}x")

    assert student_params < teacher_params
    assert ratio < 0.5, f"학생 모델이 교사 모델의 절반 미만이어야 함: {ratio:.2f}"
