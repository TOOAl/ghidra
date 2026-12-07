#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
양자화된 효율적 모델 E2E 검증 테스트

양자화된 모델과 ONNX 모델이 인지 사이클 및 오케스트레이터와 함께
정상 작동하는지 검증한다.

모든 테스트는 CPU-only 환경에서 실행 가능해야 한다.
"""

from __future__ import annotations

import json
import os
import tempfile
from pathlib import Path

import pytest
import torch

from brain_engine.config_loader import ConfigLoader
from brain_engine.cognitive_cycle import create_cognitive_cycle_engine
from brain_engine.model import HybridConfig, HybridRuleNeuralModel


# ---------------------------------------------------------------------------
# 픽스처
# ---------------------------------------------------------------------------


@pytest.fixture
def quantized_model_and_loader():
    """양자화된 효율적 모델과 ConfigLoader를 생성한다."""
    config_loader = ConfigLoader(
        config_path="config/brain_config.json", auto_reload=False
    )
    config = HybridConfig(
        config_loader=config_loader,
        d_model=128,
        n_heads=4,
        n_layers=4,
        d_ff=256,
        max_len=256,
        dropout=0.1,
        low_rank_factorization=True,
        ffn_rank=64,
    )
    model = HybridRuleNeuralModel(config=config, config_loader=config_loader)

    quantized_path = Path("models/korean_encoder_efficient_quantized.pt")
    if quantized_path.exists():
        ckpt = torch.load(quantized_path, map_location="cpu")
        state_dict = ckpt["state_dict"]
        scales = ckpt.get("quantization_scales", {})
        restored_state = {}
        for name, tensor in state_dict.items():
            if tensor.dtype == torch.int8:
                scale = scales.get(name, 1.0)
                restored_state[name] = tensor.float() * scale
            else:
                restored_state[name] = tensor
        restored_state = {
            k: v for k, v in restored_state.items() if k != "_extra_state"
        }
        model.load_state_dict(restored_state)
    else:
        pytest.skip("양자화된 모델 파일이 없습니다. quantize_efficient_model.py를 먼저 실행하세요.")

    model.eval()
    yield model, config_loader, config


# ---------------------------------------------------------------------------
# 1. 양자화된 모델 로드 및 forward 검증
# ---------------------------------------------------------------------------


def test_quantized_model_forward(quantized_model_and_loader):
    """양자화된 모델이 forward를 정상 수행해야 한다."""
    model, config_loader, config = quantized_model_and_loader

    input_ids = torch.tensor([[1, 2, 3, 4, 5]], dtype=torch.long)
    mask = torch.tensor([[1, 1, 1, 1, 1]], dtype=torch.long)

    with torch.no_grad():
        output = model(input_ids, mask, texts=["테스트"], langs=["ko"])

    assert "nli_logits" in output
    assert "sentiment_logits" in output
    assert "pooled" in output
    assert output["nli_logits"].shape == (1, 3)
    assert output["pooled"].shape == (1, 128)


def test_quantized_model_param_count(quantized_model_and_loader):
    """양자화된 모델 파라미터 수가 원본과 동일해야 한다."""
    model, _, _ = quantized_model_and_loader
    count = model.get_param_count()
    assert count["total"] == 1_500_779


def test_quantized_model_serialization(quantized_model_and_loader):
    """양자화된 모델이 저장·불러오기 무결성을 유지해야 한다."""
    model, config_loader, config = quantized_model_and_loader

    state_dict = {k: v for k, v in model.state_dict().items() if k != "_extra_state"}

    model2 = HybridRuleNeuralModel(config=config, config_loader=config_loader)
    model2.load_state_dict(state_dict)
    model2.eval()

    input_ids = torch.tensor([[1, 2, 3, 4, 5]], dtype=torch.long)
    mask = torch.tensor([[1, 1, 1, 1, 1]], dtype=torch.long)

    with torch.no_grad():
        out1 = model(input_ids, mask)
        out2 = model2(input_ids, mask)

    assert torch.allclose(out1["nli_logits"], out2["nli_logits"], atol=1e-4)


# ---------------------------------------------------------------------------
# 2. 양자화된 모델 + 인지 사이클 E2E 검증
# ---------------------------------------------------------------------------


def test_quantized_model_with_cognitive_cycle(quantized_model_and_loader):
    """양자화된 모델이 인지 사이클과 함께 정상 작동해야 한다."""
    model, config_loader, config = quantized_model_and_loader

    engine = create_cognitive_cycle_engine(
        model, lang="ko",
        brain_state=model.brain_state, config_loader=config_loader,
    )

    result = engine.run_cycle(
        "오늘 회의는 성공했다. 하지만 오늘 회의는 실패했다.",
        lang="ko",
    )

    assert result.success is True
    assert len(result.stages) == 8
    assert result.final_confidence > 0

    # 모순 분석 단계에서 반대어 쌍 감지
    contra_stage = result.stages[5]
    assert contra_stage.metadata.get("contradiction_count", 0) >= 1


def test_quantized_model_cognitive_cycle_no_contradiction(quantized_model_and_loader):
    """양자화된 모델이 모순 없는 입력도 정상 처리해야 한다."""
    model, config_loader, config = quantized_model_and_loader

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
    contra_stage = result.stages[5]
    assert contra_stage.metadata.get("contradiction_count", 0) == 0


# ---------------------------------------------------------------------------
# 3. 양자화 결과 파일 검증
# ---------------------------------------------------------------------------


def test_quantization_result_file():
    """양자화 결과 JSON 파일이 존재하고 유효해야 한다."""
    result_path = Path("data/evaluation/results/quantization_result.json")
    if not result_path.exists():
        pytest.skip("양자화 결과 파일이 없습니다. quantize_efficient_model.py를 먼저 실행하세요.")

    with open(result_path, "r", encoding="utf-8") as f:
        result = json.load(f)

    assert "comparison" in result
    assert "original" in result
    assert "quantized" in result

    # 모델 크기 감소가 있어야 함
    size_reduction = result["comparison"]["size_reduction_percent"]
    assert size_reduction > 50, f"모델 크기 감소가 50% 미만: {size_reduction}%"

    # 양자화된 모델이 더 작아야 함
    orig_size = result["original"]["size_mb"]
    quant_size = result["quantized"]["size_mb"]
    assert quant_size < orig_size, f"양자화 모델이 더 큼: {quant_size} vs {orig_size}"


# ---------------------------------------------------------------------------
# 4. ONNX 모델 검증
# ---------------------------------------------------------------------------


def test_onnx_model_exists():
    """ONNX 모델 파일이 존재해야 한다."""
    onnx_path = Path("models/korean_encoder_efficient_quantized.onnx")
    if not onnx_path.exists():
        pytest.skip("ONNX 모델 파일이 없습니다. export_onnx_efficient.py를 먼저 실행하세요.")

    assert onnx_path.stat().st_size > 0
    # ONNX 모델은 매우 작아야 함 (양자화 + 경량 모델)
    size_mb = onnx_path.stat().st_size / (1024 * 1024)
    assert size_mb < 5.0, f"ONNX 모델 크기가 너무 큼: {size_mb:.2f} MB"


def test_onnx_export_result_file():
    """ONNX export 결과 JSON 파일이 존재하고 유효해야 한다."""
    result_path = Path("data/evaluation/results/onnx_export_result.json")
    if not result_path.exists():
        pytest.skip("ONNX export 결과 파일이 없습니다. export_onnx_efficient.py를 먼저 실행하세요.")

    with open(result_path, "r", encoding="utf-8") as f:
        result = json.load(f)

    assert "export" in result
    assert result["export"]["onnx_size_mb"] > 0
    assert result["verification"].get("output_shapes_match") is True

