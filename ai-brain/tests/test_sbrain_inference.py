#!/usr/bin/env python3
"""
.sbrain 기반 추론 엔진 테스트
"""

from __future__ import annotations

import struct
from pathlib import Path

import pytest
import torch
import torch.nn as nn

from brain_engine.sbrain_inference import (
    BLOCK_SIZE,
    SbrainInferenceEngine,
    dequantize_int4_block,
    dequantize_int8_block,
    dequantize_weight_bytes,
    load_sbrain_model,
    load_sbrain_weights,
    restore_state_dict,
)
from scripts.sbrain_tool import SbrainError, write_sbrain

# ---------------------------------------------------------------------------
# 픽스처
# ---------------------------------------------------------------------------


@pytest.fixture
def sample_sbrain(tmp_path: Path) -> Path:
    """테스트용 .sbrain 파일을 생성한다."""
    metadata = {
        "format": "SynapseBrain-v1",
        "version": 1,
        "bits": 4,
        "block_size": BLOCK_SIZE,
        "created_at": "2026-12-08 10:00 UTC",
        "total_params": 8,
        "quant_method": "block_symmetric_int4",
        "model_name": "test_model",
        "model_type": "test",
        "tensor_infos": [
            {
                "name": "layer1.weight",
                "shape": [2, 4],
                "dtype": "torch.float32",
                "numel": 8,
                "offset": 0,
                "length": 20,  # 1 블록 INT4 = 20 바이트
            }
        ],
    }
    # 8개 가중치 (1 블록) INT4 니블 패킹
    scale = struct.pack("<f", 1.0)
    # 8개 값: [0.5, -0.5, 1.0, -1.0, 0.0, 0.0, 0.0, 0.0]
    # INT4 양자화 (scale=1.0): [4, -4, 7, -7, 0, 0, 0, 0]
    # 니블 (값+8): [12, 4, 15, 1, 8, 8, 8, 8]
    # 패킹: [12<<4|4, 15<<4|1, 8<<4|8, 8<<4|8] = [0xC4, 0xF1, 0x88, 0x88] * 4 = 16 bytes
    nibbles = bytes([0xC4, 0xF1, 0x88, 0x88] * 4)  # 16 바이트
    weight_bytes = scale + nibbles  # 20 바이트

    sbrain_path = tmp_path / "test.sbrain"
    write_sbrain(sbrain_path, metadata, weight_bytes)
    return sbrain_path


@pytest.fixture
def sample_sbrain_int8(tmp_path: Path) -> Path:
    """테스트용 INT8 .sbrain 파일을 생성한다."""
    metadata = {
        "format": "SynapseBrain-v1",
        "version": 1,
        "bits": 8,
        "block_size": BLOCK_SIZE,
        "created_at": "2026-12-08 10:00 UTC",
        "total_params": 8,
        "quant_method": "block_symmetric_int8",
        "model_name": "test_model_int8",
        "model_type": "test",
        "tensor_infos": [
            {
                "name": "layer1.weight",
                "shape": [2, 4],
                "dtype": "torch.float32",
                "numel": 8,
                "offset": 0,
                "length": 36,  # 1 블록 INT8 = 36 바이트
            }
        ],
    }
    # 8개 가중치 (1 블록) INT8
    scale = struct.pack("<f", 2.0)
    # int8 값: [1, -1, 2, -2, 0, 0, 0, 0] → scale 2.0 → [2, -2, 4, -4, 0, ...]
    int8_vals = struct.pack("<8b", 1, -1, 2, -2, 0, 0, 0, 0)
    weight_bytes = scale + int8_vals + b"\x00" * 24  # 36 바이트 (8개 int8 + 24개 패딩)

    sbrain_path = tmp_path / "test_int8.sbrain"
    write_sbrain(sbrain_path, metadata, weight_bytes)
    return sbrain_path


# ---------------------------------------------------------------------------
# 디퀀타이즈 테스트
# ---------------------------------------------------------------------------


def test_dequantize_int4_block() -> None:
    """INT4 블록 디퀀타이즈."""
    scale = struct.pack("<f", 1.0)
    # 니블: [12, 4, 15, 1, 8, 8, 8, 8] → 값: [4, -4, 7, -7, 0, 0, 0, 0]
    nibbles = bytes([0xC4, 0xF1, 0x88, 0x88])
    values = dequantize_int4_block(scale, nibbles)
    assert len(values) == 8
    assert values[0] == 4.0
    assert values[1] == -4.0
    assert values[2] == 7.0
    assert values[3] == -7.0
    assert values[4] == 0.0


def test_dequantize_int8_block() -> None:
    """INT8 블록 디퀀타이즈."""
    scale = struct.pack("<f", 2.0)
    int8_vals = struct.pack("<8b", 1, -1, 2, -2, 0, 0, 0, 0)
    # 32 바이트로 패딩 (나머지 24개는 0)
    int8_bytes = int8_vals + b"\x00" * 24
    values = dequantize_int8_block(scale, int8_bytes)
    assert len(values) == 32
    assert values[0] == 2.0
    assert values[1] == -2.0
    assert values[2] == 4.0
    assert values[3] == -4.0
    assert values[4] == 0.0


def test_dequantize_weight_bytes_int4() -> None:
    """INT4 가중치 바이트 디퀀타이즈."""
    scale = struct.pack("<f", 1.0)
    nibbles = bytes([0xC4, 0xF1, 0x88, 0x88] * 4)  # 16 바이트
    encoded = scale + nibbles  # 20 바이트
    values = dequantize_weight_bytes(encoded, bits=4, numel=8)
    assert len(values) == 8
    assert values[0] == 4.0
    assert values[1] == -4.0


def test_dequantize_weight_bytes_int8() -> None:
    """INT8 가중치 바이트 디퀀타이즈."""
    scale = struct.pack("<f", 2.0)
    int8_vals = struct.pack("<8b", 1, -1, 2, -2, 0, 0, 0, 0)
    int8_bytes = int8_vals + b"\x00" * 24
    encoded = scale + int8_bytes  # 36 바이트
    values = dequantize_weight_bytes(encoded, bits=8, numel=8)
    assert len(values) == 8
    assert values[0] == 2.0
    assert values[1] == -2.0


def test_dequantize_weight_bytes_unsupported_bits() -> None:
    """지원하지 않는 비트 수."""
    with pytest.raises(SbrainError):
        dequantize_weight_bytes(b"\x00" * 20, bits=16, numel=8)


# ---------------------------------------------------------------------------
# 가중치 로드 테스트
# ---------------------------------------------------------------------------


def test_load_sbrain_weights(sample_sbrain: Path) -> None:
    """.sbrain 가중치 로드."""
    data = load_sbrain_weights(sample_sbrain)
    assert "metadata" in data
    assert "tensor_infos" in data
    assert "weight_bytes" in data
    assert data["metadata"]["bits"] == 4
    assert len(data["tensor_infos"]) == 1


def test_load_sbrain_weights_nonexistent() -> None:
    """존재하지 않는 파일."""
    with pytest.raises(FileNotFoundError):
        load_sbrain_weights(Path("/nonexistent/file.sbrain"))


def test_restore_state_dict(sample_sbrain: Path) -> None:
    """state_dict 복원."""
    sbrain_data = load_sbrain_weights(sample_sbrain)
    state_dict = restore_state_dict(sbrain_data)
    assert "layer1.weight" in state_dict
    assert state_dict["layer1.weight"].shape == torch.Size([2, 4])
    assert state_dict["layer1.weight"].dtype == torch.float32


# ---------------------------------------------------------------------------
# 추론 엔진 테스트
# ---------------------------------------------------------------------------


def test_sbrain_inference_engine_init(sample_sbrain: Path) -> None:
    """추론 엔진 초기화."""
    engine = SbrainInferenceEngine(sample_sbrain)
    assert engine.bits == 4
    assert engine.block_size == BLOCK_SIZE
    assert engine.model_name == "test_model"
    assert engine.model_type == "test"
    assert engine.total_params == 8


def test_sbrain_inference_engine_get_info(sample_sbrain: Path) -> None:
    """엔진 정보 반환."""
    engine = SbrainInferenceEngine(sample_sbrain)
    info = engine.get_info()
    assert info["bits"] == 4
    assert info["model_name"] == "test_model"
    assert info["tensor_count"] == 1


def test_sbrain_inference_engine_get_state_dict(sample_sbrain: Path) -> None:
    """state_dict 반환."""
    engine = SbrainInferenceEngine(sample_sbrain)
    state_dict = engine.get_state_dict()
    assert "layer1.weight" in state_dict
    assert state_dict["layer1.weight"].shape == torch.Size([2, 4])


def test_sbrain_inference_engine_load_into_model(sample_sbrain: Path) -> None:
    """모델에 가중치 로드."""
    model = nn.Linear(4, 2)
    engine = SbrainInferenceEngine(sample_sbrain)
    engine.load_into_model(model, strict=False)
    model.eval()

    # 추론 테스트
    with torch.no_grad():
        output = model(torch.tensor([[1.0, 0.0, 0.0, 0.0]]))
    assert output.shape == torch.Size([1, 2])


def test_load_sbrain_model_convenience(sample_sbrain: Path) -> None:
    """편의 함수 load_sbrain_model 테스트."""
    model = nn.Linear(4, 2)
    loaded_model, info = load_sbrain_model(sample_sbrain, model, strict=False)
    assert loaded_model is model
    assert info["bits"] == 4


def test_sbrain_inference_engine_int8(sample_sbrain_int8: Path) -> None:
    """INT8 추론 엔진."""
    engine = SbrainInferenceEngine(sample_sbrain_int8)
    assert engine.bits == 8
    state_dict = engine.get_state_dict()
    assert "layer1.weight" in state_dict


# ---------------------------------------------------------------------------
# 실제 .sbrain 파일 테스트
# ---------------------------------------------------------------------------


def test_load_existing_sbrain_files() -> None:
    """기존 .sbrain 파일들이 로드되는지 확인."""
    models_dir = Path("models")
    sbrain_files = sorted(models_dir.glob("*.sbrain"))
    assert len(sbrain_files) > 0

    for path in sbrain_files:
        engine = SbrainInferenceEngine(path)
        info = engine.get_info()
        assert info["bits"] in (4, 8)
        # 기존 v4 파일은 tensor_infos가 없을 수 있음 (v1 신규 파일은 있음)
        _ = engine.get_state_dict()
        # state_dict는 항상 반환되어야 함 (빈 경우도 허용)


def test_sbrain_inference_engine_info_fields(sample_sbrain: Path) -> None:
    """엔진 정보에 모든 필드가 포함되는지 확인."""
    engine = SbrainInferenceEngine(sample_sbrain)
    info = engine.get_info()
    required_keys = [
        "sbrain_path", "format", "version", "bits", "block_size",
        "model_name", "model_type", "total_params", "quant_method",
        "created_at", "tensor_count",
    ]
    for key in required_keys:
        assert key in info, f"정보에 '{key}' 필드가 누락됨"


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
