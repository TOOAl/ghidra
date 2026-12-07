#!/usr/bin/env python3
"""
Quantized 모델 → .sbrain 변환 파이프라인 테스트
"""

from __future__ import annotations

from pathlib import Path

import pytest
import torch

from scripts.export_sbrain import (
    BLOCK_SIZE,
    export_to_sbrain,
    flatten_weights,
    flatten_weights_int8,
    load_state_dict,
    quantize_tensor_int4,
    quantize_tensor_int8,
)
from scripts.sbrain_tool import SbrainError, read_sbrain, validate_sbrain

# ---------------------------------------------------------------------------
# 픽스처
# ---------------------------------------------------------------------------


@pytest.fixture
def simple_state_dict() -> dict[str, torch.Tensor]:
    """간단한 테스트용 state_dict."""
    return {
        "layer1.weight": torch.tensor([[0.1, -0.2, 0.3, -0.4], [0.5, -0.6, 0.7, -0.8]], dtype=torch.float32),
        "layer1.bias": torch.tensor([0.05, -0.05], dtype=torch.float32),
        "layer2.weight": torch.tensor([[1.0, 2.0, 3.0, 4.0, 5.0, 6.0]], dtype=torch.float32),
    }


@pytest.fixture
def tmp_pt_file(tmp_path: Path, simple_state_dict: dict[str, torch.Tensor]) -> Path:
    """임시 .pt 파일을 생성한다."""
    pt_path = tmp_path / "test_model.pt"
    torch.save(simple_state_dict, pt_path)
    return pt_path


# ---------------------------------------------------------------------------
# 양자화 함수 테스트
# ---------------------------------------------------------------------------


def test_quantize_tensor_int4_basic() -> None:
    """INT4 양자화 기본 기능."""
    weights = [0.1, -0.2, 0.3, -0.4, 0.5, -0.6, 0.7, -0.8] * 4  # 32개
    encoded, numel = quantize_tensor_int4(weights)
    assert numel == 32
    # 32개 가중치 = 1 블록 = 스케일(4) + 니블(16) = 20 바이트
    assert len(encoded) == 20


def test_quantize_tensor_int8_basic() -> None:
    """INT8 양자화 기본 기능."""
    weights = [0.1, -0.2, 0.3, -0.4, 0.5, -0.6, 0.7, -0.8] * 4  # 32개
    encoded, numel = quantize_tensor_int8(weights)
    assert numel == 32
    # 32개 가중치 = 1 블록 = 스케일(4) + int8(32) = 36 바이트
    assert len(encoded) == 36


def test_quantize_tensor_int4_padding() -> None:
    """INT4 양자화 시 블록 크기가 아닌 길이는 패딩된다."""
    weights = [0.1] * 10  # 10개 → 32개로 패딩
    encoded, numel = quantize_tensor_int4(weights)
    assert numel == 10
    assert len(encoded) == 20  # 1 블록


def test_quantize_tensor_int4_empty() -> None:
    """빈 가중치 리스트."""
    encoded, numel = quantize_tensor_int4([])
    assert numel == 0
    assert len(encoded) == 0


# ---------------------------------------------------------------------------
# 플래튼 테스트
# ---------------------------------------------------------------------------


def test_flatten_weights(simple_state_dict: dict[str, torch.Tensor]) -> None:
    """가중치 플래튼."""
    weight_bytes, tensor_infos = flatten_weights(simple_state_dict)
    assert len(weight_bytes) > 0
    assert len(tensor_infos) == 3  # layer1.weight, layer1.bias, layer2.weight

    # 오프셋이 누적되는지 확인
    offsets = [info["offset"] for info in tensor_infos]
    assert offsets == sorted(offsets)
    assert offsets[0] == 0

    # 각 텐서 정보 검증
    for info in tensor_infos:
        assert "name" in info
        assert "shape" in info
        assert "dtype" in info
        assert "numel" in info
        assert "offset" in info
        assert "length" in info
        assert info["length"] > 0


def test_flatten_weights_int8(simple_state_dict: dict[str, torch.Tensor]) -> None:
    """INT8 가중치 플래튼."""
    weight_bytes, tensor_infos = flatten_weights_int8(simple_state_dict)
    assert len(weight_bytes) > 0
    assert len(tensor_infos) == 3

    # INT4보다 INT8이 더 큰 크기여야 함 (같은 가중치에 대해)
    int4_bytes, _ = flatten_weights(simple_state_dict)
    assert len(weight_bytes) > len(int4_bytes)


# ---------------------------------------------------------------------------
# 변환 파이프라인 테스트
# ---------------------------------------------------------------------------


def test_export_to_sbrain_basic(tmp_path: Path, tmp_pt_file: Path) -> None:
    """기본 변환 기능."""
    output_path = tmp_path / "output.sbrain"
    result = export_to_sbrain(
        input_path=tmp_pt_file,
        output_path=output_path,
        bits=4,
        model_name="test_model",
        model_type="test",
    )

    assert output_path.exists()
    assert result["bits"] == 4
    assert result["model_name"] == "test_model"
    assert result["model_type"] == "test"
    assert result["total_params"] > 0
    assert result["tensor_count"] == 3
    assert result["compression_ratio"] > 0
    assert result["original_size_bytes"] > 0
    assert result["compressed_size_bytes"] > 0


def test_export_to_sbrain_int8(tmp_path: Path, tmp_pt_file: Path) -> None:
    """INT8 변환."""
    output_path = tmp_path / "output_int8.sbrain"
    result = export_to_sbrain(
        input_path=tmp_pt_file,
        output_path=output_path,
        bits=8,
    )
    assert result["bits"] == 8
    assert output_path.exists()


def test_export_to_sbrain_valid_sbrain(tmp_path: Path, tmp_pt_file: Path) -> None:
    """생성된 .sbrain 파일이 유효한지 검증."""
    output_path = tmp_path / "output.sbrain"
    export_to_sbrain(
        input_path=tmp_pt_file,
        output_path=output_path,
        bits=4,
    )

    # sbrain_tool로 읽기 및 검증
    meta, weights = read_sbrain(output_path)
    assert meta["format"] == "SynapseBrain-v1"
    assert meta["version"] == 1
    assert meta["bits"] == 4
    assert meta["block_size"] == BLOCK_SIZE
    assert meta["total_params"] > 0
    assert len(weights) > 0

    # 검증
    validation = validate_sbrain(output_path)
    assert validation["valid"] is True
    assert validation["errors"] == []


def test_export_to_sbrain_model_name_from_filename(tmp_path: Path, tmp_pt_file: Path) -> None:
    """모델 이름이 생략되면 입력 파일명을 사용한다."""
    output_path = tmp_path / "output.sbrain"
    export_to_sbrain(
        input_path=tmp_pt_file,
        output_path=output_path,
        bits=4,
    )
    meta, _ = read_sbrain(output_path)
    assert meta["model_name"] == "test_model"


def test_export_to_sbrain_nonexistent_input(tmp_path: Path) -> None:
    """존재하지 않는 입력 파일."""
    output_path = tmp_path / "output.sbrain"
    with pytest.raises(FileNotFoundError):
        export_to_sbrain(
            input_path=Path("/nonexistent/model.pt"),
            output_path=output_path,
        )


def test_export_to_sbrain_invalid_bits(tmp_path: Path, tmp_pt_file: Path) -> None:
    """잘못된 비트 수."""
    output_path = tmp_path / "output.sbrain"
    with pytest.raises(SbrainError):
        export_to_sbrain(
            input_path=tmp_pt_file,
            output_path=output_path,
            bits=16,
        )


def test_export_sbrain_metadata_tensor_infos(tmp_path: Path, tmp_pt_file: Path) -> None:
    """메타데이터에 텐서 정보가 포함되는지 확인."""
    output_path = tmp_path / "output.sbrain"
    export_to_sbrain(
        input_path=tmp_pt_file,
        output_path=output_path,
        bits=4,
    )
    meta, _ = read_sbrain(output_path)
    assert "tensor_infos" in meta
    assert len(meta["tensor_infos"]) == 3
    for info in meta["tensor_infos"]:
        assert "name" in info
        assert "shape" in info
        assert "numel" in info
        assert "offset" in info
        assert "length" in info


def test_export_sbrain_compression(tmp_path: Path, tmp_pt_file: Path) -> None:
    """압축 비율이 0보다 크는지 확인."""
    output_path = tmp_path / "output.sbrain"
    result = export_to_sbrain(
        input_path=tmp_pt_file,
        output_path=output_path,
        bits=4,
    )
    assert result["compression_ratio"] > 0


def test_load_state_dict(tmp_pt_file: Path) -> None:
    """state_dict 로드."""
    state_dict = load_state_dict(tmp_pt_file)
    assert len(state_dict) == 3
    for tensor in state_dict.values():
        assert isinstance(tensor, torch.Tensor)
        assert tensor.dtype == torch.float32


# ---------------------------------------------------------------------------
# CLI 통합 테스트
# ---------------------------------------------------------------------------


def test_cli_export(tmp_path: Path, tmp_pt_file: Path) -> None:
    """CLI 변환 명령."""
    from scripts.export_sbrain import main

    output_path = tmp_path / "cli_output.sbrain"
    args = [
        "--input",
        str(tmp_pt_file),
        "--output",
        str(output_path),
        "--bits",
        "4",
        "--model-name",
        "cli_model",
        "--model-type",
        "cli_type",
    ]
    exit_code = main(args)
    assert exit_code == 0
    assert output_path.exists()

    meta, _ = read_sbrain(output_path)
    assert meta["model_name"] == "cli_model"
    assert meta["model_type"] == "cli_type"


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
