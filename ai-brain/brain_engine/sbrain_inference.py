#!/usr/bin/env python3
"""
.sbrain 기반 추론 엔진 (CPU-only)

.sbrain 포맷 v1 파일의 양자화된 가중치를 디퀀타이즈하여
PyTorch 모델에 로드하고 추론을 수행한다.

순수 Python 표준 라이브러리 + torch만 사용한다.
"""

from __future__ import annotations

import struct
from pathlib import Path
from typing import Any

import torch

from scripts.sbrain_tool import SbrainError, read_sbrain  # noqa: E402

# ---------------------------------------------------------------------------
# 상수
# ---------------------------------------------------------------------------

BLOCK_SIZE = 32


# ---------------------------------------------------------------------------
# 디퀀타이즈
# ---------------------------------------------------------------------------


def dequantize_int4_block(scale_bytes: bytes, nibble_bytes: bytes) -> list[float]:
    """INT4 니블 패킹 블록을 디퀀타이즈하여 32개 float 값을 반환한다.

    Args:
        scale_bytes: 스케일 float32 (4 바이트)
        nibble_bytes: 니블 패킹 데이터 (16 바이트)

    Returns:
        32개 float 값 리스트
    """
    scale = struct.unpack("<f", scale_bytes)[0]
    values: list[float] = []
    for b in nibble_bytes:
        hi = ((b >> 4) & 0x0F) - 8
        lo = (b & 0x0F) - 8
        values.append(hi * scale)
        values.append(lo * scale)
    return values


def dequantize_int8_block(scale_bytes: bytes, int8_bytes: bytes) -> list[float]:
    """INT8 블록 스케일링 블록을 디퀀타이즈하여 32개 float 값을 반환한다.

    Args:
        scale_bytes: 스케일 float32 (4 바이트)
        int8_bytes: int8 가중치 데이터 (32 바이트)

    Returns:
        32개 float 값 리스트
    """
    scale = struct.unpack("<f", scale_bytes)[0]
    return [b * scale for b in struct.unpack("<32b", int8_bytes)]


def dequantize_weight_bytes(
    encoded: bytes, bits: int, numel: int
) -> list[float]:
    """인코딩된 가중치 바이트를 원래 float 값 리스트로 디퀀타이즈한다.

    Args:
        encoded: 인코딩된 가중치 바이트
        bits: 양자화 비트 (4 또는 8)
        numel: 원래 가중치 개수

    Returns:
        디퀀타이즈된 float 값 리스트 (길이: numel)

    Raises:
        SbrainError: 지원하지 않는 비트 수이거나 데이터가 손상된 경우
    """
    if bits == 4:
        block_size_bytes = 4 + 16  # 스케일(4) + 니블(16)
        values: list[float] = []
        for i in range(0, len(encoded), block_size_bytes):
            block = encoded[i : i + block_size_bytes]
            if len(block) < block_size_bytes:
                break
            values.extend(dequantize_int4_block(block[:4], block[4:]))
        return values[:numel]
    if bits == 8:
        block_size_bytes = 4 + 32  # 스케일(4) + int8(32)
        values = []
        for i in range(0, len(encoded), block_size_bytes):
            block = encoded[i : i + block_size_bytes]
            if len(block) < block_size_bytes:
                break
            values.extend(dequantize_int8_block(block[:4], block[4:]))
        return values[:numel]
    raise SbrainError(f"지원하지 않는 비트 수: {bits} (4 또는 8)")


# ---------------------------------------------------------------------------
# .sbrain → 모델 가중치 복원
# ---------------------------------------------------------------------------


def load_sbrain_weights(sbrain_path: Path) -> dict[str, Any]:
    """.sbrain 파일에서 가중치와 메타데이터를 로드한다.

    Args:
        sbrain_path: .sbrain 파일 경로

    Returns:
        {
            "metadata": dict,          # .sbrain 메타데이터
            "tensor_infos": list[dict], # 텐서 정보 (name, shape, numel, offset, length)
            "weight_bytes": bytes,     # 인코딩된 가중치 바이트
        }

    Raises:
        FileNotFoundError: 파일이 존재하지 않는 경우
        SbrainError: 포맷이 유효하지 않은 경우
    """
    metadata, weight_bytes = read_sbrain(sbrain_path)

    tensor_infos = metadata.get("tensor_infos", [])

    return {
        "metadata": metadata,
        "tensor_infos": tensor_infos,
        "weight_bytes": weight_bytes,
    }


def restore_state_dict(
    sbrain_data: dict[str, Any],
) -> dict[str, torch.Tensor]:
    """.sbrain 데이터에서 PyTorch state_dict를 복원한다.

    디퀀타이즈된 float 값을 텐서 모양(shape)으로 복원한다.

    Args:
        sbrain_data: load_sbrain_weights의 반환값

    Returns:
        복원된 state_dict {tensor_name: torch.Tensor}
    """
    metadata: dict[str, Any] = sbrain_data["metadata"]
    tensor_infos: list[dict[str, Any]] = sbrain_data["tensor_infos"]
    weight_bytes: bytes = sbrain_data["weight_bytes"]

    bits: int = metadata["bits"]

    state_dict: dict[str, torch.Tensor] = {}

    for info in tensor_infos:
        name: str = info["name"]
        shape: list[int] = info["shape"]
        numel: int = info["numel"]
        offset: int = info["offset"]
        length: int = info["length"]

        encoded_block = weight_bytes[offset : offset + length]
        flat_values = dequantize_weight_bytes(encoded_block, bits, numel)

        tensor = torch.tensor(flat_values, dtype=torch.float32).reshape(shape)
        state_dict[name] = tensor

    return state_dict


# ---------------------------------------------------------------------------
# 추론 엔진
# ---------------------------------------------------------------------------


class SbrainInferenceEngine:
    """.sbrain 기반 추론 엔진.

    .sbrain 파일의 양자화된 가중치를 PyTorch 모델에 로드하고,
    CPU-only 환경에서 추론을 수행한다.
    """

    def __init__(self, sbrain_path: Path | str) -> None:
        """.sbrain 파일을 로드하여 추론 엔진을 초기화한다.

        Args:
            sbrain_path: .sbrain 파일 경로

        Raises:
            FileNotFoundError: 파일이 존재하지 않는 경우
            SbrainError: 포맷이 유효하지 않은 경우
        """
        self.sbrain_path = Path(sbrain_path)
        self.sbrain_data = load_sbrain_weights(self.sbrain_path)
        self.metadata: dict[str, Any] = self.sbrain_data["metadata"]
        self.bits: int = self.metadata["bits"]
        self.block_size: int = self.metadata["block_size"]
        self.total_params: int = self.metadata.get("total_params", 0)
        self.model_name: str = self.metadata.get("model_name", "unknown")
        self.model_type: str = self.metadata.get("model_type", "unknown")

    def get_state_dict(self) -> dict[str, torch.Tensor]:
        """디퀀타이즈된 state_dict를 반환한다."""
        return restore_state_dict(self.sbrain_data)

    def load_into_model(
        self,
        model: torch.nn.Module,
        strict: bool = False,
    ) -> torch.nn.Module:
        """.sbrain 가중치를 PyTorch 모델에 로드한다.

        Args:
            model: 대상 PyTorch 모델
            strict: 엄격 로드 여부 (False면 누락/여분 키 허용)

        Returns:
            가중치가 로드된 모델
        """
        state_dict = self.get_state_dict()
        model.load_state_dict(state_dict, strict=strict)
        model.eval()
        return model

    def get_info(self) -> dict[str, Any]:
        """추론 엔진 정보를 반환한다."""
        return {
            "sbrain_path": str(self.sbrain_path),
            "format": self.metadata.get("format", "unknown"),
            "version": self.metadata.get("version", 0),
            "bits": self.bits,
            "block_size": self.block_size,
            "model_name": self.model_name,
            "model_type": self.model_type,
            "total_params": self.total_params,
            "quant_method": self.metadata.get("quant_method", "unknown"),
            "created_at": self.metadata.get("created_at", "unknown"),
            "tensor_count": len(self.sbrain_data["tensor_infos"]),
        }


# ---------------------------------------------------------------------------
# 편의 함수
# ---------------------------------------------------------------------------


def load_sbrain_model(
    sbrain_path: Path | str,
    model: torch.nn.Module,
    strict: bool = False,
) -> tuple[torch.nn.Module, dict[str, Any]]:
    """.sbrain 파일을 모델에 로드하고 (모델, 엔진 정보)를 반환한다.

    Args:
        sbrain_path: .sbrain 파일 경로
        model: 대상 PyTorch 모델
        strict: 엄격 로드 여부

    Returns:
        (가중치가 로드된 모델, 엔진 정보 딕셔너리)
    """
    engine = SbrainInferenceEngine(sbrain_path)
    engine.load_into_model(model, strict=strict)
    return model, engine.get_info()


__all__ = [
    "SbrainInferenceEngine",
    "load_sbrain_weights",
    "restore_state_dict",
    "load_sbrain_model",
    "dequantize_weight_bytes",
    "BLOCK_SIZE",
]