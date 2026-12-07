#!/usr/bin/env python3
"""
Quantized 모델 → .sbrain 변환 파이프라인

학습된 PyTorch 모델(.pt)을 .sbrain 포맷(INT4/INT8 블록 대칭 양자화)으로 변환한다.
순수 Python 표준 라이브러리 + torch만 사용한다.

사용 예:
    python scripts/export_sbrain.py \
        --input models/lightweight_binding.pt \
        --output models/lightweight_binding_int4.sbrain \
        --bits 4 \
        --model-name lightweight_binding \
        --model-type hybrid

    python scripts/export_sbrain.py \
        --input models/retrained/retrained_model.pt \
        --output models/retrained_model_int8.sbrain \
        --bits 8 \
        --model-name retrained_model \
        --model-type nli
"""

from __future__ import annotations

import struct
import sys
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import torch

# 상위 디렉토리를 sys.path에 추가하여 scripts.sbrain_tool 임포트 가능하게 함
_PIPELINE_ROOT = Path(__file__).resolve().parent.parent
if str(_PIPELINE_ROOT) not in sys.path:
    sys.path.insert(0, str(_PIPELINE_ROOT))

from scripts.sbrain_tool import VERSION, SbrainError, write_sbrain  # noqa: E402

# ---------------------------------------------------------------------------
# 상수
# ---------------------------------------------------------------------------

BLOCK_SIZE = 32


# ---------------------------------------------------------------------------
# 양자화 (quant_forge.py 로직 재사용)
# ---------------------------------------------------------------------------


def _pad_to_block(vec: list[float]) -> list[float]:
    """블록 크기로 패딩한다."""
    rem = len(vec) % BLOCK_SIZE
    if rem == 0:
        return vec
    return vec + [0.0] * (BLOCK_SIZE - rem)


def quantize_tensor_int4(weights: list[float]) -> tuple[bytes, int]:
    """INT4 니블 패킹 양자화. (인코딩된 바이트, 원본 가중치 수) 반환."""
    padded = _pad_to_block(weights)
    buf = bytearray()
    for i in range(0, len(padded), BLOCK_SIZE):
        block = padded[i : i + BLOCK_SIZE]
        max_abs = max(abs(v) for v in block)
        scale = max_abs / 7.0 if max_abs > 1e-12 else 1.0
        q_signed = [max(-7, min(7, int(round(v / scale)))) for v in block]
        packed_16 = bytearray(16)
        for j in range(16):
            hi = (q_signed[2 * j] + 8) & 0x0F
            lo = (q_signed[2 * j + 1] + 8) & 0x0F
            packed_16[j] = (hi << 4) | lo
        buf.extend(struct.pack("<f", scale))
        buf.extend(packed_16)
    return bytes(buf), len(weights)


def quantize_tensor_int8(weights: list[float]) -> tuple[bytes, int]:
    """INT8 블록 스케일링 양자화. (인코딩된 바이트, 원본 가중치 수) 반환."""
    padded = _pad_to_block(weights)
    buf = bytearray()
    for i in range(0, len(padded), BLOCK_SIZE):
        block = padded[i : i + BLOCK_SIZE]
        max_abs = max(abs(v) for v in block)
        scale = max_abs / 127.0 if max_abs > 1e-12 else 1.0
        q_vals = [max(-127, min(127, int(round(v / scale)))) for v in block]
        buf.extend(struct.pack("<f32b", scale, *q_vals))
    return bytes(buf), len(weights)


# ---------------------------------------------------------------------------
# 모델 로드 및 가중치 추출
# ---------------------------------------------------------------------------


def load_state_dict(input_path: Path) -> dict[str, torch.Tensor]:
    """.pt 파일에서 state_dict를 로드한다."""
    checkpoint = torch.load(input_path, map_location="cpu")

    # checkpoint가 dict이고 'model_state_dict' 키를 포함하는 경우 추출
    if isinstance(checkpoint, dict) and "model_state_dict" in checkpoint:
        state_dict = checkpoint["model_state_dict"]
    elif isinstance(checkpoint, dict):
        # 전체가 state_dict인 경우
        state_dict = checkpoint
    else:
        # nn.Module 인스턴스인 경우
        state_dict = checkpoint.state_dict()

    # 텐서만 필터링 (비텐서 값 제외)
    tensor_state: dict[str, torch.Tensor] = {}
    for key, value in state_dict.items():
        if isinstance(value, torch.Tensor):
            tensor_state[key] = value.detach().cpu().float()

    return tensor_state


def flatten_weights(state_dict: dict[str, torch.Tensor]) -> tuple[bytes, list[dict[str, Any]]]:
    """모든 텐서를 플래튼하여 연결된 바이트 스트림과 텐서 메타 정보를 반환한다.

    Returns:
        (연결된 가중치 바이트, 텐서 정보 리스트)
    """
    buf = bytearray()
    tensor_infos: list[dict[str, Any]] = []
    offset = 0

    for name in sorted(state_dict.keys()):
        tensor = state_dict[name]
        flat = tensor.flatten().tolist()
        numel = len(flat)

        # 양자화 (INT4 기본)
        encoded, _ = quantize_tensor_int4(flat)

        tensor_infos.append(
            {
                "name": name,
                "shape": list(tensor.shape),
                "dtype": str(tensor.dtype),
                "numel": numel,
                "offset": offset,
                "length": len(encoded),
            }
        )

        buf.extend(encoded)
        offset += len(encoded)

    return bytes(buf), tensor_infos


def flatten_weights_int8(state_dict: dict[str, torch.Tensor]) -> tuple[bytes, list[dict[str, Any]]]:
    """INT8 버전 flatten_weights."""
    buf = bytearray()
    tensor_infos: list[dict[str, Any]] = []
    offset = 0

    for name in sorted(state_dict.keys()):
        tensor = state_dict[name]
        flat = tensor.flatten().tolist()
        numel = len(flat)

        encoded, _ = quantize_tensor_int8(flat)

        tensor_infos.append(
            {
                "name": name,
                "shape": list(tensor.shape),
                "dtype": str(tensor.dtype),
                "numel": numel,
                "offset": offset,
                "length": len(encoded),
            }
        )

        buf.extend(encoded)
        offset += len(encoded)

    return bytes(buf), tensor_infos


# ---------------------------------------------------------------------------
# 변환 파이프라인
# ---------------------------------------------------------------------------


def export_to_sbrain(
    input_path: Path,
    output_path: Path,
    bits: int = 4,
    model_name: str | None = None,
    model_type: str | None = None,
) -> dict[str, Any]:
    """.pt 모델을 .sbrain으로 변환한다.

    Args:
        input_path: 입력 .pt 파일 경로
        output_path: 출력 .sbrain 파일 경로
        bits: 양자화 비트 (4 또는 8)
        model_name: 모델 이름 (생략 시 파일명 사용)
        model_type: 모델 타입 (생략 시 "unknown")

    Returns:
        변환 결과 메타 정보
    """
    if bits not in (4, 8):
        raise SbrainError(f"지원하지 않는 비트 수: {bits} (4 또는 8)")

    if not input_path.exists():
        raise FileNotFoundError(f"입력 파일이 존재하지 않습니다: {input_path}")

    # 모델 로드
    state_dict = load_state_dict(input_path)

    if not state_dict:
        raise SbrainError(f"모델에서 가중치 텐서를 찾을 수 없습니다: {input_path}")

    # 전체 파라미터 수
    total_params = sum(t.numel() for t in state_dict.values())

    # 원본 파일 크기
    original_size_bytes = input_path.stat().st_size

    # 양자화 및 플래튼
    if bits == 4:
        weight_bytes, tensor_infos = flatten_weights(state_dict)
        quant_method = "block_symmetric_int4"
    else:
        weight_bytes, tensor_infos = flatten_weights_int8(state_dict)
        quant_method = "block_symmetric_int8"

    compressed_size_bytes = len(weight_bytes)
    compression_ratio = (
        round(original_size_bytes / compressed_size_bytes, 2)
        if compressed_size_bytes > 0
        else 0.0
    )

    # 메타데이터 구성
    model_name = model_name or input_path.stem
    created_at = datetime.now(UTC).strftime("%Y-%m-%d %H:%M UTC")

    metadata: dict[str, Any] = {
        "format": "SynapseBrain-v1",
        "version": VERSION,
        "bits": bits,
        "block_size": BLOCK_SIZE,
        "created_at": created_at,
        "total_params": total_params,
        "quant_method": quant_method,
        "model_name": model_name,
        "model_type": model_type or "unknown",
        "original_size_bytes": original_size_bytes,
        "original_size_mb": round(original_size_bytes / (1024 * 1024), 4),
        "compressed_size_bytes": compressed_size_bytes,
        "compression_ratio": compression_ratio,
        "tensor_infos": tensor_infos,
    }

    # .sbrain 파일 작성
    write_sbrain(output_path, metadata, weight_bytes)

    return {
        "input_file": str(input_path),
        "output_file": str(output_path),
        "model_name": model_name,
        "model_type": model_type or "unknown",
        "bits": bits,
        "total_params": total_params,
        "original_size_bytes": original_size_bytes,
        "original_size_mb": round(original_size_bytes / (1024 * 1024), 4),
        "compressed_size_bytes": compressed_size_bytes,
        "compression_ratio": compression_ratio,
        "tensor_count": len(tensor_infos),
        "created_at": created_at,
    }


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def _build_parser() -> Any:
    import argparse

    parser = argparse.ArgumentParser(
        description="Quantized 모델 → .sbrain 변환 파이프라인"
    )
    parser.add_argument(
        "--input",
        type=Path,
        required=True,
        help="입력 .pt 모델 파일 경로",
    )
    parser.add_argument(
        "--output",
        type=Path,
        required=True,
        help="출력 .sbrain 파일 경로",
    )
    parser.add_argument(
        "--bits",
        type=int,
        default=4,
        choices=[4, 8],
        help="양자화 비트 수 (기본: 4)",
    )
    parser.add_argument(
        "--block-size",
        type=int,
        default=BLOCK_SIZE,
        help=f"양자화 블록 크기 (기본: {BLOCK_SIZE})",
    )
    parser.add_argument(
        "--model-name",
        type=str,
        default=None,
        help="모델 이름 (생략 시 입력 파일명 사용)",
    )
    parser.add_argument(
        "--model-type",
        type=str,
        default=None,
        help="모델 타입 (예: hybrid, transformer, nli, sts, sentiment)",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = _build_parser()
    args = parser.parse_args(argv)

    try:
        result = export_to_sbrain(
            input_path=args.input,
            output_path=args.output,
            bits=args.bits,
            model_name=args.model_name,
            model_type=args.model_type,
        )
    except (FileNotFoundError, SbrainError) as exc:
        print(f"오류: {exc}", file=sys.stderr)
        return 1

    print("=" * 60)
    print(".sbrain 변환 완료")
    print("=" * 60)
    print(f"입력 파일:  {result['input_file']}")
    print(f"출력 파일:  {result['output_file']}")
    print(f"모델 이름:  {result['model_name']}")
    print(f"양자화 비트: {result['bits']}비트")
    print(f"전체 파라미터: {result['total_params']:,}개")
    print(f"텐서 수: {result['tensor_count']}개")
    print(f"원본 크기:   {result['original_size_bytes']:,} 바이트 ({result['original_size_mb']:.4f} MB)")
    print(f"압축 크기:   {result['compressed_size_bytes']:,} 바이트")
    print(f"압축 비율:   {result['compression_ratio']}x")
    print(f"생성 시각:   {result['created_at']}")
    print("=" * 60)

    return 0


if __name__ == "__main__":
    raise SystemExit(main())

__all__ = [
    "export_to_sbrain",
    "load_state_dict",
    "flatten_weights",
    "flatten_weights_int8",
    "quantize_tensor_int4",
    "quantize_tensor_int8",
    "BLOCK_SIZE",
]