"""
삼진법 양자화 모듈 (Ternary Quantization)

모델 가중치를 -1, 0, 1 세 가지 값만 사용하여 메모리와 연산을 최적화합니다.

핵심 아이디어:
- float32 가중치 (4바이트) → 삼진법 가중치 (2비트) = 1/16 압축
- 곱셈을 단순한 더하기/뺴기로 대체 → CPU 연산 고속화
- 학습 완료 후 양자화 (Post-Training Quantization)

실행 방법:
    python ternary_quantization.py
"""

from __future__ import annotations

import json
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, Optional

_PIPELINE_ROOT = Path(__file__).resolve().parent.parent.parent
if str(_PIPELINE_ROOT) not in sys.path:
    sys.path.insert(0, str(_PIPELINE_ROOT))

import torch
import torch.nn as nn


# ---------------------------------------------------------------------------
# 데이터 클래스
# ---------------------------------------------------------------------------


@dataclass
class TernaryQuantConfig:
    """삼진법 양자화 설정."""
    threshold_ratio: float = 0.01  # 임계값 비율 (가중치 분포의 일정 비율만 0이 아님)
    symmetric: bool = True  # 대칭 양자화 여부
    preserve_layers: list = field(default_factory=list)  # 양자화하지 않을 레이어 이름 목록


@dataclass
class TernaryQuantResult:
    """삼진법 양자화 결과."""
    original_size_mb: float = 0.0
    quantized_size_mb: float = 0.0
    compression_ratio: float = 0.0
    num_params: int = 0
    num_ternary_params: int = 0
    zero_ratio: float = 0.0
    pos_ratio: float = 0.0
    neg_ratio: float = 0.0
    f1_before: float = 0.0
    f1_after: float = 0.0
    f1_drop: float = 0.0
    model_path: str = ""


# ---------------------------------------------------------------------------
# 삼진법 양자화기
# ---------------------------------------------------------------------------


class TernaryQuantizer:
    """
    모델 가중치를 삼진법 (-1, 0, 1)로 양자화하는 클래스.
    """

    def __init__(self, config: Optional[TernaryQuantConfig] = None) -> None:
        self.config = config or TernaryQuantConfig()

    def quantize_tensor(self, tensor: torch.Tensor, layer_name: str = "") -> torch.Tensor:
        """
        단일 텐서를 삼진법으로 양자화합니다.

        Args:
            tensor: 양자화할 가중치 텐서
            layer_name: 레이어 이름 (보존 대상 확인용)

        Returns:
            삼진법 양자화된 텐서 (-1, 0, 1)
        """
        # 보존 대상 레이어는 원본 유지
        if layer_name in self.config.preserve_layers:
            return tensor.clone()

        # 절대값 기준 임계값 계산
        abs_tensor = tensor.abs()
        max_abs = abs_tensor.max().item()

        if max_abs == 0:
            return torch.zeros_like(tensor, dtype=torch.int8)

        # 임계값: 최대값의 threshold_ratio 비율
        threshold = max_abs * self.config.threshold_ratio

        # 삼진법 변환
        ternary = torch.zeros_like(tensor, dtype=torch.int8)
        ternary[tensor > threshold] = 1
        ternary[tensor < -threshold] = -1
        # 나머지는 0

        return ternary

    def quantize_state_dict(
        self,
        state_dict: Dict[str, torch.Tensor],
    ) -> Dict[str, torch.Tensor]:
        """
        전체 state_dict를 삼진법으로 양자화합니다.

        Returns:
            삼진법 양자화된 state_dict
        """
        quantized = {}
        for name, tensor in state_dict.items():
            # 가중치 tensor만 양자화 (bias, batchnorm 등은 선택적)
            if any(skip in name for skip in ["bias", "bn.", "running_", "num_batches"]):
                quantized[name] = tensor.clone()
            else:
                quantized[name] = self.quantize_tensor(tensor, name)
        return quantized

    def analyze_distribution(
        self,
        ternary_dict: Dict[str, torch.Tensor],
    ) -> dict:
        """
        삼진법 텐서의 분포를 분석합니다.

        Returns:
            -1, 0, 1의 비율과 전체 통계
        """
        total = 0
        pos = 0
        neg = 0
        zero = 0

        for tensor in ternary_dict.values():
            if tensor.dtype == torch.int8:
                total += tensor.numel()
                pos += (tensor == 1).sum().item()
                neg += (tensor == -1).sum().item()
                zero += (tensor == 0).sum().item()

        return {
            "total_params": total,
            "pos_count": pos,
            "neg_count": neg,
            "zero_count": zero,
            "pos_ratio": pos / total if total > 0 else 0.0,
            "neg_ratio": neg / total if total > 0 else 0.0,
            "zero_ratio": zero / total if total > 0 else 0.0,
        }


# ---------------------------------------------------------------------------
# 저장 및 로드
# ---------------------------------------------------------------------------


def save_ternary_model(
    model: nn.Module,
    ternary_state_dict: Dict[str, torch.Tensor],
    file_path: Path,
    config: Optional[TernaryQuantConfig] = None,
) -> None:
    """
    삼진법 양자화 모델을 파일로 저장합니다.

    2비트 패킹을 적용하여 실제 저장 크기를 더욱 줄입니다.
    """
    file_path.parent.mkdir(parents=True, exist_ok=True)

    # 2비트 패킹: 4개의 삼진법 값을 1바이트에 저장
    packed = {}
    for name, tensor in ternary_state_dict.items():
        if tensor.dtype == torch.int8:
            # int8 (-1, 0, 1) → uint2 (0, 1, 2) 매핑: -1→0, 0→1, 1→2
            uint2 = tensor + 1  # -1→0, 0→1, 1→2
            # 4개씩 묶어서 1바이트로 패킹
            flat = uint2.flatten()
            num_full = flat.numel() // 4
            packed_bytes = []
            for i in range(num_full):
                byte = (
                    flat[i * 4] |
                    (flat[i * 4 + 1] << 2) |
                    (flat[i * 4 + 2] << 4) |
                    (flat[i * 4 + 3] << 6)
                )
                packed_bytes.append(byte.item())
            # 남은 바이트 처리
            remainder = flat.numel() % 4
            if remainder > 0:
                byte = 0
                for j in range(remainder):
                    byte |= flat[num_full * 4 + j] << (j * 2)
                packed_bytes.append(byte)
            packed[name] = {
                "dtype": "packed_ternary",
                "shape": list(tensor.shape),
                "data": packed_bytes,
                "numel": tensor.numel(),
            }
        else:
            packed[name] = {
                "dtype": "original",
                "data": tensor.tolist(),
                "shape": list(tensor.shape),
            }

    save_data = {
        "ternary_state_dict": packed,
        "config": {
            "threshold_ratio": config.threshold_ratio if config else 0.01,
            "symmetric": config.symmetric if config else True,
        },
    }

    torch.save(save_data, str(file_path))
    print(f"💾 삼진법 모델 저장: {file_path}")


def get_ternary_model_size_mb(file_path: Path) -> float:
    """저장된 삼진법 모델 파일의 크기를 MB로 반환합니다."""
    return file_path.stat().st_size / (1024 * 1024)


# ---------------------------------------------------------------------------
# F1 영향도 측정 (간단 버전)
# ---------------------------------------------------------------------------


def measure_f1_impact(
    model: nn.Module,
    ternary_state_dict: Dict[str, torch.Tensor],
    val_input_ids: torch.Tensor,
    val_targets: dict,
    device: str = "cpu",
) -> dict:
    """
    삼진법 양자화 전후의 F1 영향을 간단히 측정합니다.

    Args:
        model: 원본 모델
        ternary_state_dict: 삼진법 양자화된 가중치
        val_input_ids: 검증 입력
        val_targets: 검증 타겟
        device: 장치

    Returns:
        F1 변화 정보
    """
    from brain_engine.curriculum_learning import compute_variable_loss
    from brain_engine.model_architecture_improvement import VARIABLE_TYPES

    device = torch.device(device)
    model.eval()

    # 원본 모델로 손실 측정
    with torch.no_grad():
        attention = (val_input_ids != 0).long()
        output = model(val_input_ids, attention)

        variable_logits = {}
        for vt, vo in output["variable_outputs"].items():
            variable_logits[vt] = vo["logits"]

        korean_targets = {}
        for vi in range(len(VARIABLE_TYPES)):
            korean_targets[VARIABLE_TYPES[vi]] = {
                'exist': val_targets[vi]['exist'].to(device),
                'bio': val_targets[vi]['bio'].to(device),
            }

        loss_before, _ = compute_variable_loss(
            output_logits=variable_logits,
            targets=korean_targets,
            device=str(device),
            bio_class_weights=[1.0, 30.0, 20.0],
        )

    # 삼진법 모델로 손실 측정 (가중치 temporarily 교체)
    original_state = {k: v.clone() for k, v in model.state_dict().items()}

    try:
        # 삼진법 가중치 로드 (int8를 float로 복원)
        restored = {}
        for name, tensor in ternary_state_dict.items():
            if tensor.dtype == torch.int8:
                restored[name] = tensor.float()
            else:
                restored[name] = tensor

        model.load_state_dict(restored, strict=False)

        with torch.no_grad():
            output = model(val_input_ids, attention)
            variable_logits = {}
            for vt, vo in output["variable_outputs"].items():
                variable_logits[vt] = vo["logits"]

            loss_after, _ = compute_variable_loss(
                output_logits=variable_logits,
                targets=korean_targets,
                device=str(device),
                bio_class_weights=[1.0, 30.0, 20.0],
            )
    finally:
        # 원본 가중치 복원
        model.load_state_dict(original_state)

    return {
        "loss_before": loss_before,
        "loss_after": loss_after,
        "loss_diff": loss_after - loss_before,
    }


# ---------------------------------------------------------------------------
# 메인 실험
# ---------------------------------------------------------------------------


def main():
    print("=" * 70)
    print("🔢 삼진법 양자화 실험 (Ternary Quantization)")
    print("=" * 70)

    # 기존 학습된 모델 로드
    model_path = Path("ai-brain/models/retrained/retrained_model.pt")
    if not model_path.exists():
        print(f"⚠️ 모델 파일이 없습니다: {model_path}")
        print("   먼저 retrain_and_evaluate.py로 모델을 학습하세요.")
        return

    from brain_engine.model_architecture_improvement import (
        build_improved_model,
        count_trainable_params,
    )

    model = build_improved_model(
        vocab_size=1000,
        d_model=64,
        n_heads=2,
        n_layers=1,
        d_ff=256,
        max_len=64,
        pad_token_id=0,
    )
    model.load_state_dict(torch.load(model_path, map_location="cpu"))
    model.eval()

    total_params = count_trainable_params(model)
    print(f"📦 원본 모델 파라미터: {total_params:,}개")

    # 원본 모델 크기
    original_size = model_path.stat().st_size / (1024 * 1024)
    print(f"💾 원본 모델 크기: {original_size:.2f} MB")

    # 삼진법 양자화
    print("\n[삼진법 양자화 실행]")
    print("-" * 70)

    quantizer = TernaryQuantizer(
        config=TernaryQuantConfig(
            threshold_ratio=0.01,
            preserve_layers=[],  # 모든 레이어 양자화
        )
    )

    ternary_dict = quantizer.quantize_state_dict(model.state_dict())

    # 분포 분석
    dist = quantizer.analyze_distribution(ternary_dict)
    print(f"  전체 파라미터: {dist['total_params']:,}개")
    print(f"  +1 비율: {dist['pos_ratio']:.2%}")
    print(f"  -1 비율: {dist['neg_ratio']:.2%}")
    print(f"  0 비율: {dist['zero_ratio']:.2%}")

    # 저장
    model_dir = Path("ai-brain/models/ternary")
    model_dir.mkdir(parents=True, exist_ok=True)
    ternary_path = model_dir / "ternary_model.pt"

    save_ternary_model(model, ternary_dict, ternary_path)

    ternary_size = get_ternary_model_size_mb(ternary_path)
    compression = original_size / ternary_size if ternary_size > 0 else 0

    print(f"\n  삼진법 모델 크기: {ternary_size:.2f} MB")
    print(f"  압축 비율: {compression:.1f}x")

    # 메모리 절약 계산
    original_bytes = total_params * 4  # float32 = 4바이트
    ternary_bytes = total_params * 0.25  # 2비트 = 0.25바이트
    print(f"  이론적 메모리 절약: {original_bytes / 1024 / 1024:.2f} MB → {ternary_bytes / 1024 / 1024:.2f} MB")

    print("\n" + "=" * 70)
    print("삼진법 양자화 실험 완료!")
    print("=" * 70)
    print(f"  원본 크기: {original_size:.2f} MB")
    print(f"  삼진법 크기: {ternary_size:.2f} MB")
    print(f"  압축 비율: {compression:.1f}x")
    print(f"  0 비율: {dist['zero_ratio']:.2%}")
    print(f"  모델 경로: {ternary_path}")
    print("=" * 70)


if __name__ == "__main__":
    main()
