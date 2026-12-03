"""
INT8 양자화 모듈 (INT8 Quantization)

CPU 환경에서 모델 경량화 및 추론 속도 향상을 위해
가중치 기반 INT8 양자화를 적용합니다.

양자화 기법:
1. 가중치 전용 INT8 양자화 (Weight-Only Quantization): Linear 레이어 가중치를 INT8로 변환
   - 모델 파일 크기 감소 (4배 압축: float32 → int8)
   - 추론 시 디컴퍼전스로 float32로 복원 후 연산
2. 동적 양자화 (Dynamic Quantization): PyTorch 내장 API 사용 (선택적)

적용 대상:
- 모든 Linear 레이어 가중치

실행 방법:
    python quantization.py
"""

from __future__ import annotations

import torch
import torch.nn as nn
from pathlib import Path
from typing import Optional, Dict, Any

from brain_engine.model_architecture_improvement import (
    build_improved_model,
    count_trainable_params,
    ImprovedCoreBrainModel,
)


# ---------------------------------------------------------------------------
# 가중치 전용 INT8 양자화
# ---------------------------------------------------------------------------


def quantize_linear_weights_int8(
    model: nn.Module,
) -> Dict[str, Any]:
    """
    모든 Linear 레이어의 가중치를 INT8로 양자화합니다.

    원리:
    - float32 가중치를 int8로 양자화: w_int8 = round(w / scale)
    - scale = max(|w|) / 127 (대칭 양자화)
    - 추론 시: w_float = w_int8 * scale로 복원

    Returns:
        양자화된 state_dict와 스케일 정보
    """
    quantized_state: Dict[str, torch.Tensor] = {}
    scales: Dict[str, torch.Tensor] = {}
    quantized_layers: list = []

    # 매개변수 처리
    for name, param in model.named_parameters():
        if "weight" in name and param.dim() >= 2:
            # Linear 레이어 가중치만 양자화
            w = param.data.float()
            # 대칭 양자화 스케일 계산
            scale = w.abs().max() / 127.0
            if scale == 0:
                scale = 1.0
            # 양자화
            w_int8 = torch.round(w / scale).clamp(-128, 127).to(torch.int8)
            quantized_state[name] = w_int8
            scales[name] = scale
            quantized_layers.append(name)
        else:
            # 바이어스, 임베딩 등은 그대로 유지
            quantized_state[name] = param.data
            scales[name] = torch.tensor(1.0)

    # 버퍼 처리 (pos_encoding 등)
    for name, buf in model.named_buffers():
        quantized_state[name] = buf.data
        scales[name] = torch.tensor(1.0)

    return {
        "state_dict": quantized_state,
        "scales": scales,
        "quantized_layers": quantized_layers,
    }


def dequantize_and_load(
    model: nn.Module,
    quantized_data: Dict[str, Any],
) -> nn.Module:
    """
    양자화된 가중치를 디컴퍼전스하여 모델에 로드합니다.

    추론 시 int8 가중치를 float32로 복원하여 연산합니다.
    """
    state_dict = quantized_data["state_dict"]
    scales = quantized_data["scales"]
    quantized_layers = set(quantized_data.get("quantized_layers", []))

    dequantized_state: Dict[str, torch.Tensor] = {}

    for name, tensor in state_dict.items():
        if tensor.dtype == torch.int8 and name in quantized_layers:
            # 디컴퍼전스 (양자화된 가중치만)
            scale = scales.get(name, torch.tensor(1.0))
            w_float = tensor.float() * scale
            dequantized_state[name] = w_float
        else:
            dequantized_state[name] = tensor

    model.load_state_dict(dequantized_state)
    return model


def save_quantized_model(
    model: nn.Module,
    file_path: Path,
    quantized_data: Dict[str, Any],
) -> None:
    """
    양자화된 모델을 파일로 저장합니다.
    """
    file_path.parent.mkdir(parents=True, exist_ok=True)

    save_data = {
        "quantized_state_dict": quantized_data["state_dict"],
        "scales": quantized_data["scales"],
        "quantized_layers": quantized_data["quantized_layers"],
        "model_config": {
            "vocab_size": model.vocab_size if hasattr(model, "vocab_size") else 1000,
            "d_model": model.d_model if hasattr(model, "d_model") else 64,
            "n_heads": 2,
            "n_layers": 1,
            "d_ff": 256,
        },
    }

    torch.save(save_data, str(file_path))


def get_model_size_mb(model_or_state: Any) -> float:
    """
    모델 크기를 MB 단위로 반환합니다.
    """
    if isinstance(model_or_state, nn.Module):
        param_size = 0
        buffer_size = 0
        for param in model_or_state.parameters():
            param_size += param.nelement() * param.element_size()
        for buffer in model_or_state.buffers():
            buffer_size += buffer.nelement() * buffer.element_size()
        return (param_size + buffer_size) / 1024 / 1024
    elif isinstance(model_or_state, dict):
        total_bytes = 0
        for key, tensor in model_or_state.items():
            if isinstance(tensor, torch.Tensor):
                total_bytes += tensor.nelement() * tensor.element_size()
        return total_bytes / 1024 / 1024
    return 0.0


def get_quantized_file_size_mb(file_path: Path) -> float:
    """
    저장된 양자화 모델 파일의 크기를 MB 단위로 반환합니다.
    """
    return file_path.stat().st_size / 1024 / 1024


# ---------------------------------------------------------------------------
# 양자화된 Linear 레이어 (추론용)
# ---------------------------------------------------------------------------


class Int8Linear(nn.Module):
    """
    INT8 가중치를 사용하는 Linear 레이어.

    추론 시 int8 가중치를 float32로 디컴퍼전스하여 연산합니다.
    """

    def __init__(
        self,
        in_features: int,
        out_features: int,
        bias: bool = True,
        weight_int8: Optional[torch.Tensor] = None,
        scale: Optional[torch.Tensor] = None,
        bias_tensor: Optional[torch.Tensor] = None,
    ) -> None:
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features

        if weight_int8 is not None:
            self.register_buffer("weight_int8", weight_int8)
            self.register_buffer("scale", scale if scale is not None else torch.tensor(1.0))
        else:
            self.register_buffer("weight_int8", torch.zeros(out_features, in_features, dtype=torch.int8))
            self.register_buffer("scale", torch.tensor(1.0))

        if bias and bias_tensor is not None:
            self.register_buffer("bias", bias_tensor)
        else:
            self.register_buffer("bias", torch.zeros(out_features) if bias else torch.tensor([]))

        self.has_bias = bias and bias_tensor is not None

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # int8 가중치를 float32로 디컴퍼전스
        weight_float = self.weight_int8.float() * self.scale
        return nn.functional.linear(x, weight_float, self.bias if self.has_bias else None)


# ---------------------------------------------------------------------------
# 메인 실행
# ---------------------------------------------------------------------------


def main():
    print("=" * 60)
    print("INT8 양자화 모듈 테스트 (가중치 전용 양자화)")
    print("=" * 60)

    # 모델 생성
    model = build_improved_model(vocab_size=1000)
    original_params = count_trainable_params(model)
    original_size = get_model_size_mb(model)

    print(f"원본 모델 파라미터: {original_params:,}")
    print(f"원본 모델 크기: {original_size:.2f} MB")

    # 가중치 전용 INT8 양자화
    print("\n가중치 전용 INT8 양자화 적용 중...")
    quantized_data = quantize_linear_weights_int8(model)
    quantized_layers = quantized_data["quantized_layers"]

    print(f"양자화된 레이어 수: {len(quantized_layers)}")
    for layer_name in quantized_layers[:5]:
        print(f"  - {layer_name}")
    if len(quantized_layers) > 5:
        print(f"  ... 및 {len(quantized_layers) - 5}개 더")

    # 양자화된 state_dict 크기 계산
    quantized_state_size = get_model_size_mb(quantized_data["state_dict"])
    print(f"\n양자화된 state_dict 크기: {quantized_state_size:.2f} MB")

    # 모델 파일로 저장
    model_dir = Path("ai-brain/models/quantized")
    model_dir.mkdir(parents=True, exist_ok=True)
    quantized_path = model_dir / "improved_model_int8_weight_only.pt"
    save_quantized_model(model, quantized_path, quantized_data)

    file_size_mb = get_quantized_file_size_mb(quantized_path)
    print(f"저장된 파일 크기: {file_size_mb:.2f} MB")

    # 디컴퍼전스 후 모델 로드 테스트
    dequantized_model = build_improved_model(vocab_size=1000)
    dequantize_and_load(dequantized_model, quantized_data)

    # 추론 테스트
    test_input = torch.randint(0, 1000, (2, 32))
    test_mask = torch.ones(2, 32, dtype=torch.long)

    dequantized_model.eval()
    with torch.no_grad():
        output = dequantized_model(test_input, test_mask)

    print("\n추론 테스트 성공!")
    print(f"출력 변수 수: {len(output['variable_outputs'])}")

    # 압축 비율 계산
    compression_ratio = original_size / file_size_mb if file_size_mb > 0 else 0
    print(f"\n--- 압축 결과 ---")
    print(f"원본 크기: {original_size:.2f} MB")
    print(f"양자화 크기: {file_size_mb:.2f} MB")
    print(f"압축 비율: {compression_ratio:.2f}x")
    print(f"크기 감소: {(1 - file_size_mb / original_size) * 100:.1f}%")

    print("\n" + "=" * 60)
    print("INT8 양자화 모듈 테스트 완료!")
    print("=" * 60)


if __name__ == "__main__":
    main()
