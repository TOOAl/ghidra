"""학습된 경량 신경망 모델을 ONNX로 내보내고 INT8 양자화를 적용한다.

양자화 파이프라인:
  PyTorch 모델 (FP32) → ONNX Export → ONNX Runtime INT8 Quantization

참고: 양자화는 학습된 가중치가 있어야만 가능하므로,
먼저 train_neural.py로 모델을 학습한 후 이 스크립트를 실행한다.
"""

from __future__ import annotations

import json
import os

import torch
import torch.nn as nn

from brain_engine.neural_binding import LightweightBindingModel, VARIABLE_TYPES

# 경로
MODEL_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "models")
MODEL_PATH = os.path.join(MODEL_DIR, "lightweight_binding.pt")
VOCAB_PATH = os.path.join(MODEL_DIR, "vocab.json")
ONNX_FP32_PATH = os.path.join(MODEL_DIR, "lightweight_binding_fp32.onnx")
ONNX_INT8_PATH = os.path.join(MODEL_DIR, "lightweight_binding_int8.onnx")


def export_to_onnx(
    model: LightweightBindingModel,
    vocab_size: int,
    max_len: int = 128,
    pad_token_id: int = 0,
) -> str:
    """PyTorch 모델을 ONNX로 내보낸다."""
    model.eval()

    # 더미 입력 (배치 1, 시퀀스 max_len)
    dummy_input = torch.randint(0, vocab_size, (1, max_len), dtype=torch.long)
    dummy_mask = torch.ones(1, max_len, dtype=torch.long)

    torch.onnx.export(
        model,
        (dummy_input, dummy_mask),
        ONNX_FP32_PATH,
        export_params=True,
        opset_version=13,
        do_constant_folding=True,
        input_names=["input_ids", "attention_mask"],
        output_names=["logits_time", "logits_place", "logits_agent",
                      "logits_purpose", "logits_means", "logits_condition",
                      "logits_result"],
        dynamic_axes={
            "input_ids": {0: "batch_size", 1: "sequence_length"},
            "attention_mask": {0: "batch_size", 1: "sequence_length"},
        },
    )
    print(f"ONNX FP32 모델 저장: {ONNX_FP32_PATH}")
    return ONNX_FP32_PATH


def quantize_to_int8(
    onnx_fp32_path: str,
    onnx_int8_path: str,
    max_len: int = 128,
    num_calibration_samples: int = 50,
) -> str:
    """
    ONNX 모델을 INT8로 양자화한다.

    정적 양자화(Static Quantization)를 사용하며,
    교정 데이터로 활성화값의 스케일링 팩터를 측정한다.
    """
    from onnxruntime.quantization import quantize_static, QuantType, CalibrationDataReader

    # 교정 데이터 리더 (더미 데이터)
    class CalibrationReader(CalibrationDataReader):
        def __init__(self, vocab_size: int, max_len: int, num_samples: int):
            self.vocab_size = vocab_size
            self.max_len = max_len
            self.num_samples = num_samples
            self.idx = 0

        def get_next(self):
            if self.idx >= self.num_samples:
                return None
            self.idx += 1
            input_ids = torch.randint(0, self.vocab_size, (1, self.max_len), dtype=torch.long)
            attention_mask = torch.ones(1, self.max_len, dtype=torch.long)
            return {
                "input_ids": input_ids.numpy(),
                "attention_mask": attention_mask.numpy(),
            }

    # 어휘 사전 로드 (vocab_size용)
    with open(VOCAB_PATH, "r", encoding="utf-8") as f:
        vocab = json.load(f)
    vocab_size = len(vocab)

    calibration_reader = CalibrationReader(vocab_size, max_len, num_calibration_samples)

    quantize_static(
        model_input=onnx_fp32_path,
        model_output=onnx_int8_path,
        calibration_data_reader=calibration_reader,
        weight_type=QuantType.QUInt8,
        activation_type=QuantType.QUInt8,
    )
    print(f"ONNX INT8 양자화 모델 저장: {onnx_int8_path}")
    return onnx_int8_path


def compare_model_sizes() -> None:
    """FP32와 INT8 모델 크기를 비교한다."""
    import os

    for path in [ONNX_FP32_PATH, ONNX_INT8_PATH]:
        if os.path.exists(path):
            size_mb = os.path.getsize(path) / (1024 * 1024)
            print(f"  {os.path.basename(path)}: {size_mb:.2f} MB")


def main() -> None:
    if not os.path.exists(MODEL_PATH):
        print(f"오류: 학습된 모델을 찾을 수 없습니다: {MODEL_PATH}")
        print("먼저 train_neural.py를 실행하여 모델을 학습하세요.")
        return

    # 체크포인트 로드
    checkpoint = torch.load(MODEL_PATH, map_location="cpu")
    vocab = checkpoint["vocab"]
    d_model = checkpoint.get("d_model", 64)
    pad_token_id = checkpoint.get("pad_token_id", 0)
    vocab_size = len(vocab)

    print(f"Vocab size: {vocab_size}")
    print(f"d_model: {d_model}")
    print(f"Pad token id: {pad_token_id}")

    # 모델 생성 및 가중치 로드
    model = LightweightBindingModel(
        vocab_size=vocab_size,
        d_model=d_model,
        pad_token_id=pad_token_id,
    )
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()

    # 1. ONNX FP32 내보내기
    print("\n=== 1. ONNX FP32 내보내기 ===")
    export_to_onnx(model, vocab_size, max_len=128, pad_token_id=pad_token_id)

    # 2. INT8 양자화
    print("\n=== 2. INT8 양자화 ===")
    quantize_to_int8(ONNX_FP32_PATH, ONNX_INT8_PATH, max_len=128)

    # 3. 크기 비교
    print("\n=== 3. 모델 크기 비교 ===")
    compare_model_sizes()

    # 4. ONNX Runtime으로 추론 테스트
    print("\n=== 4. ONNX Runtime 추론 테스트 ===")
    import onnxruntime as ort
    import numpy as np

    session = ort.InferenceSession(ONNX_INT8_PATH)
    dummy_input = np.random.randint(0, vocab_size, (1, 128)).astype(np.int64)
    dummy_mask = np.ones((1, 128), dtype=np.int64)

    outputs = session.run(None, {
        "input_ids": dummy_input,
        "attention_mask": dummy_mask,
    })
    print(f"출력 개수: {len(outputs)}")
    for i, var_type in enumerate(VARIABLE_TYPES):
        print(f"  {var_type}: shape {outputs[i].shape}")

    print("\n✅ ONNX 변환 및 INT8 양자화 완료!")


if __name__ == "__main__":
    main()
