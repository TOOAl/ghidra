"""학습된 신경망 모델을 ONNX로 내보내고 INT8 양자화를 적용한다.

양자화 파이프라인:
  PyTorch 모델 (FP32) → ONNX Export → ONNX Runtime INT8 Quantization

참고: 양자화는 학습된 가중치가 있어야만 가능하므로,
먼저 train_neural.py로 모델을 학습한 후 이 스크립트를 실행한다.

지원 모델:
- TransformerBindingModel (Attention is All You Need, 기본)
- LightweightBindingModel (경량 버전)
"""

from __future__ import annotations

import os

import torch
import torch.nn as nn

from brain_engine.neural_binding import LightweightBindingModel, VARIABLE_TYPES, encode_text
from brain_engine.transformer_binding import TransformerBindingModel
from brain_engine.tokenizer_utils import SentencePieceTokenizer

# 경로
MODEL_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "models")


def _load_model_and_tokenizer(model_path: str):
    """체크포인트에서 모델과 SentencePiece 토크나이저를 로드한다."""
    checkpoint = torch.load(model_path, map_location="cpu")
    model_type = checkpoint.get("model_type", "transformer")
    d_model = checkpoint.get("d_model", 128 if model_type == "transformer" else 64)
    pad_token_id = checkpoint.get("pad_token_id", 0)

    # SentencePiece 토크나이저 로드
    tokenizer_model_path = checkpoint.get("tokenizer_model")
    if tokenizer_model_path and os.path.exists(tokenizer_model_path):
        tokenizer = SentencePieceTokenizer(model_path=tokenizer_model_path)
    else:
        # 토크나이저 모델이 없으면 빈 토크나이저 생성 (추론 불가)
        tokenizer = SentencePieceTokenizer()
        print("경고: SentencePiece 모델 파일을 찾을 수 없습니다.")

    vocab_size = tokenizer.vocab_size

    if model_type == "transformer":
        model = TransformerBindingModel(
            vocab_size=vocab_size,
            d_model=d_model,
            n_heads=checkpoint.get("n_heads", 4),
            n_layers=checkpoint.get("n_layers", 2),
            d_ff=checkpoint.get("d_ff", 512),
            max_len=checkpoint.get("max_len", 128),
            pad_token_id=pad_token_id,
        )
    else:
        model = LightweightBindingModel(
            vocab_size=vocab_size,
            d_model=d_model,
            pad_token_id=pad_token_id,
        )

    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()
    return model, tokenizer, model_type, d_model, pad_token_id, vocab_size


def export_to_onnx(
    model: nn.Module,
    vocab_size: int,
    max_len: int = 128,
    pad_token_id: int = 0,
    onnx_path: str = "",
) -> str:
    """PyTorch 모델을 ONNX로 내보낸다."""
    model.eval()

    # 더미 입력 (배치 1, 시퀀스 max_len)
    dummy_input = torch.randint(0, vocab_size, (1, max_len), dtype=torch.long)
    dummy_mask = torch.ones(1, max_len, dtype=torch.long)

    if not onnx_path:
        onnx_path = os.path.join(MODEL_DIR, "binding_fp32.onnx")

    torch.onnx.export(
        model,
        (dummy_input, dummy_mask),
        onnx_path,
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
    print(f"ONNX FP32 모델 저장: {onnx_path}")
    return onnx_path


def quantize_to_int8(
    onnx_fp32_path: str,
    onnx_int8_path: str,
    vocab_size: int,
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

    calibration_reader = CalibrationReader(
        vocab_size=vocab_size, max_len=max_len, num_samples=num_calibration_samples
    )

    quantize_static(
        model_input=onnx_fp32_path,
        model_output=onnx_int8_path,
        calibration_data_reader=calibration_reader,
        weight_type=QuantType.QUInt8,
        activation_type=QuantType.QUInt8,
    )
    print(f"ONNX INT8 양자화 모델 저장: {onnx_int8_path}")
    return onnx_int8_path


def compare_model_sizes(paths: list[str]) -> None:
    """모델 크기를 비교한다."""
    import os

    for path in paths:
        if os.path.exists(path):
            size_mb = os.path.getsize(path) / (1024 * 1024)
            print(f"  {os.path.basename(path)}: {size_mb:.2f} MB")


def test_onnx_inference(
    onnx_int8_path: str,
    vocab_size: int,
    max_len: int = 128,
) -> None:
    """ONNX Runtime으로 추론 테스트를 수행한다."""
    import onnxruntime as ort
    import numpy as np

    session = ort.InferenceSession(onnx_int8_path)
    dummy_input = np.random.randint(0, vocab_size, (1, max_len)).astype(np.int64)
    dummy_mask = np.ones((1, max_len), dtype=np.int64)

    outputs = session.run(None, {
        "input_ids": dummy_input,
        "attention_mask": dummy_mask,
    })
    print(f"출력 개수: {len(outputs)}")
    for i, var_type in enumerate(VARIABLE_TYPES):
        if i < len(outputs):
            print(f"  {var_type}: shape {outputs[i].shape}")


def main(model_path: str = "") -> None:
    if not model_path:
        model_path = os.path.join(MODEL_DIR, "transformer_binding_spm.pt")
        if not os.path.exists(model_path):
            model_path = os.path.join(MODEL_DIR, "lightweight_binding_spm.pt")

    if not os.path.exists(model_path):
        print(f"오류: 학습된 모델을 찾을 수 없습니다: {model_path}")
        print("먼저 train_neural.py를 실행하여 모델을 학습하세요.")
        return

    print(f"모델 로드: {model_path}")
    model, tokenizer, model_type, d_model, pad_token_id, vocab_size = _load_model_and_tokenizer(
        model_path
    )
    print(f"모델 타입: {model_type}")
    print(f"Vocab size (SentencePiece): {vocab_size}")
    print(f"d_model: {d_model}")
    print(f"Pad token id: {pad_token_id}")

    max_len = 128

    # 1. ONNX FP32 내보내기
    print("\n=== 1. ONNX FP32 내보내기 ===")
    onnx_fp32_path = os.path.join(MODEL_DIR, f"{model_type}_binding_spm_fp32.onnx")
    export_to_onnx(model, vocab_size, max_len=max_len, pad_token_id=pad_token_id, onnx_path=onnx_fp32_path)

    # 2. INT8 양자화
    print("\n=== 2. INT8 양자화 ===")
    onnx_int8_path = os.path.join(MODEL_DIR, f"{model_type}_binding_spm_int8.onnx")
    quantize_to_int8(onnx_fp32_path, onnx_int8_path, vocab_size=vocab_size, max_len=max_len)

    # 3. 크기 비교
    print("\n=== 3. 모델 크기 비교 ===")
    compare_model_sizes([onnx_fp32_path, onnx_int8_path])

    # 4. ONNX Runtime으로 추론 테스트
    print("\n=== 4. ONNX Runtime 추론 테스트 ===")
    test_onnx_inference(onnx_int8_path, vocab_size, max_len=max_len)

    print("\n✅ ONNX 변환 및 INT8 양자화 완료!")


if __name__ == "__main__":
    import sys

    model_path = sys.argv[1] if len(sys.argv) > 1 else ""
    main(model_path)
