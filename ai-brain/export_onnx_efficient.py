#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
자원 효율적 모델 ONNX export 스크립트 (CPU-only)

양자화된 효율적 모델을 ONNX 형식으로 export하여 엣지 디바이스에서
실행할 수 있도록 한다.

출력:
  - models/korean_encoder_efficient_quantized.onnx (ONNX 모델)
  - data/evaluation/results/onnx_export_result.json (export 결과)

ONNX export는 input_ids, mask만 받는 순수 텐서 기반 forward를 사용하므로,
모델의 forward 시그니처를 간소화한 래퍼 클래스를 사용한다.
"""

from __future__ import annotations

import json
import time
from pathlib import Path

import torch
import torch.nn as nn

import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))

from brain_engine.config_loader import ConfigLoader
from brain_engine.model import HybridConfig, HybridRuleNeuralModel


# ---------------------------------------------------------------------------
# 경로 설정
# ---------------------------------------------------------------------------

MODEL_DIR = Path("models")
RESULTS_DIR = Path("data/evaluation/results")
QUANTIZED_MODEL_PATH = MODEL_DIR / "korean_encoder_efficient_quantized.pt"
ONNX_MODEL_PATH = MODEL_DIR / "korean_encoder_efficient_quantized.onnx"
RESULT_PATH = RESULTS_DIR / "onnx_export_result.json"

MODEL_DIR.mkdir(parents=True, exist_ok=True)
RESULTS_DIR.mkdir(parents=True, exist_ok=True)

# 더미 입력 (ONNX export용)
DUMMY_INPUT_IDS = torch.tensor([[1, 2, 3, 4, 5]], dtype=torch.long)
DUMMY_MASK = torch.tensor([[1, 1, 1, 1, 1]], dtype=torch.long)


# ---------------------------------------------------------------------------
# ONNX export용 래퍼 모델
# ---------------------------------------------------------------------------


class OnnxExportWrapper(nn.Module):
    """ONNX export를 위한 래퍼 모델.

    HybridRuleNeuralModel.forward는 texts, langs 인수를 받지만,
    ONNX는 순수 텐서 입출력만 지원하므로 input_ids, mask만 받도록 래핑한다.
    """

    def __init__(self, model: HybridRuleNeuralModel) -> None:
        super().__init__()
        self.model = model

    def forward(self, input_ids: torch.Tensor, mask: torch.Tensor) -> dict:
        output = self.model(input_ids, mask)
        # ONNX는 dict 출력을 잘 지원하지 않으므로 주요 출력만 튜플로 반환
        return (
            output["nli_logits"],
            output["sentiment_logits"],
            output["pooled"],
        )


# ---------------------------------------------------------------------------
# 모델 로드 헬퍼
# ---------------------------------------------------------------------------


def load_quantized_model(model_path: Path, device: str = "cpu"):
    """양자화된 모델을 로드한다.

    저장된 state_dict에는 int8 텐서가 포함될 수 있으므로,
    float32로 복원하여 로드한다.
    """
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

    if model_path.exists():
        ckpt = torch.load(model_path, map_location=device)
        state_dict = ckpt["state_dict"]

        # int8 텐서를 float32로 복원 (스케일 적용)
        scales = ckpt.get("quantization_scales", {})
        restored_state: dict = {}
        for name, tensor in state_dict.items():
            if tensor.dtype == torch.int8:
                scale = scales.get(name, 1.0)
                restored_state[name] = tensor.float() * scale
            else:
                restored_state[name] = tensor

        # _extra_state 필터링
        restored_state = {k: v for k, v in restored_state.items() if k != "_extra_state"}

        model.load_state_dict(restored_state)
        print(f"  양자화된 모델 로드: {model_path}")
    else:
        print(f"  경고: 모델 파일이 없어 초기화된 상태로 진행: {model_path}")

    model.to(device)
    model.eval()
    return model, config_loader, config


# ---------------------------------------------------------------------------
# ONNX export
# ---------------------------------------------------------------------------


def export_onnx(model: HybridRuleNeuralModel, onnx_path: Path) -> dict:
    """모델을 ONNX 형식으로 export한다."""
    wrapper = OnnxExportWrapper(model)
    wrapper.eval()

    # 더미 입력
    dummy_input_ids = DUMMY_INPUT_IDS
    dummy_mask = DUMMY_MASK

    # ONNX export
    start = time.perf_counter()
    torch.onnx.export(
        wrapper,
        (dummy_input_ids, dummy_mask),
        str(onnx_path),
        export_params=True,
        opset_version=13,
        do_constant_folding=True,
        input_names=["input_ids", "mask"],
        output_names=["nli_logits", "sentiment_logits", "pooled"],
        dynamic_axes={
            "input_ids": {0: "batch_size", 1: "seq_len"},
            "mask": {0: "batch_size", 1: "seq_len"},
            "nli_logits": {0: "batch_size"},
            "sentiment_logits": {0: "batch_size"},
            "pooled": {0: "batch_size"},
        },
    )
    export_time_ms = (time.perf_counter() - start) * 1000.0

    # ONNX 모델 크기
    onnx_size_mb = onnx_path.stat().st_size / (1024 * 1024)

    return {
        "onnx_path": str(onnx_path),
        "onnx_size_mb": round(onnx_size_mb, 4),
        "export_time_ms": round(export_time_ms, 4),
        "opset_version": 13,
    }


# ---------------------------------------------------------------------------
# ONNX 모델 추론 검증 (onnxruntime 사용 가능 시)
# ---------------------------------------------------------------------------


def verify_onnx_inference(onnx_path: Path, model: HybridRuleNeuralModel) -> dict:
    """ONNX 모델이 정상적으로 추론되는지 검증한다.

    onnxruntime이 설치되어 있으면 ONNX 런타임으로 추론,
    없으면 PyTorch 모델로 비교용 추론만 수행.
    """
    try:
        import onnxruntime as ort

        # ONNX 런타임 세션 생성
        session = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])

        # 더미 입력
        input_ids_np = DUMMY_INPUT_IDS.numpy()
        mask_np = DUMMY_MASK.numpy()

        # ONNX 추론
        ort_inputs = {"input_ids": input_ids_np, "mask": mask_np}
        ort_outputs = session.run(None, ort_inputs)

        # PyTorch 모델 추론 (비교용)
        model.eval()
        with torch.no_grad():
            pt_outputs = model(DUMMY_INPUT_IDS, DUMMY_MASK)

        # 출력 형태 비교
        nli_onnx = ort_outputs[0]
        nli_pt = pt_outputs["nli_logits"].numpy()

        shape_match = nli_onnx.shape == nli_pt.shape

        return {
            "onnxruntime_available": True,
            "output_shapes_match": bool(shape_match),
            "onnx_nli_shape": list(nli_onnx.shape),
            "pt_nli_shape": list(nli_pt.shape),
        }

    except ImportError:
        return {
            "onnxruntime_available": False,
            "message": "onnxruntime이 설치되어 있지 않아 ONNX 추론 검증을 건너뜀",
        }


# ---------------------------------------------------------------------------
# 메인
# ---------------------------------------------------------------------------


def main():
    print("=" * 60)
    print("자원 효율적 모델 ONNX export (CPU-only)")
    print("=" * 60)

    device = "cpu"

    # 1. 양자화된 모델 로드
    print("\n[1/3] 양자화된 효율적 모델 로드 중...")
    if not QUANTIZED_MODEL_PATH.exists():
        print(f"  오류: 양자화된 모델 파일이 없습니다: {QUANTIZED_MODEL_PATH}")
        print("  먼저 quantize_efficient_model.py를 실행하세요.")
        return

    model, config_loader, config = load_quantized_model(QUANTIZED_MODEL_PATH, device)
    param_count = model.get_param_count()
    print(f"  파라미터 수: {param_count['total']:,}개")

    # 2. ONNX export
    print("\n[2/3] ONNX export 중...")
    export_result = export_onnx(model, ONNX_MODEL_PATH)
    print(f"  ONNX 모델 저장: {export_result['onnx_path']}")
    print(f"  ONNX 모델 크기: {export_result['onnx_size_mb']} MB")
    print(f"  export 시간: {export_result['export_time_ms']} ms")

    # 3. ONNX 추론 검증
    print("\n[3/3] ONNX 추론 검증 중...")
    verify_result = verify_onnx_inference(ONNX_MODEL_PATH, model)
    if verify_result.get("onnxruntime_available"):
        print(f"  ONNX 런타임 사용 가능: 예")
        print(f"  출력 형태 일치: {verify_result['output_shapes_match']}")
        print(f"  ONNX NLI shape: {verify_result['onnx_nli_shape']}")
        print(f"  PyTorch NLI shape: {verify_result['pt_nli_shape']}")
    else:
        print(f"  {verify_result.get('message')}")

    # 결과 저장
    result = {
        "task": "efficient_model_onnx_export",
        "model_type": "student_low_rank_quantized",
        "source_model": str(QUANTIZED_MODEL_PATH),
        "onnx_model": str(ONNX_MODEL_PATH),
        "export": export_result,
        "verification": verify_result,
        "param_count": param_count,
    }

    with open(RESULT_PATH, "w", encoding="utf-8") as f:
        json.dump(result, f, ensure_ascii=False, indent=2)
    print(f"  결과 저장: {RESULT_PATH}")

    print("\n" + "=" * 60)
    print("ONNX export 결과 요약")
    print("=" * 60)
    print(f"  ONNX 모델: {ONNX_MODEL_PATH} ({export_result['onnx_size_mb']} MB)")
    print(f"  ONNXRuntime 검증: {'성공' if verify_result.get('output_shapes_match') else '건너뜀/실패'}")
    print("=" * 60)


if __name__ == "__main__":
    main()
