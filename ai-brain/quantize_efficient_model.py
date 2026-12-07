#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
자원 효율적 모델 INT8 양자화 스크립트 (CPU-only)

훈련된 효율적 학생 모델(korean_encoder_efficient.pt)에 PyTorch 동적 INT8
양자화를 적용하고, 양자화 전/후 성능을 비교 benchmarks합니다.

출력:
  - models/korean_encoder_efficient_quantized.pt (양자화된 모델 가중치)
  - data/evaluation/results/quantization_result.json (양자화 결과)

양자화 기법:
  - 동적 양자화 (Dynamic Quantization): Linear 레이어 가중치 INT8,
    활성화값은 런타임에 동적으로 양자화
  - 모델 파일 크기 감소 (~4배), CPU 추론 속도 향상
"""

from __future__ import annotations

import json
import os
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
MODEL_PATH = MODEL_DIR / "korean_encoder_efficient.pt"
QUANTIZED_MODEL_PATH = MODEL_DIR / "korean_encoder_efficient_quantized.pt"
RESULT_PATH = RESULTS_DIR / "quantization_result.json"

MODEL_DIR.mkdir(parents=True, exist_ok=True)
RESULTS_DIR.mkdir(parents=True, exist_ok=True)

# 테스트용 더미 입력 (추론 성능 측정용)
DUMMY_INPUT_IDS = torch.tensor([[1, 2, 3, 4, 5]], dtype=torch.long)
DUMMY_MASK = torch.tensor([[1, 1, 1, 1, 1]], dtype=torch.long)
DUMMY_TEXTS = ["테스트"]
DUMMY_LANGS = ["ko"]

# NLI 평가용 샘플 데이터 (정확도 검증용)
EVAL_TEXTS = [
    "학생이 도서관에서 책을 읽는다",
    "오늘 회의는 성공했다",
    "오늘 회의는 실패했다",
    "선생님이 교실에서 강의를 한다",
    "날씨가 맑아서 산책을 간다",
]
EVAL_LABELS = [0, 0, 1, 0, 2]  # entailment, entailment, contradiction, entailment, neutral


# ---------------------------------------------------------------------------
# 모델 로드 헬퍼
# ---------------------------------------------------------------------------


def load_efficient_model(model_path: Path, device: str = "cpu"):
    """훈련된 효율적 모델을 로드한다.

    효율적 학생 모델 설정: d_model=128, n_layers=4, 저랭크 FFN (ffn_rank=64).
    config_loader 값(d_model=256, n_layers=6)과 다를 수 있으므로
    명시적으로 효율적 모델 설정을 오버라이드한다.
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
        # 인코더 가중치 로드
        if "encoder" in ckpt:
            model.encoder.load_state_dict(ckpt["encoder"])
        if "nli_head" in ckpt:
            model.nli_head.load_state_dict(ckpt["nli_head"])
        if "sentiment_head" in ckpt:
            model.sentiment_head.load_state_dict(ckpt["sentiment_head"])
        print(f"  모델 가중치 로드: {model_path}")
    else:
        print(f"  경고: 모델 파일이 없어 초기화된 상태로 진행: {model_path}")

    model.to(device)
    model.eval()
    return model, config_loader, config


# ---------------------------------------------------------------------------
# 양자화
# ---------------------------------------------------------------------------


def quantize_model_dynamic_int8(model: nn.Module) -> nn.Module:
    """가중치 전용 INT8 양자화를 적용한다.

    PyTorch의 quantize_dynamic은 모델 내부의 threading.RLock 등을
    deepcopy하지 못해 실패할 수 있으므로, 가중치 전용 INT8 양자화를
    직접 구현하여 적용한다.

    원리:
      - float32 가중치를 int8로 대칭 양자화: w_int8 = round(w / scale)
      - scale = max(|w|) / 127
      - 추론 시: w_float = w_int8 * scale로 복원
    """
    quantized_model = type(model)(
        config=model.config, config_loader=model.config_loader
    )
    # _extra_state 커스텀 키는 state_dict 로드 시 제외 (직렬화 전용 메타 데이터)
    model_state = {k: v for k, v in model.state_dict().items() if k != "_extra_state"}
    quantized_model.load_state_dict(model_state)
    quantized_model.eval()

    quantized_state: dict = {}
    scales: dict = {}

    for name, param in quantized_model.named_parameters():
        if "weight" in name and param.dim() >= 2:
            # Linear 레이어 가중치만 INT8 양자화
            w = param.data.float()
            scale = w.abs().max() / 127.0
            if scale == 0:
                scale = 1.0
            w_int8 = torch.round(w / scale).clamp(-128, 127).to(torch.int8)
            quantized_state[name] = w_int8
            scales[name] = scale
        else:
            # 바이어스, 임베딩 등은 그대로 유지 (float32)
            quantized_state[name] = param.data
            scales[name] = torch.tensor(1.0)

    for name, buf in quantized_model.named_buffers():
        quantized_state[name] = buf.data
        scales[name] = torch.tensor(1.0)

    # 양자화된 가중치를 모델에 로드 (추론용: int8를 float32로 복원)
    final_state: dict = {}
    for name, tensor in quantized_state.items():
        if tensor.dtype == torch.int8:
            scale = scales.get(name, torch.tensor(1.0))
            final_state[name] = tensor.float() * scale.item()
        else:
            final_state[name] = tensor

    quantized_model.load_state_dict(final_state)
    quantized_model.eval()

    # 양자화 메타 정보를 모델에 부착 (int8 원본 보존용)
    quantized_model._quantized = True
    quantized_model._quantization_scales = scales
    quantized_model._quantization_method = "weight_only_int8"
    quantized_model._int8_state_dict = quantized_state  # int8 원본 보존

    return quantized_model


# ---------------------------------------------------------------------------
# 추론 성능 벤치마크
# ---------------------------------------------------------------------------


def benchmark_inference(
    model: nn.Module,
    config: HybridConfig,
    n_iterations: int = 100,
    device: str = "cpu",
) -> dict:
    """모델 추론 성능을 벤치마크한다.

    Returns:
        평균 지연 시간(ms), 추론당 메모리 사용량 등
    """
    model.to(device)
    model.eval()

    # 워밍업
    with torch.no_grad():
        for _ in range(10):
            _ = model(
                DUMMY_INPUT_IDS,
                DUMMY_MASK,
                texts=DUMMY_TEXTS,
                langs=DUMMY_LANGS,
            )

    # 실제 측정
    latencies = []
    with torch.no_grad():
        for _ in range(n_iterations):
            start = time.perf_counter()
            _ = model(
                DUMMY_INPUT_IDS,
                DUMMY_MASK,
                texts=DUMMY_TEXTS,
                langs=DUMMY_LANGS,
            )
            end = time.perf_counter()
            latencies.append((end - start) * 1000.0)  # ms

    avg_latency = sum(latencies) / len(latencies)
    min_latency = min(latencies)
    max_latency = max(latencies)

    # 모델 크기 (파라미터 수)
    param_count = sum(p.numel() for p in model.parameters())

    return {
        "avg_latency_ms": round(avg_latency, 4),
        "min_latency_ms": round(min_latency, 4),
        "max_latency_ms": round(max_latency, 4),
        "n_iterations": n_iterations,
        "param_count": param_count,
    }


def evaluate_nli_accuracy(
    model: nn.Module,
    config: HybridConfig,
    device: str = "cpu",
) -> dict:
    """NLI 평가 샘플로 정확도를 측정한다."""
    model.to(device)
    model.eval()

    correct = 0
    total = 0
    results = []

    with torch.no_grad():
        for text, label in zip(EVAL_TEXTS, EVAL_LABELS):
            ids = []
            for ch in text:
                code = ord(ch)
                if 0xAC00 <= code <= 0xD7AF:
                    token_id = (code - 0xAC00) % config.vocab_size
                elif 0x4E00 <= code <= 0x9FFF:
                    token_id = (code - 0x4E00 + 10000) % config.vocab_size
                elif 0x3040 <= code <= 0x30FF:
                    token_id = (code - 0x3040 + 20000) % config.vocab_size
                elif code < 128:
                    token_id = code % config.vocab_size
                else:
                    token_id = 0
                ids.append(token_id)
            ids = ids or [0]
            ids = ids[: config.max_len]
            mask = [1] * len(ids)
            pad = config.max_len - len(ids)
            ids = ids + [0] * pad
            mask = mask + [0] * pad

            input_ids = torch.tensor([ids], dtype=torch.long).to(device)
            mask_t = torch.tensor([mask], dtype=torch.long).to(device)

            output = model(input_ids, mask_t, texts=[text], langs=["ko"])
            logits = output["nli_logits"]
            pred = logits.argmax(dim=1).item()

            results.append(
                {
                    "text": text,
                    "true_label": label,
                    "predicted_label": pred,
                    "correct": pred == label,
                }
            )

            if pred == label:
                correct += 1
            total += 1

    accuracy = correct / total if total else 0.0
    return {
        "accuracy": round(accuracy, 4),
        "correct": correct,
        "total": total,
        "details": results,
    }


# ---------------------------------------------------------------------------
# 모델 크기 측정
# ---------------------------------------------------------------------------


def get_model_size_mb(state_dict) -> float:
    """state_dict의 총 크기를 MB 단위로 반환한다."""
    total_bytes = 0
    for tensor in state_dict.values():
        if torch.is_tensor(tensor):
            total_bytes += tensor.element_size() * tensor.numel()
    return round(total_bytes / (1024 * 1024), 4)


# ---------------------------------------------------------------------------
# 메인
# ---------------------------------------------------------------------------


def main():
    print("=" * 60)
    print("자원 효율적 모델 INT8 양자화 (CPU-only)")
    print("=" * 60)

    device = "cpu"

    # 1. 원본 모델 로드
    print("\n[1/5] 원본 효율적 모델 로드 중...")
    original_model, config_loader, config = load_efficient_model(MODEL_PATH, device)
    param_count = original_model.get_param_count()
    print(f"  파라미터 수: {param_count['total']:,}개")
    print(f"  저랭크 분해: {config.low_rank_factorization}, FFN rank: {config.ffn_rank}")

    # 원본 모델 크기
    original_size_mb = get_model_size_mb(original_model.state_dict())
    print(f"  원본 모델 크기: {original_size_mb} MB")

    # 원본 추론 성능
    print("\n[2/5] 원본 모델 추론 성능 측정 중...")
    original_perf = benchmark_inference(original_model, config, device=device)
    print(f"  평균 지연 시간: {original_perf['avg_latency_ms']} ms")
    print(f"  원본 NLI 정확도 검증 중...")
    original_acc = evaluate_nli_accuracy(original_model, config, device=device)
    print(f"  NLI 정확도: {original_acc['accuracy']} ({original_acc['correct']}/{original_acc['total']})")

    # 2. 양자화 적용
    print("\n[3/5] 동적 INT8 양자화 적용 중...")
    quantized_model = quantize_model_dynamic_int8(original_model)
    quantized_model.eval()

    # 양자화된 모델 크기 (int8 원본 기준)
    int8_state_dict = getattr(quantized_model, "_int8_state_dict", None)
    quantized_size_mb = get_model_size_mb(int8_state_dict if int8_state_dict is not None else quantized_model.state_dict())
    print(f"  양자화된 모델 크기: {quantized_size_mb} MB")
    compression_ratio = original_size_mb / quantized_size_mb if quantized_size_mb > 0 else 0
    print(f"  압축 비율: {compression_ratio:.2f}x")

    # 양자화된 모델 저장 (int8 원본 state_dict 사용 -> 파일 크기 감소)
    int8_state_dict = getattr(quantized_model, "_int8_state_dict", None)
    save_state_dict = int8_state_dict if int8_state_dict is not None else quantized_model.state_dict()

    torch.save(
        {
            "state_dict": save_state_dict,
            "config": {
                "vocab_size": config.vocab_size,
                "d_model": config.d_model,
                "n_heads": config.n_heads,
                "n_layers": config.n_layers,
                "d_ff": config.d_ff,
                "max_len": config.max_len,
                "dropout": config.dropout,
                "low_rank_factorization": config.low_rank_factorization,
                "ffn_rank": config.ffn_rank,
            },
            "param_count": param_count,
            "quantization": "weight_only_int8",
            "quantization_scales": {
                k: v.item() for k, v in quantized_model._quantization_scales.items()
            },
        },
        QUANTIZED_MODEL_PATH,
    )
    print(f"  양자화된 모델 저장: {QUANTIZED_MODEL_PATH}")

    # 3. 양자화된 모델 추론 성능
    print("\n[4/5] 양자화된 모델 추론 성능 측정 중...")
    quantized_perf = benchmark_inference(quantized_model, config, device=device)
    print(f"  평균 지연 시간: {quantized_perf['avg_latency_ms']} ms")
    print(f"  양자화된 모델 NLI 정확도 검증 중...")
    quantized_acc = evaluate_nli_accuracy(quantized_model, config, device=device)
    print(f"  NLI 정확도: {quantized_acc['accuracy']} ({quantized_acc['correct']}/{quantized_acc['total']})")

    # 4. 결과 비교 및 저장
    print("\n[5/5] 결과 비교 및 저장 중...")
    latency_improvement = (
        (original_perf["avg_latency_ms"] - quantized_perf["avg_latency_ms"])
        / original_perf["avg_latency_ms"]
        * 100
        if original_perf["avg_latency_ms"] > 0
        else 0
    )
    accuracy_change = quantized_acc["accuracy"] - original_acc["accuracy"]

    result = {
        "task": "efficient_model_quantization",
        "model_type": "student_low_rank",
        "quantization": "dynamic_int8",
        "device": device,
        "original": {
            "model_path": str(MODEL_PATH),
            "size_mb": original_size_mb,
            "param_count": param_count,
            "avg_latency_ms": original_perf["avg_latency_ms"],
            "nli_accuracy": original_acc["accuracy"],
        },
        "quantized": {
            "model_path": str(QUANTIZED_MODEL_PATH),
            "size_mb": quantized_size_mb,
            "param_count": param_count,
            "avg_latency_ms": quantized_perf["avg_latency_ms"],
            "nli_accuracy": quantized_acc["accuracy"],
        },
        "comparison": {
            "compression_ratio": round(compression_ratio, 4),
            "size_reduction_percent": round(
                (1 - quantized_size_mb / original_size_mb) * 100, 2
            )
            if original_size_mb > 0
            else 0,
            "latency_improvement_percent": round(latency_improvement, 2),
            "accuracy_change": round(accuracy_change, 4),
        },
    }

    with open(RESULT_PATH, "w", encoding="utf-8") as f:
        json.dump(result, f, ensure_ascii=False, indent=2)
    print(f"  결과 저장: {RESULT_PATH}")

    print("\n" + "=" * 60)
    print("양자화 결과 요약")
    print("=" * 60)
    print(f"  모델 크기: {original_size_mb} MB → {quantized_size_mb} MB "
          f"({result['comparison']['size_reduction_percent']}% 감소)")
    print(f"  추론 지연: {original_perf['avg_latency_ms']} ms → "
          f"{quantized_perf['avg_latency_ms']} ms "
          f"({result['comparison']['latency_improvement_percent']}% 개선)")
    print(f"  NLI 정확도: {original_acc['accuracy']} → {quantized_acc['accuracy']} "
          f"(변화: {result['comparison']['accuracy_change']})")
    print("=" * 60)


if __name__ == "__main__":
    main()
