"""모듈별 차등 프루닝 + 양자화 (논문 기반).

KIISE 논문 "트랜스포머 기반 모델의 압축 효율 향상을 위한 모듈별 차등
프루닝-양자화 결합 압축 기법의 정확도 분석"의 기법을 적용.

핵심 발견사항:
  1. Encoder 기반 모델: Attention 모듈 제거 비율을 증가시킬 때 정확도 향상
  2. Decoder 기반 모델: FFN 모듈 제거 비율을 더 크게 설정할 때 정확도 유지 유리
  3. 양자화 강도가 높을수록 프루닝-양자화 상호보완 효과 강화
  4. 전역 프루닝보다 모듈별 차등 프루닝이 정보 보존에 우수

작업 흐름:
  1. 학습된 SentencePiece Transformer 모델 로드
  2. 모듈별 차등 프루닝 (Attention vs FFN 서로 다른 비율)
  3. 비감독 평가로 각 비율의 품질 측정
  4. 최적 비율 선택 후 ONNX FP32 + INT8 재내보내기
"""

from __future__ import annotations

import os
import sys
from typing import Optional

import torch
import torch.nn as nn

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from brain_engine.transformer_binding import TransformerBindingModel, VARIABLE_TYPES
from brain_engine.tokenizer_utils import SentencePieceTokenizer
from brain_engine.unsupervised_eval import run_unsupervised_evaluation

MODEL_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "models")


def count_params(module: nn.Module) -> int:
    return sum(p.numel() for p in module.parameters() if p.requires_grad)


def l1_magnitude_prune(
    module: nn.Module,
    prune_ratio: float,
) -> int:
    """
    L1 크기 기반 무구조 프루닝.

    가중치의 L1 크기가 작은 순서대로 prune_ratio 비율만큼 0으로 설정한다.

    Args:
        module: 프루닝 대상 모듈
        prune_ratio: 제거할 가중치 비율 (0.0 ~ 1.0)

    Returns:
        프루닝된 가중치 개수
    """
    if prune_ratio <= 0.0:
        return 0

    # 모든 파라미터 수집
    all_weights = []
    for name, param in module.named_parameters():
        if "weight" in name and param.requires_grad:
            all_weights.append((name, param))

    if not all_weights:
        return 0

    # 전체 가중치의 L1 크기 수집
    all_magnitudes = []
    for name, param in all_weights:
        magnitudes = param.data.abs().view(-1)
        all_magnitudes.append((name, magnitudes))

    # 임계값 계산 (전체 가중치 중 하위 prune_ratio percentile)
    all_vals = torch.cat([m for _, m in all_magnitudes])
    k = int(len(all_vals) * prune_ratio)
    if k == 0:
        return 0
    threshold = torch.kthvalue(all_vals, k)[0].item()

    # 임계값 이하 가중치를 0으로 설정
    pruned_count = 0
    for name, param in module.named_parameters():
        if "weight" in name and param.requires_grad:
            mask = param.data.abs() <= threshold
            # 이미 0인 가중치는 제외
            newly_pruned = mask & (param.data != 0)
            param.data[newly_pruned] = 0.0
            pruned_count += newly_pruned.sum().item()

    return pruned_count


def apply_module_wise_pruning(
    model: TransformerBindingModel,
    attn_ratio: float,
    ffn_ratio: float,
) -> dict:
    """
    모듈별 차등 프루닝 적용.

    Encoder 레이어별로 Attention 모듈과 FFN 모듈에 서로 다른
    프루닝 비율을 적용한다.

    Args:
        model: TransformerBindingModel
        attn_ratio: Attention 모듈 프루닝 비율
        ffn_ratio: FFN 모듈 프루닝 비율

    Returns:
        프루닝 통계 딕셔너리
    """
    stats: dict = {
        "attn_ratio": attn_ratio,
        "ffn_ratio": ffn_ratio,
        "attn_pruned": 0,
        "ffn_pruned": 0,
        "attn_total": 0,
        "ffn_total": 0,
    }

    encoder = model.encoder

    for layer_idx, layer in enumerate(encoder.layers):
        # Attention 모듈 (MultiHeadAttention: w_q, w_k, w_v, w_o)
        attn_module = layer.self_attn
        attn_total = count_params(attn_module)
        attn_pruned = l1_magnitude_prune(attn_module, attn_ratio)
        stats["attn_total"] += attn_total
        stats["attn_pruned"] += attn_pruned

        # FFN 모듈 (PositionwiseFeedForward: linear1, linear2)
        ffn_module = layer.feed_forward
        ffn_total = count_params(ffn_module)
        ffn_pruned = l1_magnitude_prune(ffn_module, ffn_ratio)
        stats["ffn_total"] += ffn_total
        stats["ffn_pruned"] += ffn_pruned

        print(
            f"  Layer {layer_idx}: Attention {attn_pruned}/{attn_total} "
            f"({attn_ratio*100:.0f}%), FFN {ffn_pruned}/{ffn_total} ({ffn_ratio*100:.0f}%)"
        )

    return stats


def evaluate_model(
    model: TransformerBindingModel,
    tokenizer: SentencePieceTokenizer,
) -> float:
    """
    비감독 평가 실행.

    Args:
        model: 평가할 모델 (이미 프루닝 적용됨)
        tokenizer: SentencePiece 토크나이저

    Returns:
        종합 비감독 품질 점수
    """
    result = run_unsupervised_evaluation(
        max_docs_per_lang=None,
        neural_model=model,
        tokenizer=tokenizer,
    )

    # UnsupervisedEvaluationResult 데이터클래스 속성 접근
    return result.unsupervised_quality_score


def export_pruned_model(
    model: TransformerBindingModel,
    tokenizer: SentencePieceTokenizer,
    checkpoint: dict,
    attn_ratio: float,
    ffn_ratio: float,
    suffix: str = "",
) -> tuple[str, str]:
    """
    프루닝된 모델을 ONNX FP32 + INT8로 내보낸다.

    Returns:
        (fp32_path, int8_path)
    """
    import torch.onnx
    from onnxruntime.quantization import quantize_static, QuantType, CalibrationDataReader

    d_model = checkpoint.get("d_model", 128)
    pad_id = checkpoint.get("pad_token_id", 0)
    vocab_size = tokenizer.vocab_size
    max_len = 128

    model.eval()

    # ONNX FP32 내보내기
    fp32_suffix = f"_pruned_attn{int(attn_ratio*100)}_ffn{int(ffn_ratio*100)}"
    fp32_path = os.path.join(
        MODEL_DIR,
        f"transformer_binding_spm{fp32_suffix}{suffix}_fp32.onnx",
    )

    dummy_input = torch.randint(0, vocab_size, (1, max_len), dtype=torch.long)
    dummy_mask = torch.ones(1, max_len, dtype=torch.long)

    torch.onnx.export(
        model,
        (dummy_input, dummy_mask),
        fp32_path,
        export_params=True,
        opset_version=13,
        do_constant_folding=True,
        input_names=["input_ids", "attention_mask"],
        output_names=[
            "logits_time", "logits_place", "logits_agent",
            "logits_purpose", "logits_means", "logits_condition",
            "logits_result",
        ],
        dynamic_axes={
            "input_ids": {0: "batch_size", 1: "sequence_length"},
            "attention_mask": {0: "batch_size", 1: "sequence_length"},
        },
    )
    print(f"  ONNX FP32 저장: {fp32_path}")

    # INT8 양자화
    int8_path = fp32_path.replace("_fp32.onnx", "_int8.onnx")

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
        vocab_size=vocab_size, max_len=max_len, num_samples=30
    )

    quantize_static(
        model_input=fp32_path,
        model_output=int8_path,
        calibration_data_reader=calibration_reader,
        weight_type=QuantType.QUInt8,
        activation_type=QuantType.QUInt8,
    )
    print(f"  ONNX INT8 저장: {int8_path}")

    return fp32_path, int8_path


def main() -> None:
    """모듈별 차등 프루닝 + 양자화 메인."""
    model_path = os.path.join(MODEL_DIR, "transformer_binding_spm.pt")

    if not os.path.exists(model_path):
        print(f"오류: 학습된 모델을 찾을 수 없습니다: {model_path}")
        print("먼저 train_neural.py를 실행하세요.")
        return

    print("=" * 60)
    print("모듈별 차등 프루닝 + 양자화 (논문 기반)")
    print("=" * 60)

    # 1. 학습된 모델 로드
    checkpoint = torch.load(model_path, map_location="cpu")
    tokenizer_model_path = checkpoint.get("tokenizer_model")
    d_model = checkpoint.get("d_model", 128)
    pad_id = checkpoint.get("pad_token_id", 0)

    print(f"\n모델 로드: {model_path}")
    print(f"  d_model: {d_model}, n_heads: {checkpoint.get('n_heads')}, n_layers: {checkpoint.get('n_layers')}")

    tokenizer = SentencePieceTokenizer(model_path=tokenizer_model_path)
    print(f"  Vocab size (SentencePiece): {tokenizer.vocab_size}")

    base_model = TransformerBindingModel(
        vocab_size=tokenizer.vocab_size,
        d_model=d_model,
        n_heads=checkpoint.get("n_heads", 4),
        n_layers=checkpoint.get("n_layers", 2),
        d_ff=checkpoint.get("d_ff", 512),
        max_len=128,
        pad_token_id=pad_id,
    )
    base_model.load_state_dict(checkpoint["model_state_dict"])
    base_model.eval()

    # 전체 파라미터 수
    total_params = count_params(base_model)
    print(f"  총 학습 가능 파라미터: {total_params:,}")

    # 2. 모듈별 차등 프루닝 비율 테스트
    # 논문 기반: Encoder 기반 모델은 Attention 제거 비율 증가 시 정확도 향상
    # 테스트할 (Attention, FFN) 비율 조합
    ratio_combinations = [
        (0.10, 0.90),   # Attention 10%, FFN 90% (논문의 10:90)
        (0.20, 0.80),   # Attention 20%, FFN 80%
        (0.30, 0.70),   # Attention 30%, FFN 70%
        (0.40, 0.60),   # Attention 40%, FFN 60%
        (0.50, 0.50),   # Attention 50%, FFN 50% (전역 프루닝과 유사)
    ]

    print("\n" + "=" * 60)
    print("모듈별 차등 프루닝 비율별 비감독 평가")
    print("=" * 60)

    best_score = -1.0
    best_ratio = None
    results = []

    for attn_ratio, ffn_ratio in ratio_combinations:
        print(f"\n--- Attention:{int(attn_ratio*100)}% / FFN:{int(ffn_ratio*100)}% ---")

        # 모델 복사 (프루닝 적용 전 상태 보존)
        pruned_model = TransformerBindingModel(
            vocab_size=tokenizer.vocab_size,
            d_model=d_model,
            n_heads=checkpoint.get("n_heads", 4),
            n_layers=checkpoint.get("n_layers", 2),
            d_ff=checkpoint.get("d_ff", 512),
            max_len=128,
            pad_token_id=pad_id,
        )
        pruned_model.load_state_dict(checkpoint["model_state_dict"])
        pruned_model.eval()

        # 프루닝 적용
        stats = apply_module_wise_pruning(pruned_model, attn_ratio, ffn_ratio)

        # 프루닝 후 파라미터 비율
        total_pruned = stats["attn_pruned"] + stats["ffn_pruned"]
        total_all = stats["attn_total"] + stats["ffn_total"]
        prune_pct = total_pruned / total_all * 100 if total_all > 0 else 0
        print(f"  전체 프루닝: {total_pruned}/{total_all} ({prune_pct:.1f}%)")

        # 비감독 평가
        print("  비감독 평가 중...")
        try:
            score = evaluate_model(pruned_model, tokenizer)
            print(f"  종합 점수: {score:.4f}")
        except Exception as e:
            print(f"  평가 실패: {e}")
            score = 0.0

        results.append({
            "attn_ratio": attn_ratio,
            "ffn_ratio": ffn_ratio,
            "score": score,
            "prune_pct": prune_pct,
            "model": pruned_model,
        })

        if score > best_score:
            best_score = score
            best_ratio = (attn_ratio, ffn_ratio)

    # 3. 최적 비율 선택
    print("\n" + "=" * 60)
    print("최적 프루닝 비율 선택")
    print("=" * 60)
    print(f"\n최적 비율: Attention:{int(best_ratio[0]*100)}% / FFN:{int(best_ratio[1]*100)}%")
    print(f"최적 종합 점수: {best_score:.4f}")

    # 결과 요약 출력
    print("\n비율별 결과 요약:")
    for r in results:
        print(
            f"  Attn {int(r['attn_ratio']*100):3d}% / FFN {int(r['ffn_ratio']*100):3d}%: "
            f"점수={r['score']:.4f}, 프루닝={r['prune_pct']:.1f}%"
        )

    # 4. 최적 모델로 ONNX 내보내기
    print("\n" + "=" * 60)
    print("최적 모델 ONNX 내보내기 (FP32 + INT8)")
    print("=" * 60)

    best_model = None
    for r in results:
        if (r["attn_ratio"], r["ffn_ratio"]) == best_ratio:
            best_model = r["model"]
            break

    if best_model is not None:
        fp32_path, int8_path = export_pruned_model(
            best_model, tokenizer, checkpoint,
            best_ratio[0], best_ratio[1],
        )

        # 모델 크기 비교
        fp32_size = os.path.getsize(fp32_path) / (1024 * 1024)
        int8_size = os.path.getsize(int8_path) / (1024 * 1024)
        print(f"\n모델 크기:")
        print(f"  FP32: {fp32_size:.2f} MB")
        print(f"  INT8: {int8_size:.2f} MB")
        print(f"  압축률: {fp32_size / int8_size:.2f}x")

        print(f"\n✅ 모듈별 차등 프루닝 + 양자화 완료!")
        print(f"  최적 비율: Attention:{int(best_ratio[0]*100)}% / FFN:{int(best_ratio[1]*100)}%")
        print(f"  종합 점수: {best_score:.4f}")
    else:
        print("오류: 최적 모델을 찾을 수 없습니다.")


if __name__ == "__main__":
    main()