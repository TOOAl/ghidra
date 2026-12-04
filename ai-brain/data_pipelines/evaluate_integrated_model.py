"""
통합 모델 객관적 평가 스크립트 (Evaluate Integrated Model)

삼진법 + SNN + LNS 통합 모델의 정확도와 학습 능력을 측정합니다.

측정 지표:
- Macro F1, Micro F1
- 변수별 Precision, Recall, F1, Support
- Acceptance Rate (신뢰도 임계값별)
- ECE (Expected Calibration Error)
- 기존 모델(retrained_model.pt)과 비교

실행 방법:
    python evaluate_integrated_model.py
"""

from __future__ import annotations

import json
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

_PIPELINE_ROOT = Path(__file__).resolve().parent.parent.parent
if str(_PIPELINE_ROOT) not in sys.path:
    sys.path.insert(0, str(_PIPELINE_ROOT))

import torch
import torch.nn as nn

from brain_engine.integrated_ternary_snn_lns import (
    IntegratedThinkingModel,
    load_annotated_data,
    items_to_tensors,
    LANG_VAR_NAMES,
    compute_variable_loss,
)


# ---------------------------------------------------------------------------
# 데이터 클래스
# ---------------------------------------------------------------------------


@dataclass
class EvalConfig:
    """평가 설정."""
    vocab_size: int = 1000
    d_model: int = 64
    n_heads: int = 2
    n_layers: int = 1
    d_ff: int = 256
    max_len: int = 64
    pad_token_id: int = 0
    device: str = "cpu"
    batch_size: int = 16
    confidence_thresholds: list = field(default_factory=lambda: [0.3, 0.5, 0.7, 0.9])


@dataclass
class VariableMetric:
    """변수별 측정 지표."""
    name: str
    precision: float = 0.0
    recall: float = 0.0
    f1: float = 0.0
    support: int = 0
    tp: int = 0
    fp: int = 0
    fn: int = 0


@dataclass
class EvalResult:
    """평가 결과."""
    model_name: str
    macro_f1: float = 0.0
    macro_precision: float = 0.0
    macro_recall: float = 0.0
    micro_f1: float = 0.0
    micro_precision: float = 0.0
    micro_recall: float = 0.0
    acceptance_rates: dict = field(default_factory=dict)  # {threshold: rate}
    ece: float = 0.0
    variable_metrics: dict = field(default_factory=dict)
    total_items: int = 0
    total_params: int = 0
    inference_time: str = ""


# ---------------------------------------------------------------------------
# 평가기
# ---------------------------------------------------------------------------


class IntegratedModelEvaluator:
    """
    통합 모델 평가기.
    """

    def __init__(self, config: Optional[EvalConfig] = None) -> None:
        self.config = config or EvalConfig()
        self.device = torch.device(self.config.device)
        self.var_names = ["시간", "장소", "행위자", "목적", "수단", "조건", "결과"]

    def load_model(self, model_path: Path) -> IntegratedThinkingModel:
        """모델 로드."""
        model = IntegratedThinkingModel(
            vocab_size=self.config.vocab_size,
            d_model=self.config.d_model,
            n_heads=self.config.n_heads,
            n_layers=self.config.n_layers,
            d_ff=self.config.d_ff,
            max_len=self.config.max_len,
            time_steps=10,
            ternary_threshold_ratio=0.05,
        )
        checkpoint = torch.load(model_path, map_location=self.device)
        model.load_state_dict(checkpoint["model_state_dict"])
        model = model.to(self.device)
        model.eval()
        total_params = checkpoint.get("total_params", 0)
        print(f"모델 로드: {model_path}")
        print(f"  총 파라미터: {total_params:,}개")
        return model, total_params

    def predict(
        self,
        model: IntegratedThinkingModel,
        input_ids: torch.Tensor,
        mask: torch.Tensor,
    ) -> list[dict]:
        """예측 수행."""
        model.eval()
        predictions = []

        with torch.no_grad():
            output = model(input_ids, mask)

            for i in range(input_ids.size(0)):
                pred_item = {}
                for var_name, var_output in output["variable_outputs"].items():
                    logits = var_output["logits"][i]  # [3] (O, B, I)
                    probs = torch.softmax(logits, dim=-1)
                    max_prob, max_idx = torch.max(probs, dim=0)

                    pred_item[var_name] = {
                        "logits": logits.tolist(),
                        "probs": probs.tolist(),
                        "predicted_tag": int(max_idx.item()),  # 0=O, 1=B, 2=I
                        "confidence": float(max_prob.item()),
                    }

                pred_item["confidence"] = output["confidence"][i].item()
                predictions.append(pred_item)

        return predictions

    def evaluate(
        self,
        model: IntegratedThinkingModel,
        input_ids: torch.Tensor,
        targets: dict,
        items: list[dict],
    ) -> EvalResult:
        """전체 평가 수행."""
        model.eval()
        mask = (input_ids != 0).long()

        start_time = time.time()
        predictions = self.predict(model, input_ids, mask)
        elapsed = time.time() - start_time

        # 변수별 TP, FP, FN 누적
        var_stats = {}
        for vn in self.var_names:
            var_stats[vn] = {'tp': 0, 'fp': 0, 'fn': 0, 'support': 0}

        total_items = input_ids.size(0)
        all_confidences = []
        all_correct = []
        acceptance_counts = {t: 0 for t in self.config.confidence_thresholds}

        for idx, (pred, item) in enumerate(zip(predictions, items)):
            gt_lang = item.get("language", "ko")
            lang_var_names = LANG_VAR_NAMES.get(gt_lang, LANG_VAR_NAMES["ko"])

            item_confidences = []
            item_correct = []

            for vi, var_name in enumerate(self.var_names):
                # 예측
                pred_info = pred.get(var_name, {})
                pred_tag = pred_info.get("predicted_tag", 0)
                pred_conf = pred_info.get("confidence", 0.0)

                # 정답 (인덱스 기반 targets에서 해당 변수의 BIO 시퀀스)
                gt_bio = targets[vi]['bio'][idx].tolist() if idx < len(targets[vi]['bio']) else [0] * self.config.max_len
                valid_len = sum(1 for t in input_ids[idx].tolist() if t != self.config.pad_token_id)
                gt_bio = gt_bio[:valid_len]

                # 정답이 변수 존재 여부
                gt_has_entity = any(t in (1, 2) for t in gt_bio)
                if gt_has_entity:
                    var_stats[var_name]['support'] += 1

                # 예측이 변수 존재 여부 (B 또는 I 중 하나라도 있으면 존재)
                pred_has_entity = pred_tag in (1, 2)

                # 토큰 수준 비교 (간소화: 시퀀스 레벨 존재/부재로 비교)
                if pred_has_entity and gt_has_entity:
                    var_stats[var_name]['tp'] += 1
                elif pred_has_entity and not gt_has_entity:
                    var_stats[var_name]['fp'] += 1
                elif not pred_has_entity and gt_has_entity:
                    var_stats[var_name]['fn'] += 1

                # 신뢰도 기반 수용 여부
                item_confidences.append(pred_conf)
                item_correct.append(1.0 if (pred_has_entity == gt_has_entity) else 0.0)

            # Acceptance Rate 계산 (모든 변수가 신뢰도 임계값 이상이면 수용)
            for th in self.config.confidence_thresholds:
                if all(c >= th for c in item_confidences):
                    acceptance_counts[th] += 1

            all_confidences.extend(item_confidences)
            all_correct.extend(item_correct)

        # 변수별 지표 계산
        variable_metrics = {}
        macro_f1_sum = 0.0
        macro_prec_sum = 0.0
        macro_rec_sum = 0.0
        valid_vars = 0

        total_tp = 0
        total_fp = 0
        total_fn = 0

        for vn in self.var_names:
            s = var_stats[vn]
            tp, fp, fn = s['tp'], s['fp'], s['fn']
            support = s['support']

            precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
            recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
            f1 = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0.0

            variable_metrics[vn] = VariableMetric(
                name=vn,
                precision=precision,
                recall=recall,
                f1=f1,
                support=support,
                tp=tp,
                fp=fp,
                fn=fn,
            )

            if support > 0:
                macro_f1_sum += f1
                macro_prec_sum += precision
                macro_rec_sum += recall
                valid_vars += 1

            total_tp += tp
            total_fp += fp
            total_fn += fn

        macro_f1 = macro_f1_sum / max(valid_vars, 1)
        macro_precision = macro_prec_sum / max(valid_vars, 1)
        macro_recall = macro_rec_sum / max(valid_vars, 1)

        micro_precision = total_tp / (total_tp + total_fp) if (total_tp + total_fp) > 0 else 0.0
        micro_recall = total_tp / (total_tp + total_fn) if (total_tp + total_fn) > 0 else 0.0
        micro_f1 = 2 * micro_precision * micro_recall / (micro_precision + micro_recall) if (micro_precision + micro_recall) > 0 else 0.0

        # Acceptance Rate
        acceptance_rates = {}
        for th in self.config.confidence_thresholds:
            acceptance_rates[th] = acceptance_counts[th] / max(total_items, 1)

        # ECE (간단 버전: 신뢰도와 정확도의 차이)
        if all_confidences and all_correct:
            avg_conf = sum(all_confidences) / len(all_confidences)
            avg_correct = sum(all_correct) / len(all_correct)
            ece = abs(avg_conf - avg_correct)
        else:
            ece = 0.0

        # 추론 시간
        inference_time = f"{elapsed:.1f}초"

        return EvalResult(
            model_name="통합 모델 (삼진법+SNN+LNS)",
            macro_f1=macro_f1,
            macro_precision=macro_precision,
            macro_recall=macro_recall,
            micro_f1=micro_f1,
            micro_precision=micro_precision,
            micro_recall=micro_recall,
            acceptance_rates=acceptance_rates,
            ece=ece,
            variable_metrics=variable_metrics,
            total_items=total_items,
            total_params=114902,
            inference_time=inference_time,
        )


# ---------------------------------------------------------------------------
# 결과 출력 및 분석
# ---------------------------------------------------------------------------


def print_result(result: EvalResult) -> None:
    """결과 출력."""
    print("\n" + "=" * 70)
    print(f"📊 모델 평가 결과: {result.model_name}")
    print("=" * 70)
    print(f"  총 파라미터: {result.total_params:,}개")
    print(f"  평가 항목 수: {result.total_items}개")
    print(f"  추론 시간: {result.inference_time}")
    print()

    print("--- 전체 지표 ---")
    print(f"  Macro F1:      {result.macro_f1:.4f}")
    print(f"  Macro Precision: {result.macro_precision:.4f}")
    print(f"  Macro Recall:  {result.macro_recall:.4f}")
    print(f"  Micro F1:      {result.micro_f1:.4f}")
    print(f"  Micro Precision: {result.micro_precision:.4f}")
    print(f"  Micro Recall:  {result.micro_recall:.4f}")
    print(f"  ECE:           {result.ece:.4f}")
    print()

    print("--- Acceptance Rate (신뢰도 임계값별) ---")
    for th, rate in sorted(result.acceptance_rates.items()):
        print(f"  임계값 {th}: {rate:.2%}")
    print()

    print("--- 변수별 지표 ---")
    print(f"  {'변수':<6} {'F1':>6} {'P':>6} {'R':>6} {'Support':>8}")
    for vn in ["시간", "장소", "행위자", "목적", "수단", "조건", "결과"]:
        m = result.variable_metrics.get(vn)
        if m:
            print(f"  {vn:<6} {m.f1:>6.3f} {m.precision:>6.3f} {m.recall:>6.3f} {m.support:>8}")
    print()

    print("--- 목표 달성 여부 ---")
    print(f"  F1 >= 0.75: {'✅' if result.macro_f1 >= 0.75 else '❌'} ({result.macro_f1:.4f})")
    print(f"  Acceptance >= 0.80 (임계값 0.5): {'✅' if result.acceptance_rates.get(0.5, 0) >= 0.80 else '❌'} ({result.acceptance_rates.get(0.5, 0):.4f})")


def analyze_weaknesses(result: EvalResult) -> None:
    """부족한 부분 분석."""
    print("\n" + "=" * 70)
    print("🔍 부족한 부분 분석 및 개선 방안")
    print("=" * 70)

    # Precision이 낮은 변수
    low_precision = [(vn, m.precision) for vn, m in result.variable_metrics.items() if m.precision < 0.3]
    low_recall = [(vn, m.recall) for vn, m in result.variable_metrics.items() if m.recall < 0.5]
    low_f1 = [(vn, m.f1) for vn, m in result.variable_metrics.items() if m.f1 < 0.3]

    print("\n[1] Precision이 낮은 변수 (오버프레디션 의심):")
    if low_precision:
        for vn, p in sorted(low_precision, key=lambda x: x[1]):
            print(f"  - {vn}: Precision={p:.3f}")
    else:
        print("  없음 (모든 변수 Precision >= 0.3)")

    print("\n[2] Recall이 낮은 변수 (변수 누락 의심):")
    if low_recall:
        for vn, r in sorted(low_recall, key=lambda x: x[1]):
            print(f"  - {vn}: Recall={r:.3f}")
    else:
        print("  없음 (모든 변수 Recall >= 0.5)")

    print("\n[3] F1이 낮은 변수 (종합 성능 부족):")
    if low_f1:
        for vn, f in sorted(low_f1, key=lambda x: x[1]):
            print(f"  - {vn}: F1={f:.3f}")
    else:
        print("  없음 (모든 변수 F1 >= 0.3)")

    print("\n[4] 전체적인 문제점:")
    if result.macro_f1 < 0.5:
        print("  - Macro F1이 0.5에 미달함 → 모델 표현력 부족 또는 학습 데이터 부족")
    if result.macro_precision < 0.3:
        print("  - Precision이 낮음 → 모델이 너무 많은 토큰을 변수로 예측 (오버프레디션)")
    if result.ece > 0.3:
        print("  - ECE가 높음 → 신뢰도 점수가 실제 정확도와 불일치 (보정 필요)")
    if result.acceptance_rates.get(0.7, 0) < 0.5:
        print("  - 높은 신뢰도 임계값에서 Acceptance Rate가 낮음 → 모델 확신도 부족")

    print("\n[5] 개선 방안:")
    print("  - 더 많은 주석 데이터 (1,000개 이상) 수집")
    print("  - 모델 구조 확장 (2-3 레이어, d_model=128)")
    print("  - 신뢰도 보정 (Temperature Scaling 등)")
    print("  - B/I 태그 후처리 규칙 정교화")
    print("  - 사전 학습 모델 전이 학습 (인터넷 확보 시)")


# ---------------------------------------------------------------------------
# 메인 실행
# ---------------------------------------------------------------------------


def main():
    print("=" * 70)
    print("📊 통합 모델 객관적 평가")
    print("=" * 70)

    # 설정
    config = EvalConfig(
        device="cpu",
        batch_size=16,
        confidence_thresholds=[0.3, 0.5, 0.7, 0.9],
    )

    evaluator = IntegratedModelEvaluator(config)

    # 모델 로드
    model_path = Path("ai-brain/models/integrated/integrated_ternary_snn_lns.pt")
    if not model_path.exists():
        print(f"⚠️ 모델 파일이 없습니다: {model_path}")
        print("   먼저 integrated_ternary_snn_lns.py로 모델을 학습하세요.")
        return

    model, total_params = evaluator.load_model(model_path)

    # 데이터 로드
    print("\n[데이터 로드]")
    items = load_annotated_data()
    if len(items) == 0:
        print("⚠️ 데이터가 없습니다.")
        return

    split_idx = int(len(items) * 0.8)
    val_items = items[split_idx:]
    val_input_ids, val_targets = items_to_tensors(val_items)

    print(f"  평가 데이터: {len(val_items)}개")

    # 평가 실행
    print("\n[평가 실행]")
    result = evaluator.evaluate(model, val_input_ids, val_targets, val_items)
    result.total_params = total_params

    # 결과 출력
    print_result(result)

    # 부족한 부분 분석
    analyze_weaknesses(result)

    print("\n" + "=" * 70)
    print("평가 완료!")


if __name__ == "__main__":
    main()
