"""
통합 모델 v2 평가 스크립트 (Evaluate Integrated Model V2)

서브워드 토크나이저 + 2L d=128 모델 평가.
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
import torch.nn.functional as F

from brain_engine.integrated_model_v2 import (
    IntegratedThinkingModelV2,
    IntegratedModelConfigV2,
    load_annotated_data_v2,
    items_to_tensors_v2,
    stratified_split_v2,
)
from brain_engine.subword_tokenizer import SubwordTokenizer


@dataclass
class EvalConfigV2:
    vocab_size: int = 3000
    d_model: int = 128
    n_heads: int = 4
    n_layers: int = 2
    d_ff: int = 512
    max_len: int = 128
    device: str = "cpu"
    confidence_thresholds: list = field(default_factory=lambda: [0.3, 0.5, 0.7, 0.9])
    entity_threshold: float = 0.6  # B/I 확률이 이 값 이상일 때만 엔티티로 판정


@dataclass
class VariableMetric:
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
    model_name: str
    macro_f1: float = 0.0
    macro_precision: float = 0.0
    macro_recall: float = 0.0
    micro_f1: float = 0.0
    micro_precision: float = 0.0
    micro_recall: float = 0.0
    acceptance_rates: dict = field(default_factory=dict)
    variable_metrics: dict = field(default_factory=dict)
    total_items: int = 0
    total_params: int = 0
    inference_time: str = ""


class IntegratedModelV2Evaluator:
    def __init__(self, config: Optional[EvalConfigV2] = None) -> None:
        self.config = config or EvalConfigV2()
        self.device = torch.device(self.config.device)
        self.var_names = ["시간", "장소", "행위자", "목적", "수단", "조건", "결과"]

    def load_model(self, model_path: Path, tokenizer: SubwordTokenizer) -> IntegratedThinkingModelV2:
        config = IntegratedModelConfigV2(
            vocab_size=self.config.vocab_size,
            d_model=self.config.d_model,
            n_heads=self.config.n_heads,
            n_layers=self.config.n_layers,
            d_ff=self.config.d_ff,
            max_len=self.config.max_len,
            time_steps=8,
            dropout=0.1,
        )
        model = IntegratedThinkingModelV2(config)
        checkpoint = torch.load(model_path, map_location=self.device)
        model.load_state_dict(checkpoint["model_state_dict"])
        model = model.to(self.device)
        model.eval()
        total_params = checkpoint.get("total_params", 0)
        print(f"모델 로드: {model_path}")
        print(f"  총 파라미터: {total_params:,}개")
        return model, total_params

    def predict(self, model, input_ids, mask):
        model.eval()
        predictions = []
        with torch.no_grad():
            output = model(input_ids, mask)
            for i in range(input_ids.size(0)):
                pred_item = {}
                for var_name, var_output in output["variable_outputs"].items():
                    logits = var_output["logits"][i]
                    probs = torch.softmax(logits, dim=-1)
                    # O(0) vs B/I(1) 확률
                    prob_o = probs[0].item()
                    prob_bi = (probs[1] + probs[2]).item()
                    # 임계값 기반 엔티티 판정
                    predicted_tag = 1 if prob_bi >= self.config.entity_threshold else 0
                    confidence = max(prob_o, prob_bi)
                    pred_item[var_name] = {
                        "logits": logits.tolist(),
                        "probs": probs.tolist(),
                        "predicted_tag": predicted_tag,
                        "confidence": confidence,
                        "prob_o": prob_o,
                        "prob_bi": prob_bi,
                    }
                pred_item["confidence"] = output["confidence"][i].item()
                predictions.append(pred_item)
        return predictions

    def evaluate(self, model, input_ids, targets, items):
        model.eval()
        mask = (input_ids != 0).long()
        start_time = time.time()
        predictions = self.predict(model, input_ids, mask)
        elapsed = time.time() - start_time

        var_stats = {}
        for vn in self.var_names:
            var_stats[vn] = {'tp': 0, 'fp': 0, 'fn': 0, 'support': 0}

        total_items = input_ids.size(0)
        acceptance_counts = {t: 0 for t in self.config.confidence_thresholds}

        for idx, (pred, item) in enumerate(zip(predictions, items)):
            gt_lang = item.get("language", "ko")
            lang_var_names = {"ko": ("시간","장소","행위자","목적","수단","조건","결과"),
                             "en": ("time","place","actor","purpose","means","condition","result"),
                             "zh": ("时间","地점","행위자","目的","手段","조건","결과"),
                             "ja": ("時間","장소","행동자","目的","手段","조건","결과"),
                             "ru": ("время","место","актер","цель","средство","условие","결과")}.get(gt_lang, ("시간","장소","행위자","목적","수단","조건","결과"))

            item_confidences = []

            for vi, var_name in enumerate(self.var_names):
                pred_info = pred.get(var_name, {})
                pred_tag = pred_info.get("predicted_tag", 0)
                pred_conf = pred_info.get("confidence", 0.0)

                gt_bio = targets[vi]['bio'][idx].tolist() if idx < len(targets[vi]['bio']) else [0] * self.config.max_len
                valid_len = sum(1 for t in input_ids[idx].tolist() if t != 0)
                gt_bio = gt_bio[:valid_len]

                gt_has_entity = any(t in (1, 2) for t in gt_bio)
                if gt_has_entity:
                    var_stats[var_name]['support'] += 1

                pred_has_entity = pred_tag in (1, 2)

                if pred_has_entity and gt_has_entity:
                    var_stats[var_name]['tp'] += 1
                elif pred_has_entity and not gt_has_entity:
                    var_stats[var_name]['fp'] += 1
                elif not pred_has_entity and gt_has_entity:
                    var_stats[var_name]['fn'] += 1

                item_confidences.append(pred_conf)

            for th in self.config.confidence_thresholds:
                if all(c >= th for c in item_confidences):
                    acceptance_counts[th] += 1

        variable_metrics = {}
        macro_f1_sum = 0.0
        macro_prec_sum = 0.0
        macro_rec_sum = 0.0
        valid_vars = 0
        total_tp = total_fp = total_fn = 0

        for vn in self.var_names:
            s = var_stats[vn]
            tp, fp, fn = s['tp'], s['fp'], s['fn']
            support = s['support']
            precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
            recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
            f1 = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0.0
            variable_metrics[vn] = VariableMetric(name=vn, precision=precision, recall=recall, f1=f1, support=support, tp=tp, fp=fp, fn=fn)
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

        acceptance_rates = {th: acceptance_counts[th] / max(total_items, 1) for th in self.config.confidence_thresholds}

        return EvalResult(
            model_name="통합 모델 v2 (서브워드+2L d=128)",
            macro_f1=macro_f1,
            macro_precision=macro_precision,
            macro_recall=macro_recall,
            micro_f1=micro_f1,
            micro_precision=micro_precision,
            micro_recall=micro_recall,
            acceptance_rates=acceptance_rates,
            variable_metrics=variable_metrics,
            total_items=total_items,
            total_params=839958,
            inference_time=f"{elapsed:.1f}초",
        )


def evaluate_with_thresholds(evaluator, model, input_ids, targets, items, thresholds=[0.3, 0.5, 0.7, 0.8, 0.9]):
    """다양한 엔티티 임계값으로 평가하여 최적값 찾기."""
    print("\n--- 엔티티 임계값별 성능 ---")
    print(f"  {'임계값':>8} {'F1':>7} {'Precision':>10} {'Recall':>7} {'Support':>8}")
    
    best_result = None
    best_f1 = 0
    
    for th in thresholds:
        evaluator.config.entity_threshold = th
        result = evaluator.evaluate(model, input_ids, targets, items)
        print(f"  {th:>8.1f} {result.macro_f1:>7.3f} {result.macro_precision:>10.3f} {result.macro_recall:>7.3f} {result.total_items:>8}")
        
        if result.macro_f1 > best_f1:
            best_f1 = result.macro_f1
            best_result = result
    
    print(f"\n  최적 임계값: {best_result is not None}")
    return best_result


def print_result(result: EvalResult) -> None:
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
    print("\n" + "=" * 70)
    print("🔍 부족한 부분 분석 및 개선 방안")
    print("=" * 70)
    low_precision = [(vn, m.precision) for vn, m in result.variable_metrics.items() if m.precision < 0.3]
    low_recall = [(vn, m.recall) for vn, m in result.variable_metrics.items() if m.recall < 0.5]
    low_f1 = [(vn, m.f1) for vn, m in result.variable_metrics.items() if m.f1 < 0.3]
    print("\n[1] Precision이 낮은 변수:")
    for vn, p in sorted(low_precision, key=lambda x: x[1]):
        print(f"  - {vn}: Precision={p:.3f}")
    if not low_precision:
        print("  없음")
    print("\n[2] Recall이 낮은 변수:")
    for vn, r in sorted(low_recall, key=lambda x: x[1]):
        print(f"  - {vn}: Recall={r:.3f}")
    if not low_recall:
        print("  없음")
    print("\n[3] F1이 낮은 변수:")
    for vn, f in sorted(low_f1, key=lambda x: x[1]):
        print(f"  - {vn}: F1={f:.3f}")
    if not low_f1:
        print("  없음")
    print("\n[4] 전체적인 문제점:")
    if result.macro_f1 < 0.5:
        print("  - Macro F1이 0.5 미만 → 과대적합 또는 표현력 부족")
    if result.macro_precision < 0.3:
        print("  - Precision이 낮음 → 오버프레디션 심각")
    print("\n[5] 개선 방안:")
    print("  - 데이터 대폭 확충 (2,000개 이상) - 가장 시급")
    print("  - Early stopping 및 정밀도 가중치 조정")
    print("  - 드롭아웃 증가, 가중치 감쇠 강화")
    print("  - 모델 크기 적절히 축소 (과대적합 방지)")


def main():
    print("=" * 70)
    print("📊 통합 모델 v2 객관적 평가")
    print("=" * 70)

    config = EvalConfigV2(device="cpu")
    evaluator = IntegratedModelV2Evaluator(config)

    model_path = Path("ai-brain/models/integrated_v2/integrated_model_v2.pt")
    if not model_path.exists():
        print(f"⚠️ 모델 파일이 없습니다: {model_path}")
        return

    tokenizer_path = Path("ai-brain/models/tokenizer/subword_tokenizer.json")
    tokenizer = SubwordTokenizer.load(tokenizer_path)

    model, total_params = evaluator.load_model(model_path, tokenizer)

    items = load_annotated_data_v2(data_dir=Path("ai-brain/data/annotated"), tokenizer=tokenizer)[0]
    split_idx = int(len(items) * 0.8)
    # 이미 stratified split된 데이터를 다시 로드하므로, 여기서도 stratified split 사용
    train_items, val_items = stratified_split_v2(items, train_ratio=0.8, seed=42)

    val_input_ids, val_targets = items_to_tensors_v2(val_items, tokenizer)

    print(f"\n  평가 데이터: {len(val_items)}개")

    result = evaluate_with_thresholds(
        evaluator, model, val_input_ids, val_targets, val_items,
        thresholds=[0.3, 0.5, 0.7, 0.8, 0.9],
    )
    result.total_params = total_params

    print_result(result)
    analyze_weaknesses(result)
    print("\n" + "=" * 70)
    print("평가 완료!")


if __name__ == "__main__":
    main()
