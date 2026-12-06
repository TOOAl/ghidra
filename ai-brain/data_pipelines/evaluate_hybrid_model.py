"""
하이브리드 모델 평가 스크립트 (Evaluate Hybrid Rule-Neural Model)

규칙 기반 + 신경망 하이브리드 모델의 성능을 측정합니다.

측정 지표:
- Macro/Micro F1, Precision, Recall
- 변수별 상세 지표
- 신뢰도 임계값별 Acceptance Rate
- 규칙 기반 vs 신경망 vs 하이브리드 예측 소스별 성능 비교

실행 방법:
    python evaluate_hybrid_model.py
"""

from __future__ import annotations

import json
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

_PIPELINE_ROOT = Path(__file__).resolve().parent.parent
if str(_PIPELINE_ROOT) not in sys.path:
    sys.path.insert(0, str(_PIPELINE_ROOT))

import torch
import torch.nn.functional as F

from brain_engine.hybrid_rule_neural import (
    HybridRuleNeuralModel,
    HybridConfig,
    load_items_all,
    items_to_tensors_hybrid,
    stratified_split,
    hybrid_predict,
)
from brain_engine.subword_tokenizer import SubwordTokenizer


@dataclass
class EvalConfig:
    vocab_size: int = 3000
    d_model: int = 64
    n_heads: int = 4
    n_layers: int = 2
    d_ff: int = 256
    max_len: int = 128
    device: str = "cpu"
    entity_threshold: float = 0.99
    rule_conf_thresh: float = 0.60
    abstract_threshold: float = 0.99
    confidence_thresholds: list = field(default_factory=lambda: [0.3, 0.5, 0.7, 0.9])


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


class HybridModelEvaluator:
    def __init__(self, config: Optional[EvalConfig] = None) -> None:
        self.config = config or EvalConfig()
        self.device = torch.device(self.config.device)
        # var_names는 load_model 호출 후 모델에서 설정됨 (하드코딩 제거)
        self.var_names: Optional[list[str]] = None

    def load_model(self, model_path: Path, tokenizer: SubwordTokenizer) -> HybridRuleNeuralModel:
        checkpoint = torch.load(model_path, map_location=self.device)
        ckpt_config = checkpoint.get("config", {})
        config = HybridConfig(
            vocab_size=ckpt_config.get("vocab_size", self.config.vocab_size),
            d_model=ckpt_config.get("d_model", self.config.d_model),
            n_heads=ckpt_config.get("n_heads", self.config.n_heads),
            n_layers=ckpt_config.get("n_layers", self.config.n_layers),
            d_ff=ckpt_config.get("d_ff", self.config.d_ff),
            max_len=ckpt_config.get("max_len", self.config.max_len),
            dropout=ckpt_config.get("dropout", 0.1),
            num_vars=ckpt_config.get("num_vars", 7),
            variable_names=ckpt_config.get("variable_names", None),
        )
        model = HybridRuleNeuralModel(config)
        model.load_state_dict(checkpoint["model_state_dict"])
        model = model.to(self.device)
        model.eval()
        total_params = checkpoint.get("total_params", 0)

        # 모델의 var_names를 평가기에 동기화 (하드코딩 제거)
        self.var_names = list(model.var_names)

        # 캘리브레이터 상태 로드 (Task 1)
        calibrator_state = checkpoint.get("calibrator_state", None)
        if calibrator_state is not None:
            model.rule_calibrator.load_state(calibrator_state)
            print(f"  캘리브레이터 로드: method={calibrator_state.get('method')}, trained={calibrator_state.get('trained')}")
        else:
            print(f"  ⚠️ 캘리브레이터 상태가 체크포인트에 없습니다.")

        # 신경망 존재 확률 캘리브레이터 상태 로드 (Acceptance@0.7)
        exist_calibrator_state = checkpoint.get("exist_calibrator_state", None)
        if exist_calibrator_state is not None:
            model.exist_calibrator.load_state(exist_calibrator_state)
            print(f"  존재 캘리브레이터 로드: method={exist_calibrator_state.get('method')}, trained={exist_calibrator_state.get('trained')}")
        else:
            print(f"  ⚠️ 존재 캘리브레이터 상태가 체크포인트에 없습니다.")

        # 인지 지식 베이스 상태 로드 (Task 3)
        kb_state = checkpoint.get("knowledge_base_state", None)
        if kb_state is not None:
            model.kb_manager.tokenizer = tokenizer
            model.kb_manager.from_dict(kb_state)
            print(f"  지식 베이스 로드: {model.kb_manager.kb.stats.total_entries}개 항목")
        else:
            print(f"  ⚠️ 지식 베이스 상태가 체크포인트에 없습니다.")

        print(f"모델 로드: {model_path}")
        print(f"  총 파라미터: {total_params:,}개")
        return model, total_params

    def evaluate(
        self,
        model: HybridRuleNeuralModel,
        input_ids: torch.Tensor,
        mask: torch.Tensor,
        targets: dict,
        items: list[dict],
        texts: list[str],
        langs: list[str],
    ) -> EvalResult:
        model.eval()
        start_time = time.time()

        predictions = hybrid_predict(
            model,
            input_ids,
            mask,
            texts=texts,
            langs=langs,
            entity_threshold=self.config.entity_threshold,
            rule_conf_thresh=self.config.rule_conf_thresh,
            abstract_threshold=self.config.abstract_threshold,
            temperature=1.0,
        )

        elapsed = time.time() - start_time

        var_stats = {}
        for vn in self.var_names:
            var_stats[vn] = {'tp': 0, 'fp': 0, 'fn': 0, 'support': 0}

        total_items = input_ids.size(0)
        acceptance_counts = {t: 0 for t in self.config.confidence_thresholds}

        for idx, (pred, item) in enumerate(zip(predictions, items)):
            item_confidences = []

            for vn in self.var_names:
                pred_info = pred.get(vn, {})
                pred_tag = pred_info.get("predicted_tag", 0)
                pred_conf = pred_info.get("confidence", 0.0)

                # 정답: 어노테이션에서 직접 확인 (BIO 라벨은 서브워드 토크나이징으로
                # 부정확할 수 있으므로 어노테이션 기준을 사용)
                vi = self.var_names.index(vn)
                gt_val = item.get("variables", {}).get(vn, {}).get("value")
                gt_has_entity = gt_val is not None
                if gt_has_entity:
                    var_stats[vn]['support'] += 1

                # 예측
                pred_has_entity = pred_tag in (1, 2)

                if pred_has_entity and gt_has_entity:
                    var_stats[vn]['tp'] += 1
                elif pred_has_entity and not gt_has_entity:
                    var_stats[vn]['fp'] += 1
                elif not pred_has_entity and gt_has_entity:
                    var_stats[vn]['fn'] += 1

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
            variable_metrics[vn] = VariableMetric(
                name=vn, precision=precision, recall=recall, f1=f1,
                support=support, tp=tp, fp=fp, fn=fn,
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

        acceptance_rates = {th: acceptance_counts[th] / max(total_items, 1) for th in self.config.confidence_thresholds}

        return EvalResult(
            model_name="하이브리드 규칙+신경망 모델",
            macro_f1=macro_f1,
            macro_precision=macro_precision,
            macro_recall=macro_recall,
            micro_f1=micro_f1,
            micro_precision=micro_precision,
            micro_recall=micro_recall,
            acceptance_rates=acceptance_rates,
            variable_metrics=variable_metrics,
            total_items=total_items,
            total_params=251350,
            inference_time=f"{elapsed:.1f}초",
        )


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


def main():
    print("=" * 70)
    print("📊 하이브리드 모델 객관적 평가")
    print("=" * 70)

    config = EvalConfig(device="cpu")
    evaluator = HybridModelEvaluator(config)

    model_path = _PIPELINE_ROOT / "models" / "hybrid" / "hybrid_rule_neural.pt"
    if not model_path.exists():
        print(f"⚠️ 모델 파일이 없습니다: {model_path}")
        return

    tokenizer_path = _PIPELINE_ROOT / "models" / "tokenizer" / "subword_tokenizer.json"
    tokenizer = SubwordTokenizer.load(tokenizer_path)

    model, total_params = evaluator.load_model(model_path, tokenizer)

    items = load_items_all(tokenizer=tokenizer)[0]
    train_items, val_items = stratified_split(items, train_ratio=0.8, seed=42)

    (
        val_input_ids,
        val_targets,
        val_texts,
        val_langs,
        _val_bio_stats,
    ) = items_to_tensors_hybrid(
        val_items, tokenizer, max_len=128, var_names=evaluator.var_names
    )

    print(f"\n  평가 데이터: {len(val_items)}개")

    mask = (val_input_ids != 0).long()
    result = evaluator.evaluate(model, val_input_ids, mask, val_targets, val_items, val_texts, val_langs)
    result.total_params = total_params

    print_result(result)
    print("\n" + "=" * 70)
    print("평가 완료!")


if __name__ == "__main__":
    main()
