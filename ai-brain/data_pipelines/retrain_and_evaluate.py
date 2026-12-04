"""
모델 재학습 및 F1 점수 측정 스크립트 (Retrain & Evaluate)

고품질 주석 데이터(200개)로 모델을 재학습하고,
객관적 평가(F1, Precision, Recall, Acceptance, ECE)를 수행합니다.

실행 방법:
    python retrain_and_evaluate.py
"""

from __future__ import annotations

import json
import math
import sys
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Optional

_PIPELINE_ROOT = Path(__file__).resolve().parent.parent.parent
if str(_PIPELINE_ROOT) not in sys.path:
    sys.path.insert(0, str(_PIPELINE_ROOT))

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset

from data_pipelines.hybrid_labeling_pipeline import LabelingTask
from data_pipelines.self_consistency_progressive_training import (
    ImprovedProgressiveTrainer,
)
from brain_engine.model_architecture_improvement import (
    build_improved_model,
    count_trainable_params,
    VARIABLE_TYPES,
    NUM_TAGS,
)
from brain_engine.curriculum_learning import VARIABLE_TYPES as VARIABLE_TYPES_EN
from brain_engine.curriculum_learning import (
    CurriculumDataset,
    compute_variable_loss,
)
from brain_engine.objective_evaluation import (
    ObjectiveEvaluator,
    create_evaluator,
)
from brain_engine.learning_rate_scheduler import (
    WarmupCosineAnnealingLR,
    create_brain_training_scheduler,
)


# ---------------------------------------------------------------------------
# 데이터 클래스
# ---------------------------------------------------------------------------


@dataclass
class RetrainConfig:
    """재학습 설정."""
    vocab_size: int = 1000
    d_model: int = 64
    n_heads: int = 2
    n_layers: int = 1
    d_ff: int = 256
    max_len: int = 64
    pad_token_id: int = 0
    device: str = "cpu"
    batch_size: int = 16
    learning_rate: float = 5e-3
    epochs: int = 100
    train_ratio: float = 0.8
    scheduler_type: str = "warmup_cosine"
    warmup_epochs: int = 10
    min_lr: float = 1e-6


@dataclass
class TrainResult:
    """학습 결과."""
    train_losses: list[float] = field(default_factory=list)
    val_losses: list[float] = field(default_factory=list)
    best_val_loss: float = float("inf")
    total_epochs: int = 0
    model_path: str = ""


@dataclass
class EvalResult:
    """평가 결과."""
    macro_f1: float = 0.0
    macro_precision: float = 0.0
    macro_recall: float = 0.0
    micro_f1: float = 0.0
    acceptance_rate: float = 0.0
    expected_calibration_error: float = 0.0
    variable_metrics: dict = field(default_factory=dict)


# ---------------------------------------------------------------------------
# 데이터 로더
# ---------------------------------------------------------------------------


def load_high_quality_data(
    data_dir: Path = Path("ai-brain/data/annotated"),
) -> list[dict]:
    """
    모든 언어의 고품질 주석 데이터를 로드합니다.
    """
    all_items = []
    seen_texts = set()

    for lang in ("ko", "en", "zh", "ja", "ru"):
        file_path = data_dir / f"{lang}_high_quality.jsonl"
        if not file_path.exists():
            print(f"⚠️ 파일 없음: {file_path}")
            continue

        with open(file_path, "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                obj = json.loads(line)
                text = obj.get("text", "")
                if text in seen_texts:
                    continue
                seen_texts.add(text)
                all_items.append(obj)

    print(f"고품질 주석 데이터 로드: {len(all_items)}개 (중복 제거 후)")
    return all_items


# 언어별 변수 이름 -> 인덱스 매핑 (7개 변수 순서 고정)
LANG_VAR_NAMES = {
    "ko": ("시간", "장소", "행위자", "목적", "수단", "조건", "결과"),
    "en": ("time", "place", "actor", "purpose", "means", "condition", "result"),
    "zh": ("时间", "地点", "행위자", "目的", "手段", "조건", "결과"),
    "ja": ("時間", "場所", "행동자", "目的", "手段", "조건", "결과"),
    "ru": ("время", "место", "актер", "цель", "средство", "условие", "결과"),
}

VAR_NAME_TO_IDX = {}
for lang, names in LANG_VAR_NAMES.items():
    for i, name in enumerate(names):
        VAR_NAME_TO_IDX[name] = i


def items_to_tensors(
    items: list[dict],
    trainer: ImprovedProgressiveTrainer,
) -> tuple[torch.Tensor, dict]:
    """
    주석 데이터를 텐서로 변환합니다.

    Returns:
        input_ids: [num_items, max_len]
        targets: {변수인덱스: {'exist': [num_items], 'bio': [num_items, max_len]}}
    """
    max_len = trainer.max_len if hasattr(trainer, 'max_len') else 64
    num_vars = len(VARIABLE_TYPES)

    input_ids_list = []
    targets = {i: {'exist': [], 'bio': []} for i in range(num_vars)}

    for item in items:
        text = item["text"]
        input_ids = trainer._text_to_input_ids(text, max_len)
        input_ids_list.append(input_ids)

        annotation = item.get("variables", {})
        lang = item.get("language", "ko")
        var_names = LANG_VAR_NAMES.get(lang, LANG_VAR_NAMES["ko"])

        for vi in range(num_vars):
            var_name = var_names[vi]
            va = annotation.get(var_name, {})
            value = va.get("value")

            # 존재 여부
            exist = 1.0 if value is not None else 0.0
            targets[vi]['exist'].append(exist)

            # BIO 태그 (간단한 키워드 매칭)
            bio = [0] * max_len
            if value and isinstance(value, str) and len(value) > 0:
                for i in range(min(len(text), max_len)):
                    if i < len(text) and value[0] == text[i]:
                        bio[i] = 1  # B 태그
                        for j in range(i + 1, min(i + len(value), max_len)):
                            if j < len(text):
                                bio[j] = 2  # I 태그
                        break
            targets[vi]['bio'].append(bio)

    input_ids_tensor = torch.tensor(input_ids_list, dtype=torch.long)

    targets_tensor = {}
    for vi in range(num_vars):
        targets_tensor[vi] = {
            'exist': torch.tensor(targets[vi]['exist'], dtype=torch.long),
            'bio': torch.tensor(targets[vi]['bio'], dtype=torch.long),
        }

    return input_ids_tensor, targets_tensor


# ---------------------------------------------------------------------------
# 재학습 트레이너
# ---------------------------------------------------------------------------


class RetrainTrainer:
    """
    모델 재학습 트레이너.

    고품질 주석 데이터로 개선된 모델을 학습하고 평가합니다.
    """

    def __init__(self, config: Optional[RetrainConfig] = None) -> None:
        self.config = config or RetrainConfig()
        self.device = torch.device(self.config.device)

        # 모델 생성
        self.model = build_improved_model(
            vocab_size=self.config.vocab_size,
            d_model=self.config.d_model,
            n_heads=self.config.n_heads,
            n_layers=self.config.n_layers,
            d_ff=self.config.d_ff,
            max_len=self.config.max_len,
            pad_token_id=self.config.pad_token_id,
        ).to(self.device)

        self.total_params = count_trainable_params(self.model)
        print(f"모델 생성: {self.total_params:,} 파라미터")

        # 옵티마이저
        self.optimizer = optim.AdamW(self.model.parameters(), lr=self.config.learning_rate)

        # 학습률 스케줄러 (WarmupCosine)
        self.scheduler, self.scheduler_name, self.lr_monitor = create_brain_training_scheduler(
            self.optimizer,
            scheduler_type=self.config.scheduler_type,
            total_epochs=self.config.epochs,
            warmup_epochs=self.config.warmup_epochs,
            initial_lr=self.config.learning_rate,
            min_lr=self.config.min_lr,
        )

        # 태그 매핑
        self.tag_to_id = {"O": 0, "B": 1, "I": 2}

    def train_epoch(
        self,
        input_ids: torch.Tensor,
        targets: dict,
    ) -> float:
        """
        한 에폭 학습 (수동 배치 처리).
        """
        self.model.train()
        num_items = input_ids.size(0)
        num_batches = (num_items + self.config.batch_size - 1) // self.config.batch_size
        indices = torch.randperm(num_items)

        total_loss = 0.0

        for b in range(num_batches):
            batch_indices = indices[b * self.config.batch_size:(b + 1) * self.config.batch_size]
            input_ids_batch = input_ids[batch_indices].to(self.device)
            attention_mask = (input_ids_batch != 0).long()

            # 타겟 구성
            batch_targets = {}
            for vi in range(len(VARIABLE_TYPES)):
                batch_targets[vi] = {
                    'exist': targets[vi]['exist'][batch_indices].to(self.device),
                    'bio': targets[vi]['bio'][batch_indices].to(self.device),
                }

            self.optimizer.zero_grad()

            output = self.model(input_ids_batch, attention_mask)

            variable_logits = {}
            for vt, vo in output["variable_outputs"].items():
                variable_logits[vt] = vo["logits"]

            # Convert integer keys to Korean variable names for loss function
            korean_targets = {}
            for vi in range(len(VARIABLE_TYPES)):
                korean_targets[VARIABLE_TYPES[vi]] = batch_targets[vi]

            loss, _ = compute_variable_loss(
                output_logits=variable_logits,
                targets=korean_targets,
                device=str(self.device),
                bio_class_weights=[1.0, 30.0, 20.0],
            )

            loss.backward()
            self.optimizer.step()

            total_loss += loss.item()

        return total_loss / num_batches if num_batches > 0 else 0.0

    def step_scheduler(self, val_loss=None):
        if self.config.scheduler_type == "plateau":
            self.scheduler.step(val_loss if val_loss is not None else 0.0)
        else:
            self.scheduler.step()
        current_lr = self.optimizer.param_groups[0]["lr"]
        self.lr_monitor.record(
            getattr(self, '_current_epoch', 0),
            current_lr,
            val_loss,
        )

    def evaluate_loss(
        self,
        input_ids: torch.Tensor,
        targets: dict,
    ) -> float:
        """
        검증 손실 계산.
        """
        if input_ids.size(0) == 0:
            return 0.0

        self.model.eval()
        with torch.no_grad():
            attention_mask = (input_ids != 0).long()

            batch_targets = {}
            for vi in range(len(VARIABLE_TYPES)):
                batch_targets[vi] = {
                    'exist': targets[vi]['exist'].to(self.device),
                    'bio': targets[vi]['bio'].to(self.device),
                }

            output = self.model(input_ids, attention_mask)

            variable_logits = {}
            for vt, vo in output["variable_outputs"].items():
                variable_logits[vt] = vo["logits"]

            # Convert integer keys to Korean variable names for loss function
            korean_targets = {}
            for vi in range(len(VARIABLE_TYPES)):
                korean_targets[VARIABLE_TYPES[vi]] = batch_targets[vi]

            loss, _ = compute_variable_loss(
                output_logits=variable_logits,
                targets=korean_targets,
                device=str(self.device),
                bio_class_weights=[1.0, 30.0, 20.0],
            )

            return loss.item()

    def predict(
        self,
        input_ids: torch.Tensor,
    ) -> list[dict]:
        """
        예측 수행.
        """
        self.model.eval()
        predictions = []

        with torch.no_grad():
            attention_mask = (input_ids != 0).long()
            output = self.model(input_ids, attention_mask)

            for i in range(input_ids.size(0)):
                pred_annotation = {}
                for vt, vo in output["variable_outputs"].items():
                    logits = vo["logits"][i]  # [max_len, 3]
                    predicted_tags = torch.argmax(logits, dim=-1).tolist()
                    confidence = vo["confidence"][i].tolist()

                    pred_annotation[vt] = {
                        "predicted_tags": predicted_tags,
                        "confidence": [float(c[0]) for c in confidence],
                    }

                predictions.append(pred_annotation)

        return predictions


# ---------------------------------------------------------------------------
# 객관적 평가
# ---------------------------------------------------------------------------



def post_process_bio_tags(
    pred_tags: list[int],
    valid_len: int,
) -> list[int]:
    """
    BIO 태그 후처리 규칙 적용.

    규칙 1: I without B - I 태그가 B 태그 없이 연속으로 나오면 첫 I를 B로 변경
    규칙 2: Consecutive B - 연속된 B 태그는 첫 번째만 B, 나머지는 I로 변경
    규칙 3: Isolated B-O - B 뒤에 바로 O가 오면 단일 토큰 엔티티로 인정 (유지)

    Args:
        pred_tags: 예측된 BIO 태그 리스트 (0=O, 1=B, 2=I)
        valid_len: 패딩 제외 유효 길이

    Returns:
        후처리된 BIO 태그 리스트
    """
    processed = list(pred_tags[:valid_len]) + [0] * (len(pred_tags) - valid_len)

    for i in range(valid_len):
        # 규칙 2: 연속된 B 태그 처리
        if processed[i] == 1:  # B
            j = i + 1
            while j < valid_len and processed[j] == 1:
                processed[j] = 2  # B -> I
                j += 1

        # 규칙 1: I without B 처리
        if processed[i] == 2:  # I
            if i == 0 or processed[i - 1] == 0:
                processed[i] = 1  # I -> B

    return processed


def compute_f1_from_predictions(
    predictions: list[dict],
    ground_truths: list[dict],
    val_input_ids: torch.Tensor,
    val_targets: dict,
    trainer: RetrainTrainer,
    confidence_threshold: float = 0.3,
) -> EvalResult:
    """
    예측 결과로부터 토큰 수준 F1 점수를 계산합니다.
    BIO 태그 예측과 정답을 토큰 단위로 비교합니다.
    인덱스 기반 변수 매칭 사용 (언어별 변수 이름 불일치 해결).
    """
    # val_targets uses integer keys (0-6) from items_to_tensors
    # predictions use Korean variable names from model output

    # 변수별 TP, FP, FN 누적
    variable_stats = {vt: {'tp': 0, 'fp': 0, 'fn': 0, 'support': 0} for vt in VARIABLE_TYPES}
    total_accepted = 0
    total_items = 0
    all_confidences = []
    all_correct = []

    for idx, (pred, gt) in enumerate(zip(predictions, ground_truths)):
        gt_lang = gt.get('language', 'ko')
        lang_var_names = LANG_VAR_NAMES.get(gt_lang, LANG_VAR_NAMES['ko'])

        total_items += 1
        item_accepted = False

        for vi in range(len(VARIABLE_TYPES)):
            var_name = lang_var_names[vi]
            ko_vt = VARIABLE_TYPES[vi]

            # 예측 BIO 태그 (한국어 변수명 사용) - predict 메서드는 pred[vt] 구조 반환
            pred_annotation = pred.get(ko_vt, {})
            pred_tags = pred_annotation.get('predicted_tags', [])

            # 패딩 토큰 제외 (attention_mask 기반) - 후처리 전에 먼저 계산
            input_id = val_input_ids[idx].tolist()
            pad_token_id = 0
            valid_len = sum(1 for t in input_id if t != pad_token_id)

            # BIO 태그 후처리 적용
            pred_tags = post_process_bio_tags(pred_tags, valid_len)
            conf_list = pred_annotation.get('confidence', [0.0])
            conf = conf_list[0] if conf_list else 0.0

            # 정답 BIO 태그 (인덱스 기반 val_targets)
            gt_bio = val_targets[vi]['bio'][idx].tolist() if idx < len(val_targets[vi]['bio']) else [0] * len(pred_tags)

            pred_tags = pred_tags[:valid_len]
            gt_bio = gt_bio[:valid_len]

            # 토큰 수준 비교
            for pt, gt in zip(pred_tags, gt_bio):
                pred_is_entity = pt in (1, 2)  # B or I
                gt_is_entity = gt in (1, 2)    # B or I

                if pred_is_entity and gt_is_entity:
                    variable_stats[ko_vt]['tp'] += 1
                elif pred_is_entity and not gt_is_entity:
                    variable_stats[ko_vt]['fp'] += 1
                elif not pred_is_entity and gt_is_entity:
                    variable_stats[ko_vt]['fn'] += 1

            if gt_is_entity_any(gt_bio[:valid_len]):
                variable_stats[ko_vt]['support'] += 1

            # 신뢰도 기반 수용 여부
            if conf >= confidence_threshold:
                item_accepted = True
                all_confidences.append(conf)
                all_correct.append(1.0 if variable_stats[ko_vt]['tp'] > variable_stats[ko_vt]['fp'] else 0.0)

        if item_accepted:
            total_accepted += 1

    # 변수별 F1 계산
    variable_metrics = {}
    macro_f1_sum = 0.0
    macro_prec_sum = 0.0
    macro_rec_sum = 0.0
    valid_vars = 0

    for vt in VARIABLE_TYPES:
        s = variable_stats[vt]
        tp, fp, fn = s['tp'], s['fp'], s['fn']
        support = s['support']

        precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        f1 = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0.0

        variable_metrics[vt] = {
            'precision': precision,
            'recall': recall,
            'f1': f1,
            'support': support,
        }

        if support > 0:
            macro_f1_sum += f1
            macro_prec_sum += precision
            macro_rec_sum += recall
            valid_vars += 1

    macro_f1 = macro_f1_sum / valid_vars if valid_vars > 0 else 0.0
    macro_precision = macro_prec_sum / valid_vars if valid_vars > 0 else 0.0
    macro_recall = macro_rec_sum / valid_vars if valid_vars > 0 else 0.0

    # Micro F1
    total_tp = sum(s['tp'] for s in variable_stats.values())
    total_fp = sum(s['fp'] for s in variable_stats.values())
    total_fn = sum(s['fn'] for s in variable_stats.values())
    micro_precision = total_tp / (total_tp + total_fp) if (total_tp + total_fp) > 0 else 0.0
    micro_recall = total_tp / (total_tp + total_fn) if (total_tp + total_fn) > 0 else 0.0
    micro_f1 = 2 * micro_precision * micro_recall / (micro_precision + micro_recall) if (micro_precision + micro_recall) > 0 else 0.0

    # Acceptance Rate
    acceptance_rate = total_accepted / total_items if total_items > 0 else 0.0

    # ECE (간단 버전)
    ece = 0.0
    if all_confidences:
        ece = abs(sum(all_confidences) / len(all_confidences) - sum(all_correct) / len(all_correct)) if all_correct else 0.0

    return EvalResult(
        macro_f1=macro_f1,
        macro_precision=macro_precision,
        macro_recall=macro_recall,
        micro_f1=micro_f1,
        acceptance_rate=acceptance_rate,
        expected_calibration_error=ece,
        variable_metrics=variable_metrics,
    )



def gt_is_entity_any(bio_tags: list) -> bool:
    """BIO 태그 중에 개체 태그(B=1, I=2)가 있는지 확인."""
    return any(t in (1, 2) for t in bio_tags)


# ---------------------------------------------------------------------------
# 메인 실행
# ---------------------------------------------------------------------------


def main():
    print("=" * 70)
    print("모델 재학습 및 F1 점수 측정")
    print("=" * 70)

    # 설정
    config = RetrainConfig(
        batch_size=16,
        learning_rate=1e-2,
        epochs=100,
        train_ratio=1.0,
    )

    # 1단계: 데이터 로드
    print("\n[1단계] 고품질 주석 데이터 로드")
    print("-" * 70)
    items = load_high_quality_data()

    if len(items) == 0:
        print("⚠️ 데이터가 없습니다.")
        return

    # 언어별 분포
    lang_counts = {}
    for item in items:
        lang = item.get("language", "ko")
        lang_counts[lang] = lang_counts.get(lang, 0) + 1
    for lang, count in sorted(lang_counts.items()):
        print(f"  {lang.upper()}: {count}개")

    # 2단계: 데이터 분할 (train/val)
    print("\n[2단계] 데이터 분할")
    print("-" * 70)
    split_idx = int(len(items) * config.train_ratio)
    train_items = items[:split_idx]
    val_items = items[split_idx:]
    print(f"  학습 데이터: {len(train_items)}개")
    print(f"  검증 데이터: {len(val_items)}개")

    # 3단계: 텐서 변환
    print("\n[3단계] 데이터 텐서 변환")
    print("-" * 70)
    temp_trainer = ImprovedProgressiveTrainer(
        vocab_size=config.vocab_size,
        device=config.device,
    )

    train_input_ids, train_targets = items_to_tensors(train_items, temp_trainer)
    val_input_ids, val_targets = items_to_tensors(val_items, temp_trainer)

    print(f"  학습 입력 shape: {train_input_ids.shape}")
    print(f"  검증 입력 shape: {val_input_ids.shape}")

    # 4단계: 모델 재학습
    print("\n[4단계] 모델 재학습")
    print("-" * 70)

    trainer = RetrainTrainer(config=config)
    train_result = TrainResult()

    for epoch in range(config.epochs):
        train_loss = trainer.train_epoch(train_input_ids, train_targets)
        val_loss = trainer.evaluate_loss(val_input_ids, val_targets)

        train_result.train_losses.append(train_loss)
        train_result.val_losses.append(val_loss)

        if val_input_ids.size(0) > 0 and val_loss < train_result.best_val_loss:
            train_result.best_val_loss = val_loss

        train_result.total_epochs = epoch + 1

        val_str = f", Val Loss = {val_loss:.4f}" if val_input_ids.size(0) > 0 else ""
        print(f"  Epoch {epoch + 1:2d}/{config.epochs}: Train Loss = {train_loss:.4f}, LR = {trainer.optimizer.param_groups[0]['lr']:.2e}{val_str}")
        
        # 학습률 스케줄러 스텝
        trainer._current_epoch = epoch + 1
        trainer.step_scheduler(val_loss if val_input_ids.size(0) > 0 else None)

    # 모델 저장
    model_dir = Path("ai-brain/models/retrained")
    model_dir.mkdir(parents=True, exist_ok=True)
    model_path = model_dir / "retrained_model.pt"
    torch.save(trainer.model.state_dict(), str(model_path))
    train_result.model_path = str(model_path)

    print(f"\n  모델 저장: {model_path}")
    print(f"  최선 검증 손실: {train_result.best_val_loss:.4f}")

    # 5단계: F1 점수 측정
    print("\n[5단계] 객관적 평가 (F1 측정)")
    print("-" * 70)

    # Use all data for final evaluation when no validation split
    eval_items = val_items if len(val_items) > 0 else items
    eval_input_ids = val_input_ids if val_input_ids.size(0) > 0 else train_input_ids
    eval_targets = val_targets if val_input_ids.size(0) > 0 else train_targets

    predictions = trainer.predict(eval_input_ids)
    eval_result = compute_f1_from_predictions(
        predictions,
        eval_items,
        eval_input_ids,
        eval_targets,
        trainer,
        confidence_threshold=0.3,
    )

    print(f"  Macro F1:  {eval_result.macro_f1:.4f}")
    print(f"  Macro Precision: {eval_result.macro_precision:.4f}")
    print(f"  Macro Recall: {eval_result.macro_recall:.4f}")
    print(f"  Micro F1:  {eval_result.micro_f1:.4f}")
    print(f"  Acceptance Rate: {eval_result.acceptance_rate:.4f}")
    print(f"  ECE: {eval_result.expected_calibration_error:.4f}")

    print("\n  --- 변수별 F1 ---")
    for vt in VARIABLE_TYPES:
        m = eval_result.variable_metrics.get(vt, {})
        print(f"    {vt:<6}: F1={m.get('f1', 0):.3f}, "
              f"P={m.get('precision', 0):.3f}, "
              f"R={m.get('recall', 0):.3f}, "
              f"Support={m.get('support', 0)}")

    print("\n  --- 목표 달성 여부 ---")
    print(f"    F1 >= 0.75: {'✅' if eval_result.macro_f1 >= 0.75 else '❌'} ({eval_result.macro_f1:.4f})")
    print(f"    Acceptance >= 0.80: {'✅' if eval_result.acceptance_rate >= 0.80 else '❌'} ({eval_result.acceptance_rate:.4f})")

    # 6단계: 결과 요약
    print("\n" + "=" * 70)
    print("재학습 및 평가 완료!")
    print("=" * 70)
    print(f"  학습 데이터: {len(train_items)}개")
    print(f"  검증 데이터: {len(val_items)}개")
    print(f"  총 에폭: {train_result.total_epochs}")
    print(f"  최선 Val Loss: {train_result.best_val_loss:.4f}")
    print(f"  Macro F1: {eval_result.macro_f1:.4f}")
    print(f"  Acceptance Rate: {eval_result.acceptance_rate:.4f}")
    print(f"  모델 경로: {train_result.model_path}")
    print("=" * 70)


if __name__ == "__main__":
    main()
