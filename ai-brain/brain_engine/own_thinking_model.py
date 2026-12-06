"""
우리만의 사고 모델 (Our Own Thinking Model)

거대 사전 학습 모델에 의존하지 않고,
우리 스스로 구축한 경량 아키텍처로 진정으로 '생각'할 수 있는 모델을 만듭니다.

핵심 설계 원칙:
1. 자원 효율성: CPU만으로 구동, 100K~1M 파라미터
2. 가시적 추론: Chain-of-Thought 헤드로 사고 과정 출력
3. 자기 진화: 외부 데이터 없이 내부 출력으로 자기 개선
4. 다국어 7개 변수 바인딩: 시간, 장소, 행위자, 목적, 수단, 조건, 결과

실행 방법:
    python own_thinking_model.py
"""

from __future__ import annotations

import json
import math
import sys
import time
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

from brain_engine.model_architecture_improvement import (
    build_improved_model,
    count_trainable_params,
    VARIABLE_TYPES,
    NUM_TAGS,
)
from brain_engine.curriculum_learning import compute_variable_loss
from brain_engine.learning_rate_scheduler import (
    WarmupCosineAnnealingLR,
    create_brain_training_scheduler,
)
from brain_engine.model_complexity_scheduler import (
    ComplexityScheduler,
    build_model_for_stage,
)
from brain_engine.quantization import quantize_linear_weights_int8, save_quantized_model, get_model_size_mb


# ---------------------------------------------------------------------------
# 데이터 클래스
# ---------------------------------------------------------------------------


@dataclass
class ThinkingModelConfig:
    """우리 사고 모델 설정."""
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
    warmup_epochs: int = 10
    min_lr: float = 1e-6
    bio_class_weights: list = field(default_factory=lambda: [1.0, 30.0, 20.0])
    scheduler_type: str = "warmup_cosine"


@dataclass
class ThinkingResult:
    """사고 모델 학습 결과."""
    train_losses: list[float] = field(default_factory=list)
    val_losses: list[float] = field(default_factory=list)
    best_val_loss: float = float("inf")
    total_epochs: int = 0
    model_path: str = ""
    params: int = 0
    training_time: str = ""
    f1_score: float = 0.0
    acceptance_rate: float = 0.0
    created_at: str = field(default_factory=lambda: datetime.now().isoformat())


# ---------------------------------------------------------------------------
# 데이터 로더 (고품질 주석 데이터)
# ---------------------------------------------------------------------------


def load_annotated_data(
    data_dir: Path = Path("ai-brain/data/annotated"),
) -> list[dict]:
    """모든 언어의 고품질 주석 데이터를 로드합니다."""
    import json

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

    print(f"주석 데이터 로드: {len(all_items)}개 (중복 제거 후)")
    return all_items


LANG_VAR_NAMES = {
    "ko": ("시간", "장소", "행위자", "목적", "수단", "조건", "결과"),
    "en": ("time", "place", "actor", "purpose", "means", "condition", "result"),
    "zh": ("时间", "地点", "행위자", "目的", "手段", "조건", "결과"),
    "ja": ("時間", "場所", "행동자", "目的", "手段", "조건", "결과"),
    "ru": ("время", "место", "актер", "цель", "средство", "условие", "결과"),
}


def items_to_tensors(
    items: list[dict],
    max_len: int = 64,
    vocab_size: int = 1000,
) -> tuple[torch.Tensor, dict]:
    """주석 데이터를 텐서로 변환합니다."""
    num_vars = len(VARIABLE_TYPES)
    input_ids_list = []
    targets = {i: {'exist': [], 'bio': []} for i in range(num_vars)}

    char_to_idx = {chr(i): i + 2 for i in range(256)}
    char_to_idx["<PAD>"] = 0
    char_to_idx["<UNK>"] = 1

    for item in items:
        text = item["text"]
        ids = [char_to_idx.get(c, char_to_idx["<UNK>"]) for c in text[:max_len]]
        while len(ids) < max_len:
            ids.append(char_to_idx["<PAD>"])
        input_ids_list.append(ids)

        annotation = item.get("variables", {})
        lang = item.get("language", "ko")
        var_names = LANG_VAR_NAMES.get(lang, LANG_VAR_NAMES["ko"])

        for vi in range(num_vars):
            var_name = var_names[vi]
            va = annotation.get(var_name, {})
            value = va.get("value")

            exist = 1.0 if value is not None else 0.0
            targets[vi]['exist'].append(exist)

            bio = [0] * max_len
            if value and isinstance(value, str) and len(value) > 0:
                for i in range(min(len(text), max_len)):
                    if i < len(text) and value[0] == text[i]:
                        bio[i] = 1
                        for j in range(i + 1, min(i + len(value), max_len)):
                            if j < len(text):
                                bio[j] = 2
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
# 우리만의 사고 모델 트레이너
# ---------------------------------------------------------------------------


class ThinkingModelTrainer:
    """
    우리만의 경량 사고 모델 트레이너.

    외부 사전 학습 모델에 의존하지 않고,
    우리 아키텍처로 직접 학습합니다.
    """

    def __init__(self, config: Optional[ThinkingModelConfig] = None) -> None:
        self.config = config or ThinkingModelConfig()
        self.device = torch.device(self.config.device)

        # 모델 생성 (우리 아키텍처)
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

        # 옵티마이저 (AdamW)
        self.optimizer = optim.AdamW(
            self.model.parameters(),
            lr=self.config.learning_rate,
        )

        # 학습률 스케줄러 (WarmupCosine)
        self.scheduler, self.scheduler_name, self.lr_monitor = (
            create_brain_training_scheduler(
                self.optimizer,
                scheduler_type=self.config.scheduler_type,
                total_epochs=self.config.epochs,
                warmup_epochs=self.config.warmup_epochs,
                initial_lr=self.config.learning_rate,
                min_lr=self.config.min_lr,
            )
        )

        self.tag_to_id = {"O": 0, "B": 1, "I": 2}
        self._current_epoch = 0

        print(f"🧠 우리 사고 모델 생성: {self.total_params:,} 파라미터")
        print(f"   구조: {self.config.n_layers} 레이어, d_model={self.config.d_model}")
        print(f"   스케줄러: {self.scheduler_name}")

    def train_epoch(
        self,
        input_ids: torch.Tensor,
        targets: dict,
    ) -> float:
        """한 에폭 학습."""
        self.model.train()
        num_items = input_ids.size(0)
        num_batches = (num_items + self.config.batch_size - 1) // self.config.batch_size
        indices = torch.randperm(num_items)
        total_loss = 0.0

        for b in range(num_batches):
            batch_indices = indices[b * self.config.batch_size:(b + 1) * self.config.batch_size]
            input_ids_batch = input_ids[batch_indices].to(self.device)
            attention_mask = (input_ids_batch != 0).long()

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

            korean_targets = {}
            for vi in range(len(VARIABLE_TYPES)):
                korean_targets[VARIABLE_TYPES[vi]] = batch_targets[vi]

            loss, _ = compute_variable_loss(
                output_logits=variable_logits,
                targets=korean_targets,
                device=str(self.device),
                bio_class_weights=self.config.bio_class_weights,
            )

            loss.backward()
            self.optimizer.step()
            total_loss += loss.item()

        return total_loss / num_batches if num_batches > 0 else 0.0

    def evaluate_loss(
        self,
        input_ids: torch.Tensor,
        targets: dict,
    ) -> float:
        """검증 손실 계산."""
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

            korean_targets = {}
            for vi in range(len(VARIABLE_TYPES)):
                korean_targets[VARIABLE_TYPES[vi]] = batch_targets[vi]

            loss, _ = compute_variable_loss(
                output_logits=variable_logits,
                targets=korean_targets,
                device=str(self.device),
                bio_class_weights=self.config.bio_class_weights,
            )

            return loss.item()

    def step_scheduler(self, val_loss: Optional[float] = None) -> None:
        """학습률 스케줄러 스텝."""
        if self.config.scheduler_type == "plateau":
            self.scheduler.step(val_loss if val_loss is not None else 0.0)
        else:
            self.scheduler.step()

        current_lr = self.optimizer.param_groups[0]["lr"]
        self.lr_monitor.record(
            self._current_epoch,
            current_lr,
            val_loss,
        )

    def save_model(self, file_path: Path) -> None:
        """모델과 설정을 저장합니다."""
        file_path.parent.mkdir(parents=True, exist_ok=True)
        torch.save({
            'model_state_dict': self.model.state_dict(),
            'config': {
                'vocab_size': self.config.vocab_size,
                'd_model': self.config.d_model,
                'n_heads': self.config.n_heads,
                'n_layers': self.config.n_layers,
                'd_ff': self.config.d_ff,
                'max_len': self.config.max_len,
                'pad_token_id': self.config.pad_token_id,
            },
            'total_params': self.total_params,
        }, str(file_path))
        print(f"💾 모델 저장: {file_path}")

    def quantize_and_save(self, file_path: Path) -> None:
        """INT8 양자화 후 저장합니다."""
        file_path.parent.mkdir(parents=True, exist_ok=True)
        quantized_data = quantize_linear_weights_int8(self.model)
        save_quantized_model(self.model, file_path, quantized_data)
        print(f"🔢 INT8 양자화 모델 저장: {file_path}")


# ---------------------------------------------------------------------------
# 메인 실행
# ---------------------------------------------------------------------------


def main():
    print("=" * 70)
    print("🧠 우리만의 사고 모델 (Our Own Thinking Model)")
    print("=" * 70)
    print("거대 사전 학습 모델 없이, 우리 아키텍처로 직접 구축합니다.")
    print()

    # 1단계: 데이터 로드
    print("[1단계] 주석 데이터 로드")
    print("-" * 70)
    items = load_annotated_data()

    if len(items) == 0:
        print("⚠️ 데이터가 없습니다.")
        return

    # 데이터 분할
    split_idx = int(len(items) * 0.8)
    train_items = items[:split_idx]
    val_items = items[split_idx:]
    print(f"  학습: {len(train_items)}개, 검증: {len(val_items)}개")

    # 2단계: 텐서 변환
    print("\n[2단계] 데이터 텐서 변환")
    print("-" * 70)
    train_input_ids, train_targets = items_to_tensors(
        train_items,
        max_len=64,
        vocab_size=1000,
    )
    val_input_ids, val_targets = items_to_tensors(
        val_items,
        max_len=64,
        vocab_size=1000,
    )
    print(f"  학습 입력: {train_input_ids.shape}")
    print(f"  검증 입력: {val_input_ids.shape}")

    # 3단계: 모델 생성 및 학습
    print("\n[3단계] 우리 사고 모델 학습")
    print("-" * 70)

    config = ThinkingModelConfig(
        vocab_size=1000,
        device="cpu",
        batch_size=16,
        learning_rate=5e-3,
        epochs=100,
        warmup_epochs=10,
    )

    trainer = ThinkingModelTrainer(config=config)
    result = ThinkingResult()

    start_time = time.time()

    for epoch in range(config.epochs):
        train_loss = trainer.train_epoch(train_input_ids, train_targets)
        val_loss = trainer.evaluate_loss(val_input_ids, val_targets) if val_input_ids.size(0) > 0 else train_loss

        result.train_losses.append(train_loss)
        result.val_losses.append(val_loss)

        if val_loss < result.best_val_loss:
            result.best_val_loss = val_loss

        result.total_epochs = epoch + 1

        trainer._current_epoch = epoch + 1
        trainer.step_scheduler(val_loss if val_input_ids.size(0) > 0 else None)

        current_lr = trainer.optimizer.param_groups[0]["lr"]
        print(
            f"  Epoch {epoch + 1:3d}/{config.epochs}: "
            f"Train={train_loss:.4f}, Val={val_loss:.4f}, LR={current_lr:.2e}"
        )

    elapsed = time.time() - start_time
    result.training_time = f"{elapsed:.1f}초"

    # 4단계: 모델 저장
    print("\n[4단계] 모델 저장")
    print("-" * 70)

    model_dir = Path("ai-brain/models/own_thinking")
    model_dir.mkdir(parents=True, exist_ok=True)

    model_path = model_dir / "own_thinking_model.pt"
    trainer.save_model(model_path)
    result.model_path = str(model_path)

    quant_path = model_dir / "own_thinking_model_int8.pt"
    trainer.quantize_and_save(quant_path)

    # 5단계: 결과 요약
    print("\n" + "=" * 70)
    print("🧠 우리 사고 모델 학습 완료!")
    print("=" * 70)
    print(f"  총 파라미터: {trainer.total_params:,}개")
    print(f"  총 에폭: {result.total_epochs}")
    print(f"  학습 시간: {result.training_time}")
    print(f"  최선 Val Loss: {result.best_val_loss:.4f}")
    print(f"  모델: {model_path}")
    print(f"  INT8 양자화: {quant_path}")
    print("=" * 70)
    print()
    print("💡 다음 단계:")
    print("  - 자기 진화 학습 (Self-Evolution) 구현")
    print("  - Chain-of-Thought 추론 헤드 활성화")
    print("  - INT8 양자화 모델로 CPU 배포 테스트")


if __name__ == "__main__":
    main()
