"""Phase 2: Core Brain v1 프로토타입 학습 스크립트.

mmBERT (다국어 인코더) + GLiNER2 (스팬/존재 헤드) +
경량 명제 디코더 (Purpose/Condition/Result)를 결합한
핵심 두뇌 모델을 학습한다.

실제 학습은 GPU 환경에서 사용자가 수행해야 하며,
이 스크립트는 학습 파이프라인과 모델 구조를 정의한다.
"""

from __future__ import annotations

import json
import os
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
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset

from brain_engine.core_brain_model import (
    CoreBrainModel,
    VARIABLE_TYPES,
    NUM_TAGS,
    BIO_TAGS,
    ID_TO_TAG,
    TAG_TO_ID,
)

# ---------------------------------------------------------------------------
# 설정
# ---------------------------------------------------------------------------


@dataclass
class Phase2Config:
    """Phase 2 학습 설정."""

    # 모델
    model_name: str = "mmBERT-base"  # 또는 mDeBERTa-v3-base
    vocab_size: int = 30522  # mmBERT 어휘 사전 크기
    d_model: int = 768  # mmBERT-base hidden size
    n_heads: int = 12
    n_layers: int = 12
    d_ff: int = 3072
    max_len: int = 512
    dropout: float = 0.1
    pad_token_id: int = 0

    # 학습
    batch_size: int = 16
    learning_rate: float = 2e-5
    num_epochs: int = 5
    warmup_steps: int = 500
    weight_decay: float = 0.01
    gradient_clip: float = 1.0

    # 손실 가중치
    lambda_exist: float = 1.0      # 존재 여부 손실
    lambda_span: float = 1.0       # 스팬 경계 손실
    lambda_prop: float = 1.0       # 명제 생성 손실 (NLL)
    lambda_ponder: float = 0.1     # PonderNet KL 손실 (반복 깊이 균형)
    lambda_edl: float = 0.5        # Evidential Deep Learning 손실

    # 데이터
    train_file: str = ""
    val_file: str = ""
    test_file: str = ""

    # 출력
    output_dir: str = "ai-brain/models/phase2_core_brain_v1"
    save_every_epoch: bool = True


# ---------------------------------------------------------------------------
# 데이터셋
# ---------------------------------------------------------------------------


class CoreBrainDataset(Dataset):
    """
    골든셋/증류 데이터를 PyTorch Dataset으로 감싼다.
    """

    def __init__(
        self,
        items: list[dict],
        tokenizer,
        max_len: int = 512,
    ) -> None:
        self.items = items
        self.tokenizer = tokenizer
        self.max_len = max_len

    def __len__(self) -> int:
        return len(self.items)

    def __getitem__(self, idx: int) -> dict:
        item = self.items[idx]
        text = item.get("text", "")
        variables = item.get("variables", {})

        # 토크나이징
        encoding = self.tokenizer(
            text,
            truncation=True,
            max_length=self.max_len,
            padding="max_length",
            return_tensors="pt",
        )
        input_ids = encoding["input_ids"].squeeze(0)
        attention_mask = encoding["attention_mask"].squeeze(0)

        # 변수별 라벨 (BIO 태그 + 존재 여부)
        variable_labels: dict[str, dict[str, torch.Tensor]] = {}
        for vt in VARIABLE_TYPES:
            va = variables.get(vt, {})
            va_type = va.get("type", "not_mentioned")
            va_value = va.get("value")
            va_start = va.get("start")
            va_end = va.get("end")

            # 존재 여부 (0=not_mentioned, 1=extractive, 2=abstractive)
            if va_type == "not_mentioned" or va_value is None:
                exist_label = 0
            elif va_type == "extractive":
                exist_label = 1
            else:
                exist_label = 2

            # BIO 태그 시퀀스 (간단한 예시: 실제로는 스팬 경계에 맞춰 BIO 할당)
        bio_labels = torch.zeros(self.max_len, dtype=torch.long)

        return {
            "input_ids": input_ids,
            "attention_mask": attention_mask,
            "variable_labels": variable_labels,
            "bio_labels": bio_labels,
            "text": text,
        }


def load_jsonl_dataset(filepath: str) -> list[dict]:
    """JSONL 파일을 로드한다."""
    items = []
    with open(filepath, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                items.append(json.loads(line))
    return items


# ---------------------------------------------------------------------------
# 손실 함수
# ---------------------------------------------------------------------------


def compute_total_loss(
    outputs: dict,
    targets: dict,
    config: Phase2Config,
) -> tuple[torch.Tensor, dict[str, float]]:
    """
    전체 손실을 계산한다.

    L_total = L_exist + λ1*L_span + λ2*L_prop + λ3*L_ponder + λ4*L_edl
    """
    loss_components: dict[str, float] = {}

    # 1. 존재 여부 손실 (CrossEntropy)
    exist_logits = outputs.get("exist_logits")
    exist_targets = targets.get("exist_labels")
    if exist_logits is not None and exist_targets is not None:
        loss_exist = F.cross_entropy(
            exist_logits.view(-1, exist_logits.size(-1)),
            exist_targets.view(-1),
        )
        loss_components["exist"] = loss_exist.item()
    else:
        loss_exist = torch.tensor(0.0, device=outputs.get("logits", torch.tensor(0.0)).device)

    # 2. 스팬 경계 손실 (간단히 BIO 태그 CrossEntropy로 대체)
    bio_logits = outputs.get("bio_logits")
    bio_targets = targets.get("bio_labels")
    if bio_logits is not None and bio_targets is not None:
        loss_span = F.cross_entropy(
            bio_logits.view(-1, bio_logits.size(-1)),
            bio_targets.view(-1),
            ignore_index=-100,
        )
        loss_components["span"] = loss_span.item()
    else:
        loss_span = torch.tensor(0.0, device=loss_exist.device)

    # 3. 명제 생성 손실 (NLL)
    prop_logits = outputs.get("prop_logits")
    prop_targets = targets.get("prop_labels")
    if prop_logits is not None and prop_targets is not None:
        loss_prop = F.cross_entropy(
            prop_logits.view(-1, prop_logits.size(-1)),
            prop_targets.view(-1),
            ignore_index=-100,
        )
        loss_components["prop"] = loss_prop.item()
    else:
        loss_prop = torch.tensor(0.0, device=loss_exist.device)

    # 4. PonderNet KL 손실 (반복 깊이 균형)
    ponder_kl = outputs.get("ponder_kl")
    if ponder_kl is not None:
        loss_ponder = ponder_kl.mean()
        loss_components["ponder"] = loss_ponder.item()
    else:
        loss_ponder = torch.tensor(0.0, device=loss_exist.device)

    # 5. Evidential Deep Learning 손실
    edl_loss = outputs.get("edl_loss")
    if edl_loss is not None:
        loss_edl = edl_loss.mean()
        loss_components["edl"] = loss_edl.item()
    else:
        loss_edl = torch.tensor(0.0, device=loss_exist.device)

    total_loss = (
        loss_exist
        + config.lambda_span * loss_span
        + config.lambda_prop * loss_prop
        + config.lambda_ponder * loss_ponder
        + config.lambda_edl * loss_edl
    )

    return total_loss, loss_components


# ---------------------------------------------------------------------------
# 학습 루프
# ---------------------------------------------------------------------------


class Phase2Trainer:
    """
    Phase 2 핵심 두뇌 모델 학습자.
    """

    def __init__(
        self,
        model: CoreBrainModel,
        config: Phase2Config,
        device: Optional[str] = None,
    ) -> None:
        self.model = model
        self.config = config
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.model.to(self.device)

        self.optimizer = torch.optim.AdamW(
            self.model.parameters(),
            lr=config.learning_rate,
            weight_decay=config.weight_decay,
        )

        self.scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
            self.optimizer,
            T_max=config.num_epochs,
        )

        self.output_dir = Path(config.output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)

        self.global_step = 0
        self.best_val_loss = float("inf")

    def train_epoch(
        self,
        train_loader: DataLoader,
        epoch: int,
    ) -> dict[str, float]:
        """한 에폭 학습."""
        self.model.train()
        total_loss = 0.0
        component_sums: dict[str, float] = {}
        num_batches = 0

        for batch in train_loader:
            self.optimizer.zero_grad()

            # 데이터를 디바이스로 이동
            input_ids = batch["input_ids"].to(self.device)
            attention_mask = batch["attention_mask"].to(self.device)

            # 순전파
            outputs = self.model(
                input_ids=input_ids,
                attention_mask=attention_mask,
            )

            # 타겟 구성 (간단히 더미, 실제로는 변수 라벨 사용)
            targets = {
                "exist_labels": torch.zeros(input_ids.size(0), dtype=torch.long).to(self.device),
                "bio_labels": batch.get("bio_labels", torch.zeros_like(input_ids)).to(self.device),
                "prop_labels": torch.zeros(input_ids.size(0), dtype=torch.long).to(self.device),
            }

            # 손실 계산
            loss, components = compute_total_loss(outputs, targets, self.config)

            # 역전파
            loss.backward()
            torch.nn.utils.clip_grad_norm_(self.model.parameters(), self.config.gradient_clip)
            self.optimizer.step()

            total_loss += loss.item()
            for k, v in components.items():
                component_sums[k] = component_sums.get(k, 0.0) + v
            num_batches += 1
            self.global_step += 1

        self.scheduler.step()

        avg_loss = total_loss / max(num_batches, 1)
        avg_components = {k: v / max(num_batches, 1) for k, v in component_sums.items()}

        return {
            "loss": avg_loss,
            **avg_components,
        }

    def validate(
        self,
        val_loader: DataLoader,
    ) -> dict[str, float]:
        """검증."""
        self.model.eval()
        total_loss = 0.0
        num_batches = 0

        with torch.no_grad():
            for batch in val_loader:
                input_ids = batch["input_ids"].to(self.device)
                attention_mask = batch["attention_mask"].to(self.device)

                outputs = self.model(
                    input_ids=input_ids,
                    attention_mask=attention_mask,
                )

                targets = {
                    "exist_labels": torch.zeros(input_ids.size(0), dtype=torch.long).to(self.device),
                    "bio_labels": batch.get("bio_labels", torch.zeros_like(input_ids)).to(self.device),
                    "prop_labels": torch.zeros(input_ids.size(0), dtype=torch.long).to(self.device),
                }

                loss, _ = compute_total_loss(outputs, targets, self.config)
                total_loss += loss.item()
                num_batches += 1

        avg_loss = total_loss / max(num_batches, 1)
        return {"val_loss": avg_loss}

    def save_checkpoint(
        self,
        epoch: int,
        val_loss: float,
    ) -> str:
        """체크포인트 저장."""
        checkpoint = {
            "epoch": epoch,
            "model_state_dict": self.model.state_dict(),
            "optimizer_state_dict": self.optimizer.state_dict(),
            "scheduler_state_dict": self.scheduler.state_dict(),
            "val_loss": val_loss,
            "global_step": self.global_step,
            "config": self.config.__dict__,
        }

        checkpoint_path = self.output_dir / f"checkpoint_epoch{epoch}_val{val_loss:.4f}.pt"
        torch.save(checkpoint, str(checkpoint_path))

        if val_loss < self.best_val_loss:
            self.best_val_loss = val_loss
            best_path = self.output_dir / "best_model.pt"
            torch.save(checkpoint, str(best_path))
            print(f"  최고 모델 저장: {best_path} (val_loss={val_loss:.4f})")

        return str(checkpoint_path)

    def train(
        self,
        train_loader: DataLoader,
        val_loader: Optional[DataLoader] = None,
    ) -> None:
        """전체 학습 루프."""
        print("=" * 60)
        print("Phase 2: Core Brain v1 학습 시작")
        print("=" * 60)
        print(f"장치: {self.device}")
        print(f"에폭: {self.config.num_epochs}")
        print(f"배치 크기: {self.config.batch_size}")
        print(f"학습률: {self.config.learning_rate}")
        print(f"출력 디렉토리: {self.output_dir}")
        print("=" * 60)

        for epoch in range(1, self.config.num_epochs + 1):
            train_metrics = self.train_epoch(train_loader, epoch)

            print(f"\n에폭 {epoch}/{self.config.num_epochs}")
            print(f"  Train Loss: {train_metrics['loss']:.4f}")
            for k, v in train_metrics.items():
                if k != "loss":
                    print(f"  {k}: {v:.4f}")

            if val_loader is not None:
                val_metrics = self.validate(val_loader)
                print(f"  Val Loss: {val_metrics['val_loss']:.4f}")
                self.save_checkpoint(epoch, val_metrics["val_loss"])
            else:
                self.save_checkpoint(epoch, train_metrics["loss"])

        print("\n" + "=" * 60)
        print("Phase 2 학습 완료!")
        print(f"최고 Val Loss: {self.best_val_loss:.4f}")
        print(f"모델 저장 경로: {self.output_dir}")
        print("=" * 60)


def create_model_from_config(
    config: Phase2Config,
) -> CoreBrainModel:
    """설정으로부터 CoreBrainModel을 생성한다."""
    return CoreBrainModel(
        vocab_size=config.vocab_size,
        d_model=config.d_model,
        n_heads=config.n_heads,
        n_layers=config.n_layers,
        d_ff=config.d_ff,
        max_len=config.max_len,
        dropout=config.dropout,
        pad_token_id=config.pad_token_id,
    )


def main() -> None:
    """메인 실행 함수 (예시)."""
    config = Phase2Config(
        train_file="ai-brain/data_pipelines/human_language/processed/verified_set/verified_set.jsonl",
        val_file="",
        output_dir="ai-brain/models/phase2_core_brain_v1",
    )

    model = create_model_from_config(config)
    print(f"모델 생성 완료: {sum(p.numel() for p in model.parameters()):,} 파라미터")

    # 실제 학습은 사용자가 데이터 로더를 구성하여 실행해야 함
    print("\n실제 학습을 위해서는:")
    print("1. 검증된 데이터셋(JSONL)을 로드")
    print("2. 토크나이저 (SentencePiece 또는 mmBERT 토크나이저) 준비")
    print("3. DataLoader 구성")
    print("4. trainer.train(train_loader, val_loader) 호출")


if __name__ == "__main__":
    main()
