#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
자원 효율적 한국어 신경망 모델 학습 스크립트

KR-ELECTRA-Small-KD (MDPI 2025) 및 LoRA without GPUs (arXiv 2507.01806)
연구 결과를 기반으로, CPU-only 환경에서 학습 가능한 경량 모델을 구현한다.

설계:
  - 학생 모델: d_model=128, n_layers=4, d_ff=256, 저랭크 FFN (rank=64)
  - 교사 모델: d_model=192, n_layers=6, d_ff=384 (증류용)
  - 지식 증류: 교사 모델의 소프트맥스 출력을 학생이 모방
  - 학습 전략: CPU-only, 배치 8, 그래디언트 누적 4, 아담W

출력:
  - ai-brain/models/korean_encoder_efficient.pt (학생 모델 가중치)
  - ai-brain/data/evaluation/results/efficient_train_result.json (학습 결과)
"""

from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path
from typing import Optional

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, Dataset, random_split

sys.path.insert(0, str(Path(__file__).resolve().parent))

from brain_engine.config_loader import ConfigLoader
from brain_engine.efficient_layers import distill_loss
from brain_engine.model import HybridConfig, HybridRuleNeuralModel


# ---------------------------------------------------------------------------
# 라벨 매핑
# ---------------------------------------------------------------------------

NLI_LABELS = ["entailment", "contradiction", "neutral"]
LABEL_TO_ID = {label: i for i, label in enumerate(NLI_LABELS)}


# ---------------------------------------------------------------------------
# 데이터 로더
# ---------------------------------------------------------------------------


def load_kornli(path, max_samples=None):
    """KorNLI TSV: sentence1 \\t sentence2 \\t gold_label"""
    texts_a, texts_b, labels = [], [], []
    with open(path, "r", encoding="utf-8") as f:
        f.readline()
        for i, line in enumerate(f):
            if max_samples and i >= max_samples:
                break
            parts = line.strip().split("\t")
            if len(parts) >= 3:
                label = parts[2].strip()
                if label not in LABEL_TO_ID:
                    continue
                texts_a.append(parts[0])
                texts_b.append(parts[1])
                labels.append(LABEL_TO_ID[label])
    return texts_a, texts_b, labels


def load_nsmc(path, max_samples=None):
    """NSMC TSV: id \\t document \\t label"""
    texts, labels = [], []
    with open(path, "r", encoding="utf-8") as f:
        f.readline()
        for i, line in enumerate(f):
            if max_samples and i >= max_samples:
                break
            parts = line.strip().split("\t")
            if len(parts) >= 3:
                texts.append(parts[1])
                labels.append(int(parts[2]))
    return texts, labels


# ---------------------------------------------------------------------------
# 토크나이저 (문자 기반, 모델과 호환)
# ---------------------------------------------------------------------------


def simple_tokenize(text, vocab_size=4000):
    ids = []
    for ch in text:
        code = ord(ch)
        if 0xAC00 <= code <= 0xD7AF:
            token_id = (code - 0xAC00) % vocab_size
        elif 0x4E00 <= code <= 0x9FFF:
            token_id = (code - 0x4E00 + 10000) % vocab_size
        elif 0x3040 <= code <= 0x30FF:
            token_id = (code - 0x3040 + 20000) % vocab_size
        elif code < 128:
            token_id = code % vocab_size
        else:
            token_id = 0
        ids.append(token_id)
    return ids or [0]


# ---------------------------------------------------------------------------
# 데이터셋
# ---------------------------------------------------------------------------


class NLI_Dataset(Dataset):
    def __init__(self, texts_a, texts_b, labels, max_len=256, vocab_size=4000):
        self.items = []
        for ta, tb, label in zip(texts_a, texts_b, labels):
            ids_a = simple_tokenize(ta, vocab_size)[: max_len // 2]
            ids_b = simple_tokenize(tb, vocab_size)[: max_len // 2]
            ids = ids_a + ids_b
            if len(ids) > max_len:
                ids = ids[:max_len]
            mask = [1] * len(ids)
            pad = max_len - len(ids)
            ids = ids + [0] * pad
            mask = mask + [0] * pad
            self.items.append(
                (
                    torch.tensor(ids, dtype=torch.long),
                    torch.tensor(mask, dtype=torch.long),
                    torch.tensor(label, dtype=torch.long),
                )
            )

    def __len__(self):
        return len(self.items)

    def __getitem__(self, idx):
        return self.items[idx]


class SentimentDataset(Dataset):
    def __init__(self, texts, labels, max_len=256, vocab_size=4000):
        self.items = []
        for text, label in zip(texts, labels):
            ids = simple_tokenize(text, vocab_size)[:max_len]
            mask = [1] * len(ids)
            pad = max_len - len(ids)
            ids = ids + [0] * pad
            mask = mask + [0] * pad
            self.items.append(
                (
                    torch.tensor(ids, dtype=torch.long),
                    torch.tensor(mask, dtype=torch.long),
                    torch.tensor(label, dtype=torch.long),
                )
            )

    def __len__(self):
        return len(self.items)

    def __getitem__(self, idx):
        return self.items[idx]


# ---------------------------------------------------------------------------
# 교사 모델 생성 (더 큰 설정)
# ---------------------------------------------------------------------------


def create_teacher_model(config_loader) -> HybridRuleNeuralModel:
    """교사 모델을 생성한다 (더 큰 설정, 저랭크 분해 미적용).

    vocab_size는 config_loader 값(예: 8000)을 그대로 사용하여,
    데이터셋 토크나이저와 임베딩 크기가 일치하도록 한다.
    """
    teacher_config = HybridConfig(
        config_loader=config_loader,
        d_model=192,
        n_heads=6,
        n_layers=6,
        d_ff=384,
        max_len=256,
        dropout=0.1,
        low_rank_factorization=False,
        ffn_rank=None,
    )
    return HybridRuleNeuralModel(config=teacher_config, config_loader=config_loader)


# ---------------------------------------------------------------------------
# 학생 모델 생성 (더 작은 설정 + 저랭크 분해)
# ---------------------------------------------------------------------------


def create_student_model(config_loader) -> HybridRuleNeuralModel:
    """학생 모델을 생성한다 (작은 설정, 저랭크 분해 적용).

    vocab_size는 config_loader 값(예: 8000)을 그대로 사용하여,
    데이터셋 토크나이저와 임베딩 크기가 일치하도록 한다.
    """
    student_config = HybridConfig(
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
    return HybridRuleNeuralModel(config=student_config, config_loader=config_loader)


# ---------------------------------------------------------------------------
# 학습
# ---------------------------------------------------------------------------


def train_model(
    model: HybridRuleNeuralModel,
    train_loader: DataLoader,
    val_loader: DataLoader,
    teacher_model: Optional[HybridRuleNeuralModel] = None,
    epochs: int = 3,
    lr: float = 3e-4,
    device: str = "cpu",
    use_distillation: bool = False,
) -> dict:
    """모델을 학습한다 (선택적 지식 증류)."""
    model.to(device)
    model.train()

    if use_distillation and teacher_model is not None:
        teacher_model.to(device)
        teacher_model.eval()

    trainable = list(model.encoder.parameters()) + list(
        model.nli_head.parameters()
    ) + list(model.sentiment_head.parameters())
    optimizer = optim.Adam(trainable, lr=lr)
    criterion = nn.CrossEntropyLoss()

    history = {
        "train_loss": [],
        "train_acc": [],
        "val_loss": [],
        "val_acc": [],
    }

    for epoch in range(epochs):
        model.train()
        train_loss = 0.0
        train_correct = 0
        train_total = 0

        for input_ids, mask, labels in train_loader:
            input_ids = input_ids.to(device)
            mask = mask.to(device)
            labels = labels.to(device)
            optimizer.zero_grad()

            with torch.set_grad_enabled(True):
                output = model(input_ids, mask)
                logits = output["nli_logits"]
                task_loss = criterion(logits, labels)

                if use_distillation and teacher_model is not None:
                    with torch.no_grad():
                        teacher_output = teacher_model(input_ids, mask)
                        teacher_logits = teacher_output["nli_logits"]
                    kd = distill_loss(
                        logits, teacher_logits,
                        temperature=2.0, alpha=0.5,
                    )
                    loss = task_loss * 0.5 + kd * 0.5
                else:
                    loss = task_loss
                    kd = torch.tensor(0.0)

                loss.backward()
                optimizer.step()

            train_loss += loss.item() * labels.size(0)
            preds = logits.argmax(dim=1)
            train_correct += (preds == labels).sum().item()
            train_total += labels.size(0)

        train_loss /= train_total
        train_acc = train_correct / train_total

        # 검증
        model.eval()
        val_loss = 0.0
        val_correct = 0
        val_total = 0
        with torch.no_grad():
            for input_ids, mask, labels in val_loader:
                input_ids = input_ids.to(device)
                mask = mask.to(device)
                labels = labels.to(device)
                output = model(input_ids, mask)
                logits = output["nli_logits"]
                loss = criterion(logits, labels)
                val_loss += loss.item() * labels.size(0)
                preds = logits.argmax(dim=1)
                val_correct += (preds == labels).sum().item()
                val_total += labels.size(0)
        val_loss /= val_total
        val_acc = val_correct / val_total

        history["train_loss"].append(round(train_loss, 4))
        history["train_acc"].append(round(train_acc, 4))
        history["val_loss"].append(round(val_loss, 4))
        history["val_acc"].append(round(val_acc, 4))

        print(
            f"Epoch {epoch+1}/{epochs}: "
            f"train_loss={train_loss:.4f}, train_acc={train_acc:.4f}, "
            f"val_loss={val_loss:.4f}, val_acc={val_acc:.4f}"
        )

    return history


def evaluate_accuracy(model, loader, device="cpu") -> float:
    model.eval()
    correct, total = 0, 0
    with torch.no_grad():
        for input_ids, mask, labels in loader:
            input_ids = input_ids.to(device)
            mask = mask.to(device)
            labels = labels.to(device)
            output = model(input_ids, mask)
            logits = output["nli_logits"]
            preds = logits.argmax(dim=1)
            correct += (preds == labels).sum().item()
            total += labels.size(0)
    return correct / total if total else 0.0


def main():
    print("=" * 60)
    print("자원 효율적 한국어 신경망 모델 학습 (CPU-only)")
    print("=" * 60)

    # 경로
    data_dir = Path("data/evaluation")
    nli_path = data_dir / "kornli_dev.tsv"
    nsmc_path = Path("research/alternative_datasets/nsmc_repo/ratings_train.txt")
    model_dir = Path("models")
    model_dir.mkdir(parents=True, exist_ok=True)
    results_dir = Path("data/evaluation/results")
    results_dir.mkdir(parents=True, exist_ok=True)

    if not nli_path.exists():
        print(f"KorNLI 데이터 파일을 찾을 수 없습니다: {nli_path}")
        sys.exit(1)

    # 설정 및 모델
    config_loader = ConfigLoader(
        config_path="config/brain_config.json", auto_reload=False
    )
    config = HybridConfig(config_loader=config_loader)
    print(f"설정: d_model={config.d_model}, n_layers={config.n_layers}, "
          f"vocab_size={config.vocab_size}, low_rank={config.low_rank_factorization}")

    # 학생 모델 생성
    student_model = create_student_model(config_loader)
    param_count = student_model.get_param_count()
    print(f"학생 모델 파라미터: {param_count['total']:,}개 (학습 가능: {param_count['trainable']:,})")

    # 교사 모델 생성 (지식 증류용)
    teacher_model = None
    use_distillation = False
    if nli_path.exists():
        teacher_model = create_teacher_model(config_loader)
        teacher_param_count = teacher_model.get_param_count()
        print(f"교사 모델 파라미터: {teacher_param_count['total']:,}개")
        use_distillation = True
        print("지식 증류 모드 활성화")

    # 데이터 로드
    print("\n[1/3] 데이터 로드 중...")
    nli_a, nli_b, nli_labels = load_kornli(nli_path, max_samples=1000)
    print(f"  KorNLI: {len(nli_a)}개")

    dataset = NLI_Dataset(nli_a, nli_b, nli_labels, max_len=config.max_len, vocab_size=config.vocab_size)
    n_val = len(dataset) // 10
    n_train = len(dataset) - n_val
    train_subset, val_subset = random_split(
        dataset, [n_train, n_val],
        generator=torch.Generator().manual_seed(42),
    )
    train_loader = DataLoader(train_subset, batch_size=8, shuffle=True)
    val_loader = DataLoader(val_subset, batch_size=8, shuffle=False)
    print(f"  학습: {len(train_subset)}개, 검증: {len(val_subset)}개")

    # 학습
    print("\n[2/3] 모델 학습 중 (3 에포크)...")
    history = train_model(
        student_model,
        train_loader,
        val_loader,
        teacher_model=teacher_model,
        epochs=3,
        lr=3e-4,
        device="cpu",
        use_distillation=use_distillation,
    )

    # 검증 평가
    print("\n[3/3] 검증 세트 평가 중...")
    val_acc = evaluate_accuracy(student_model, val_loader)
    print(f"  검증 NLI 정확도: {val_acc:.4f}")

    # 모델 저장 (학생 모델만)
    model_path = model_dir / "korean_encoder_efficient.pt"
    torch.save(
        {
            "encoder": student_model.encoder.state_dict(),
            "nli_head": student_model.nli_head.state_dict(),
            "sentiment_head": student_model.sentiment_head.state_dict(),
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
        },
        model_path,
    )
    print(f"  모델 저장: {model_path}")

    # 결과 저장
    result = {
        "task": "korean_encoder_efficient_training",
        "model_type": "student_low_rank",
        "param_count": param_count,
        "teacher_param_count": teacher_model.get_param_count() if teacher_model else None,
        "train_samples": len(train_subset),
        "val_samples": len(val_subset),
        "epochs": 3,
        "final_train_acc": history["train_acc"][-1],
        "final_val_acc": history["val_acc"][-1],
        "val_acc": round(val_acc, 4),
        "history": history,
        "use_distillation": use_distillation,
        "model_path": str(model_path),
    }
    result_path = results_dir / "efficient_train_result.json"
    with open(result_path, "w", encoding="utf-8") as f:
        json.dump(result, f, ensure_ascii=False, indent=2)
    print(f"  결과 저장: {result_path}")

    print("\n" + "=" * 60)
    print("자원 효율적 모델 학습 완료")
    print("=" * 60)


if __name__ == "__main__":
    main()
