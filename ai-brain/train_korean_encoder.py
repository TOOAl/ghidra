#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
한국어 인코더 사전 학습 스크립트 (NSMC 영화 리뷰 감성 분석)

HybridRuleNeuralModel의 인코더 + sentiment_head를 NSMC 데이터로
사전 학습하여 신경망 절대 성능을 향상시킨다.

학습 대상:
  - NeuralEncoder (임베딩 + Transformer 블록)
  - sentiment_head (긍정/부정 이진 분류)

출력:
  - ai-brain/models/korean_encoder_nsmc.pt (모델 가중치)
  - ai-brain/data/evaluation/results/nsmc_train_result.json (학습 결과)
"""

from __future__ import annotations

import json
import math
import os
import random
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
from brain_engine.model import HybridConfig, HybridRuleNeuralModel


# ---------------------------------------------------------------------------
# 데이터 로더 (NSMC TSV: id \t document \t label)
# ---------------------------------------------------------------------------


def load_nsmc(path: Path | str, max_samples: Optional[int] = None):
    texts, labels = [], []
    with open(path, "r", encoding="utf-8") as f:
        f.readline()  # 헤더 스킵
        for i, line in enumerate(f):
            if max_samples and i >= max_samples:
                break
            parts = line.strip().split("\t")
            if len(parts) >= 3:
                texts.append(parts[1])
                labels.append(int(parts[2]))
    return texts, labels


# ---------------------------------------------------------------------------
# 토크나이저 (모델의 문자 기반 토크나이저와 동일 로직)
# ---------------------------------------------------------------------------


def simple_tokenize(text: str, vocab_size: int = 3000) -> list[int]:
    ids = []
    for ch in text:
        code = ord(ch)
        if 0xAC00 <= code <= 0xD7AF:  # 한글
            token_id = (code - 0xAC00) % vocab_size
        elif 0x4E00 <= code <= 0x9FFF:  # 한자
            token_id = (code - 0x4E00 + 10000) % vocab_size
        elif 0x3040 <= code <= 0x30FF:  # 히라가나/카타카나
            token_id = (code - 0x3040 + 20000) % vocab_size
        elif code < 128:  # ASCII
            token_id = code % vocab_size
        else:
            token_id = 0
        ids.append(token_id)
    return ids or [0]


class NSMCDataset(Dataset):
    def __init__(self, texts, labels, max_len: int = 128):
        self.items = []
        for text, label in zip(texts, labels):
            ids = simple_tokenize(text)[:max_len]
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
# 학습
# ---------------------------------------------------------------------------


def train_model(
    model: HybridRuleNeuralModel,
    train_loader: DataLoader,
    val_loader: DataLoader,
    epochs: int = 5,
    lr: float = 1e-3,
    device: str = "cpu",
) -> dict:
    model.to(device)
    model.train()

    # 인코더 + sentiment_head만 학습 (nli_head, qa_span_head 등은 고정)
    trainable = list(model.encoder.parameters()) + list(
        model.sentiment_head.parameters()
    )
    optimizer = optim.Adam(trainable, lr=lr)
    criterion = nn.CrossEntropyLoss()

    history = {"train_loss": [], "train_acc": [], "val_loss": [], "val_acc": []}

    for epoch in range(epochs):
        model.train()
        train_loss, train_correct, train_total = 0.0, 0, 0
        for input_ids, mask, labels in train_loader:
            input_ids, mask, labels = (
                input_ids.to(device),
                mask.to(device),
                labels.to(device),
            )
            optimizer.zero_grad()
            with torch.set_grad_enabled(True):
                output = model(input_ids, mask)
                logits = output["sentiment_logits"]  # (batch, 2)
                loss = criterion(logits, labels)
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
        val_loss, val_correct, val_total = 0.0, 0, 0
        with torch.no_grad():
            for input_ids, mask, labels in val_loader:
                input_ids, mask, labels = (
                    input_ids.to(device),
                    mask.to(device),
                    labels.to(device),
                )
                output = model(input_ids, mask)
                logits = output["sentiment_logits"]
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
            input_ids, mask, labels = (
                input_ids.to(device),
                mask.to(device),
                labels.to(device),
            )
            output = model(input_ids, mask)
            logits = output["sentiment_logits"]
            preds = logits.argmax(dim=1)
            correct += (preds == labels).sum().item()
            total += labels.size(0)
    return correct / total if total else 0.0


def main():
    print("=" * 60)
    print("한국어 인코더 사전 학습 (NSMC 감성 분석)")
    print("=" * 60)

    # 경로
    data_dir = Path("research/alternative_datasets/nsmc_repo")
    train_path = data_dir / "ratings_train.txt"
    test_path = data_dir / "ratings_test.txt"
    model_dir = Path("models")
    model_dir.mkdir(parents=True, exist_ok=True)
    results_dir = Path("data/evaluation/results")
    results_dir.mkdir(parents=True, exist_ok=True)

    if not train_path.exists() or not test_path.exists():
        print(f"NSMC 데이터 파일을 찾을 수 없습니다: {data_dir}")
        sys.exit(1)

    # 설정 및 모델
    config_loader = ConfigLoader(
        config_path="config/brain_config.json", auto_reload=False
    )
    config = HybridConfig(config_loader=config_loader)
    model = HybridRuleNeuralModel(config=config, config_loader=config_loader)
    print(f"모델 파라미터 수: {sum(p.numel() for p in model.parameters()):,}")

    # 데이터 로드
    print("\n[1/3] NSMC 데이터 로드 중...")
    train_texts, train_labels = load_nsmc(train_path, max_samples=10000)
    test_texts, test_labels = load_nsmc(test_path, max_samples=2000)
    print(f"  학습: {len(train_texts)}개, 테스트: {len(test_texts)}개")

    full_dataset = NSMCDataset(train_texts, train_labels, max_len=config.max_len)
    # 학습:검증 = 9:1
    n_val = len(full_dataset) // 10
    n_train = len(full_dataset) - n_val
    train_subset, val_subset = random_split(
        full_dataset, [n_train, n_val],
        generator=torch.Generator().manual_seed(42),
    )
    train_loader = DataLoader(train_subset, batch_size=64, shuffle=True)
    val_loader = DataLoader(val_subset, batch_size=64, shuffle=False)
    test_dataset = NSMCDataset(test_texts, test_labels, max_len=config.max_len)
    test_loader = DataLoader(test_dataset, batch_size=64, shuffle=False)
    print(f"  학습 서브셋: {len(train_subset)}개, 검증 서브셋: {len(val_subset)}개")

    # 학습
    print("\n[2/3] 모델 학습 중 (5 에포크)...")
    history = train_model(model, train_loader, val_loader, epochs=5, lr=1e-3)

    # 테스트 평가
    print("\n[3/3] 테스트 세트 평가 중...")
    test_acc = evaluate_accuracy(model, test_loader)
    print(f"  테스트 정확도: {test_acc:.4f}")

    # 모델 저장
    model_path = model_dir / "korean_encoder_nsmc.pt"
    torch.save(
        {
            "encoder": model.encoder.state_dict(),
            "sentiment_head": model.sentiment_head.state_dict(),
            "config": {
                "vocab_size": config.vocab_size,
                "d_model": config.d_model,
                "n_heads": config.n_heads,
                "n_layers": config.n_layers,
                "d_ff": config.d_ff,
                "max_len": config.max_len,
                "dropout": config.dropout,
            },
        },
        model_path,
    )
    print(f"  모델 저장: {model_path}")

    # 결과 저장
    result = {
        "task": "nsmc_sentiment_pretraining",
        "train_samples": len(train_texts),
        "val_samples": len(val_subset),
        "test_samples": len(test_texts),
        "epochs": 5,
        "final_train_acc": history["train_acc"][-1],
        "final_val_acc": history["val_acc"][-1],
        "test_acc": round(test_acc, 4),
        "history": history,
        "model_path": str(model_path),
    }
    result_path = results_dir / "nsmc_train_result.json"
    with open(result_path, "w", encoding="utf-8") as f:
        json.dump(result, f, ensure_ascii=False, indent=2)
    print(f"  결과 저장: {result_path}")

    print("\n" + "=" * 60)
    print("사전 학습 완료")
    print("=" * 60)


if __name__ == "__main__":
    main()
