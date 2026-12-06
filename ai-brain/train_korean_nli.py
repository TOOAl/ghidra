#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
한국어 인코더 NLI 태스크 미세조정 스크립트 (KorNLI)

NSMC 사전 학습 가중치(in korean_encoder_nsmc.pt)를 로드하고,
KorNLI 데이터로 인코더 + NLI 분류 헤드(nli_head)를 미세조정하여
신경망 절대 성능(특히 NLI 정확도)을 향상시킨다.

학습 대상:
  - NeuralEncoder (NSMC 사전 학습 가중치에서 시작)
  - nli_head (entailment / contradiction / neutral 3클래스 분류)

출력:
  - ai-brain/models/korean_encoder_nli.pt (인코더 + nli_head 가중치)
  - ai-brain/data/evaluation/results/nli_finetune_result.json (학습 결과)
"""

from __future__ import annotations

import json
import os
import sys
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
# 데이터 로더 (KorNLI TSV: sentence1 \t sentence2 \t gold_label)
# ---------------------------------------------------------------------------


NLI_LABELS = ["entailment", "contradiction", "neutral"]
LABEL_TO_ID = {label: i for i, label in enumerate(NLI_LABELS)}


def load_kornli(path, max_samples=None):
    texts_a, texts_b, labels = [], [], []
    with open(path, "r", encoding="utf-8") as f:
        f.readline()  # 헤더 스킵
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


# ---------------------------------------------------------------------------
# 토크나이저 (모델의 문자 기반 토크나이저와 동일 로직)
# ---------------------------------------------------------------------------


def simple_tokenize(text, vocab_size=3000):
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


class NLI_Dataset(Dataset):
    def __init__(self, texts_a, texts_b, labels, max_len=128):
        self.items = []
        for ta, tb, label in zip(texts_a, texts_b, labels):
            ids_a = simple_tokenize(ta)[: max_len // 2]
            ids_b = simple_tokenize(tb)[: max_len // 2]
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


# ---------------------------------------------------------------------------
# 미세조정
# ---------------------------------------------------------------------------


def load_pretrained_encoder(model, ckpt_path):
    """NSMC 사전 학습 가중치에서 인코더 가중치를 로드한다."""
    ckpt = torch.load(ckpt_path, map_location="cpu")
    if "encoder" in ckpt:
        model.encoder.load_state_dict(ckpt["encoder"])
        print(f"인코더 가중치 로드: {ckpt_path}")
    else:
        print(f"경고: {ckpt_path}에 encoder 키가 없음. 랜덤 초기화 사용.")


def fine_tune_nli(model, train_loader, val_loader, epochs=5, lr=5e-4, device="cpu"):
    model.to(device)
    model.train()

    # 인코더 + nli_head만 학습 (sentiment_head, qa_span_head 등은 고정)
    trainable = list(model.encoder.parameters()) + list(model.nli_head.parameters())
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
                logits = output["nli_logits"]  # (batch, 3)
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


def evaluate_accuracy(model, loader, device="cpu"):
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
            logits = output["nli_logits"]
            preds = logits.argmax(dim=1)
            correct += (preds == labels).sum().item()
            total += labels.size(0)
    return correct / total if total else 0.0


def main():
    print("=" * 60)
    print("한국어 인코더 NLI 태스크 미세조정 (KorNLI)")
    print("=" * 60)

    # 경로
    data_dir = Path("data/evaluation")
    nli_path = data_dir / "kornli_dev.tsv"
    pretrained_path = Path("models/korean_encoder_nsmc.pt")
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
    model = HybridRuleNeuralModel(config=config, config_loader=config_loader)
    print(f"모델 파라미터 수: {sum(p.numel() for p in model.parameters()):,}")

    # NSMC 사전 학습 가중치 로드 (인코더만)
    if pretrained_path.exists():
        load_pretrained_encoder(model, pretrained_path)
    else:
        print(f"경고: 사전 학습 가중치를 찾을 수 없습니다: {pretrained_path}")

    # 데이터 로드
    print("\n[1/3] KorNLI 데이터 로드 중...")
    texts_a, texts_b, labels = load_kornli(nli_path, max_samples=2000)
    print(f"  총 샘플: {len(texts_a)}개")
    label_counts = {l: labels.count(i) for l, i in LABEL_TO_ID.items()}
    print(f"  라벨 분포: {label_counts}")

    dataset = NLI_Dataset(texts_a, texts_b, labels, max_len=config.max_len)
    # 학습:검증 = 9:1
    n_val = len(dataset) // 10
    n_train = len(dataset) - n_val
    train_subset, val_subset = random_split(
        dataset, [n_train, n_val],
        generator=torch.Generator().manual_seed(42),
    )
    train_loader = DataLoader(train_subset, batch_size=64, shuffle=True)
    val_loader = DataLoader(val_subset, batch_size=64, shuffle=False)
    print(f"  학습 서브셋: {len(train_subset)}개, 검증 서브셋: {len(val_subset)}개")

    # 미세조정
    print("\n[2/3] NLI 미세조정 학습 중 (5 에포크)...")
    history = fine_tune_nli(model, train_loader, val_loader, epochs=5, lr=5e-4)

    # 검증 세트 정확도
    val_acc = evaluate_accuracy(model, val_loader)
    print(f"  검증 정확도: {val_acc:.4f}")

    # 모델 저장 (인코더 + nli_head)
    model_path = model_dir / "korean_encoder_nli.pt"
    torch.save(
        {
            "encoder": model.encoder.state_dict(),
            "nli_head": model.nli_head.state_dict(),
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
        "task": "korean_encoder_nli_finetuning",
        "base_model": str(pretrained_path),
        "train_samples": len(train_subset),
        "val_samples": len(val_subset),
        "epochs": 5,
        "final_train_acc": history["train_acc"][-1],
        "final_val_acc": history["val_acc"][-1],
        "history": history,
        "model_path": str(model_path),
    }
    result_path = results_dir / "nli_finetune_result.json"
    with open(result_path, "w", encoding="utf-8") as f:
        json.dump(result, f, ensure_ascii=False, indent=2)
    print(f"  결과 저장: {result_path}")

    print("\n" + "=" * 60)
    print("NLI 미세조정 완료")
    print("=" * 60)


if __name__ == "__main__":
    main()
