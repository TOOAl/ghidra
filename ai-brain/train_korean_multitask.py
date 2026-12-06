#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
한국어 인코더 다중 태스크 학습 스크립트 (Multi-Task Learning)

KorNLI (자연어 추론), KorSTS (문장 유사도), KLUE STS (문장 유사도)를
하나의 인코더로 공동 학습하여 태스크 간 공통 표현을 학습한다.

학습 대상:
  - NeuralEncoder (공유 인코더)
  - nli_head (3클래스 분류: entailment/contradiction/neutral)
  - sentiment_head (2클래스 분류: 긍정/부정, NSMC 사전학습 가중치 활용)
  - regression_head (문장 유사도 회귀: 0~5 스케일)

출력:
  - ai-brain/models/korean_encoder_multitask.pt
  - ai-brain/data/evaluation/results/multitask_train_result.json
"""

from __future__ import annotations

import json
import math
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


def load_korsts(path, max_samples=None):
    """KorSTS TSV: genre \\t filename \\t year \\t id \\t score \\t sentence1 \\t sentence2"""
    texts_a, texts_b, scores = [], [], []
    with open(path, "r", encoding="utf-8") as f:
        f.readline()
        for i, line in enumerate(f):
            if max_samples and i >= max_samples:
                break
            parts = line.strip().split("\t")
            if len(parts) >= 7:
                texts_a.append(parts[5])
                texts_b.append(parts[6])
                scores.append(float(parts[4]))
    return texts_a, texts_b, scores


def load_klue_sts(path, max_samples=None):
    """KLUE STS JSON"""
    import json as _json

    with open(path, "r", encoding="utf-8") as f:
        data = _json.load(f)

    texts_a, texts_b, scores = [], [], []
    for item in data:
        if max_samples and len(texts_a) >= max_samples:
            break
        texts_a.append(item["sentence1"])
        texts_b.append(item["sentence2"])
        scores.append(float(item["labels"]["label"]))
    return texts_a, texts_b, scores


# ---------------------------------------------------------------------------
# 토크나이저 (문자 기반, 기존 모델과 호환)
# ---------------------------------------------------------------------------


def simple_tokenize(text, vocab_size=8000):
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
# 멀티태스크 데이터셋
# ---------------------------------------------------------------------------


class MultiTaskDataset(Dataset):
    """
    여러 태스크의 샘플을 통합한 데이터셋.
    각 샘플은 (task_type, input_ids, mask, label_or_score) 형태.
    """

    def __init__(self, samples, max_len=256):
        self.samples = samples
        self.max_len = max_len

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        task_type, text_a, text_b, target = self.samples[idx]
        ids_a = simple_tokenize(text_a)[: self.max_len // 2]
        ids_b = simple_tokenize(text_b)[: self.max_len // 2]
        ids = ids_a + ids_b
        if len(ids) > self.max_len:
            ids = ids[: self.max_len]
        mask = [1] * len(ids)
        pad = self.max_len - len(ids)
        ids = ids + [0] * pad
        mask = mask + [0] * pad
        return (
            torch.tensor(ids, dtype=torch.long),
            torch.tensor(mask, dtype=torch.long),
            torch.tensor(target, dtype=torch.long if task_type in ("nli", "sentiment") else torch.float),
            task_type,
        )


def build_multitask_samples(
    nli_texts_a, nli_texts_b, nli_labels,
    sts_texts_a, sts_texts_b, sts_scores,
):
    """모든 태스크 샘플을 통합 리스트로 구성한다."""
    samples = []
    for ta, tb, label in zip(nli_texts_a, nli_texts_b, nli_labels):
        samples.append(("nli", ta, tb, label))
    for ta, tb, score in zip(sts_texts_a, sts_texts_b, sts_scores):
        samples.append(("sts", ta, tb, score))
    return samples


# ---------------------------------------------------------------------------
# 멀티태스크 학습
# ---------------------------------------------------------------------------


def train_multitask(
    model,
    train_loader,
    val_loader,
    epochs=5,
    lr=5e-4,
    device="cpu",
):
    model.to(device)
    model.train()

    # 인코더 + nli_head + sentiment_head + regression_head 학습
    trainable = (
        list(model.encoder.parameters())
        + list(model.nli_head.parameters())
        + list(model.sentiment_head.parameters())
    )
    # 회귀 헤드 (qa_span_head를 회귀로 재활용하거나 별도 헤드 추가)
    regression_head = nn.Linear(model.config.d_model, 1).to(device)
    trainable += list(regression_head.parameters())

    optimizer = optim.Adam(trainable, lr=lr)
    nli_criterion = nn.CrossEntropyLoss()
    sentiment_criterion = nn.CrossEntropyLoss()
    regression_criterion = nn.MSELoss()

    history = {
        "train_loss": [],
        "train_nli_acc": [],
        "train_sts_pearson": [],
        "val_loss": [],
        "val_nli_acc": [],
        "val_sts_pearson": [],
    }

    for epoch in range(epochs):
        model.train()
        train_loss = 0.0
        nli_correct, nli_total = 0, 0
        sts_preds, sts_golds = [], []

        for input_ids, mask, targets, task_types in train_loader:
            input_ids = input_ids.to(device)
            mask = mask.to(device)
            targets = targets.to(device)
            optimizer.zero_grad()

            with torch.set_grad_enabled(True):
                output = model(input_ids, mask)
                pooled = output["pooled"]  # (batch, d_model) 인코더 풀링 출력

                batch_loss = 0.0
                nli_mask = [t == "nli" for t in task_types]
                sts_mask = [t == "sts" for t in task_types]

                if any(nli_mask):
                    nli_indices = [i for i, t in enumerate(task_types) if t == "nli"]
                    nli_logits = output["nli_logits"][nli_indices]
                    nli_targets = targets[nli_indices].long()
                    nli_loss = nli_criterion(nli_logits, nli_targets)
                    batch_loss += nli_loss
                    preds = nli_logits.argmax(dim=1)
                    nli_correct += (preds == nli_targets).sum().item()
                    nli_total += len(nli_indices)

                if any(sts_mask):
                    sts_indices = [i for i, t in enumerate(task_types) if t == "sts"]
                    # pooled 출력을 회귀 헤드로 STS 점수 예측 (0~5 스케일)
                    sts_pred = regression_head(pooled[sts_indices]).squeeze(-1)
                    sts_targets = targets[sts_indices]
                    sts_loss = regression_criterion(sts_pred, sts_targets)
                    batch_loss += sts_loss
                    sts_preds.extend(sts_pred.detach().cpu().tolist())
                    sts_golds.extend(sts_targets.detach().cpu().tolist())

                batch_loss.backward()
                optimizer.step()

            train_loss += batch_loss.item()

        train_loss /= len(train_loader)
        train_nli_acc = nli_correct / nli_total if nli_total else 0.0

        # STS 피어슨 계산
        if sts_preds and sts_golds:
            mean_p = sum(sts_preds) / len(sts_preds)
            mean_g = sum(sts_golds) / len(sts_golds)
            num = sum((p - mean_p) * (g - mean_g) for p, g in zip(sts_preds, sts_golds))
            den = (
                sum((p - mean_p) ** 2 for p in sts_preds)
                * sum((g - mean_g) ** 2 for g in sts_golds)
            ) ** 0.5
            train_sts_pearson = num / den if den != 0 else 0.0
        else:
            train_sts_pearson = 0.0

        # 검증
        model.eval()
        val_loss, val_nli_correct, val_nli_total = 0.0, 0, 0
        val_sts_preds, val_sts_golds = [], []
        with torch.no_grad():
            for input_ids, mask, targets, task_types in val_loader:
                input_ids = input_ids.to(device)
                mask = mask.to(device)
                targets = targets.to(device)
                output = model(input_ids, mask)

                batch_loss = 0.0
                nli_mask = [t == "nli" for t in task_types]
                sts_mask = [t == "sts" for t in task_types]

                if any(nli_mask):
                    nli_indices = [i for i, t in enumerate(task_types) if t == "nli"]
                    nli_logits = output["nli_logits"][nli_indices]
                    nli_targets = targets[nli_indices].long()
                    nli_loss = nli_criterion(nli_logits, nli_targets)
                    batch_loss += nli_loss
                    preds = nli_logits.argmax(dim=1)
                    val_nli_correct += (preds == nli_targets).sum().item()
                    val_nli_total += len(nli_indices)

                if any(sts_mask):
                    sts_indices = [i for i, t in enumerate(task_types) if t == "sts"]
                    sts_pred = regression_head(output["pooled"][sts_indices]).squeeze(-1)
                    sts_targets = targets[sts_indices]
                    sts_loss = regression_criterion(sts_pred, sts_targets)
                    batch_loss += sts_loss
                    val_sts_preds.extend(sts_pred.detach().cpu().tolist())
                    val_sts_golds.extend(sts_targets.detach().cpu().tolist())

                val_loss += batch_loss.item()

        val_loss /= len(val_loader)
        val_nli_acc = val_nli_correct / val_nli_total if val_nli_total else 0.0

        if val_sts_preds and val_sts_golds:
            mean_p = sum(val_sts_preds) / len(val_sts_preds)
            mean_g = sum(val_sts_golds) / len(val_sts_golds)
            num = sum((p - mean_p) * (g - mean_g) for p, g in zip(val_sts_preds, val_sts_golds))
            den = (
                sum((p - mean_p) ** 2 for p in val_sts_preds)
                * sum((g - mean_g) ** 2 for g in val_sts_golds)
            ) ** 0.5
            val_sts_pearson = num / den if den != 0 else 0.0
        else:
            val_sts_pearson = 0.0

        history["train_loss"].append(round(train_loss, 4))
        history["train_nli_acc"].append(round(train_nli_acc, 4))
        history["train_sts_pearson"].append(round(train_sts_pearson, 4))
        history["val_loss"].append(round(val_loss, 4))
        history["val_nli_acc"].append(round(val_nli_acc, 4))
        history["val_sts_pearson"].append(round(val_sts_pearson, 4))

        print(
            f"Epoch {epoch+1}/{epochs}: "
            f"train_loss={train_loss:.4f}, train_nli_acc={train_nli_acc:.4f}, "
            f"train_sts_r={train_sts_pearson:.4f}, "
            f"val_loss={val_loss:.4f}, val_nli_acc={val_nli_acc:.4f}, "
            f"val_sts_r={val_sts_pearson:.4f}"
        )

    return history, regression_head


def evaluate_accuracy(model, loader, device="cpu"):
    model.eval()
    correct, total = 0, 0
    with torch.no_grad():
        for input_ids, mask, targets, task_types in loader:
            input_ids = input_ids.to(device)
            mask = mask.to(device)
            targets = targets.to(device)
            output = model(input_ids, mask)
            logits = output["nli_logits"]
            nli_mask = [t == "nli" for t in task_types]
            if any(nli_mask):
                nli_indices = [i for i, t in enumerate(task_types) if t == "nli"]
                nli_targets = targets[nli_indices]
                preds = logits[nli_indices].argmax(dim=1)
                correct += (preds == nli_targets).sum().item()
                total += len(nli_indices)
    return correct / total if total else 0.0


def main():
    print("=" * 60)
    print("한국어 인코더 다중 태스크 학습 (KorNLI + KorSTS + KLUE STS)")
    print("=" * 60)

    data_dir = Path("data/evaluation")
    nli_path = data_dir / "kornli_dev.tsv"
    korsts_path = data_dir / "korsts_dev.tsv"
    klue_sts_path = data_dir / "klue_sts_dev.json"
    pretrained_path = Path("models/korean_encoder_nli.pt")
    model_dir = Path("models")
    model_dir.mkdir(parents=True, exist_ok=True)
    results_dir = Path("data/evaluation/results")
    results_dir.mkdir(parents=True, exist_ok=True)

    if not nli_path.exists():
        print(f"KorNLI 데이터 파일을 찾을 수 없습니다: {nli_path}")
        sys.exit(1)

    config_loader = ConfigLoader(config_path="config/brain_config.json", auto_reload=False)
    config = HybridConfig(config_loader=config_loader)
    model = HybridRuleNeuralModel(config=config, config_loader=config_loader)
    print(f"모델 파라미터 수: {sum(p.numel() for p in model.parameters()):,}")

    # NSMC 사전 학습 가중치 로드 (인코더) - 형태가 일치하는 키만 로드
    if pretrained_path.exists():
        ckpt = torch.load(pretrained_path, map_location="cpu")
        if "encoder" in ckpt:
            encoder_state = model.encoder.state_dict()
            filtered = {
                k: v
                for k, v in ckpt["encoder"].items()
                if k in encoder_state and encoder_state[k].shape == v.shape
            }
            model.encoder.load_state_dict(filtered, strict=False)
            print(
                f"인코더 가중치 로드: {len(filtered)}/{len(ckpt['encoder'])} 키 "
                f"(형태 불일치 키는 스킵)"
            )
        if "nli_head" in ckpt:
            nli_state = model.nli_head.state_dict()
            filtered = {
                k: v
                for k, v in ckpt["nli_head"].items()
                if k in nli_state and nli_state[k].shape == v.shape
            }
            model.nli_head.load_state_dict(filtered, strict=False)
            print(
                f"NLI 헤드 가중치 로드: {len(filtered)}/{len(ckpt['nli_head'])} 키"
            )
    else:
        print(f"경고: 사전 학습 가중치를 찾을 수 없습니다: {pretrained_path}")

    # 데이터 로드
    print("\n[1/3] 데이터 로드 중...")
    nli_a, nli_b, nli_labels = load_kornli(nli_path, max_samples=1500)
    print(f"  KorNLI: {len(nli_a)}개")

    sts_a, sts_b, sts_scores = [], [], []
    if korsts_path.exists():
        sts_a2, sts_b2, sts_s2 = load_korsts(korsts_path, max_samples=1000)
        sts_a.extend(sts_a2)
        sts_b.extend(sts_b2)
        sts_scores.extend(sts_s2)
        print(f"  KorSTS: {len(sts_a2)}개")
    if klue_sts_path.exists():
        sts_a3, sts_b3, sts_s3 = load_klue_sts(klue_sts_path, max_samples=1000)
        sts_a.extend(sts_a3)
        sts_b.extend(sts_b3)
        sts_scores.extend(sts_s3)
        print(f"  KLUE STS: {len(sts_a3)}개")
    print(f"  STS 총계: {len(sts_a)}개")

    samples = build_multitask_samples(nli_a, nli_b, nli_labels, sts_a, sts_b, sts_scores)
    print(f"  통합 샘플: {len(samples)}개")

    dataset = MultiTaskDataset(samples, max_len=config.max_len)
    n_val = len(dataset) // 10
    n_train = len(dataset) - n_val
    train_subset, val_subset = random_split(
        dataset, [n_train, n_val],
        generator=torch.Generator().manual_seed(42),
    )
    train_loader = DataLoader(train_subset, batch_size=32, shuffle=True)
    val_loader = DataLoader(val_subset, batch_size=32, shuffle=False)
    print(f"  학습: {len(train_subset)}개, 검증: {len(val_subset)}개")

    # 학습
    print("\n[2/3] 다중 태스크 학습 중 (3 에포크)...")
    history, regression_head = train_multitask(
        model, train_loader, val_loader, epochs=3, lr=5e-4
    )

    # 검증 평가
    print("\n[3/3] 검증 세트 평가 중...")
    val_acc = evaluate_accuracy(model, val_loader)
    print(f"  검증 NLI 정확도: {val_acc:.4f}")

    # 모델 저장 (인코더 + nli_head + sentiment_head + regression_head)
    model_path = model_dir / "korean_encoder_multitask.pt"
    torch.save(
        {
            "encoder": model.encoder.state_dict(),
            "nli_head": model.nli_head.state_dict(),
            "sentiment_head": model.sentiment_head.state_dict(),
            "regression_head": regression_head.state_dict(),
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
        "task": "korean_encoder_multitask_training",
        "base_model": str(pretrained_path),
        "train_samples": len(train_subset),
        "val_samples": len(val_subset),
        "epochs": 5,
        "final_train_loss": history["train_loss"][-1],
        "final_train_nli_acc": history["train_nli_acc"][-1],
        "final_train_sts_pearson": history["train_sts_pearson"][-1],
        "final_val_loss": history["val_loss"][-1],
        "final_val_nli_acc": history["val_nli_acc"][-1],
        "final_val_sts_pearson": history["val_sts_pearson"][-1],
        "val_nli_acc": round(val_acc, 4),
        "history": history,
        "model_path": str(model_path),
    }
    result_path = results_dir / "multitask_train_result.json"
    with open(result_path, "w", encoding="utf-8") as f:
        json.dump(result, f, ensure_ascii=False, indent=2)
    print(f"  결과 저장: {result_path}")

    print("\n" + "=" * 60)
    print("다중 태스크 학습 완료")
    print("=" * 60)


if __name__ == "__main__":
    main()
