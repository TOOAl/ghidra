"""경량 신경망 바인딩 모델 학습 스크립트.

MULTILINGUAL_CORPUS의 ground truth를 약한 라벨(weak supervision)로 사용하여
LightweightBindingModel을 학습한다.

학습 후 모델은 models/ 디렉토리에 저장되고, ONNX 변환 및 양자화 파이프라인으로
연결될 수 있다.
"""

from __future__ import annotations

import json
import os
import random
from typing import Optional

import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

from brain_engine.multilingual_corpus_evaluation import MULTILINGUAL_CORPUS
from brain_engine.neural_binding import (
    LightweightBindingModel,
    build_char_vocab,
    encode_text,
    VARIABLE_TYPES,
    TAG_TO_ID,
    ID_TO_TAG,
)

# 모델 저장 디렉토리
MODEL_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "models")
os.makedirs(MODEL_DIR, exist_ok=True)

# 랜덤 시드 고정
random.seed(42)
torch.manual_seed(42)


def build_training_samples(
    max_len: int = 128,
    train_ratio: float = 0.8,
) -> tuple[
    dict[str, torch.Tensor],  # train_input_ids
    dict[str, torch.Tensor],  # train_attention_mask
    dict[str, torch.Tensor],  # train_labels (var_type -> (batch, seq_len))
    dict[str, torch.Tensor],  # val_input_ids
    dict[str, torch.Tensor],  # val_attention_mask
    dict[str, torch.Tensor],  # val_labels
    dict[str, int],           # vocab
]:
    """MULTILINGUAL_CORPUS로부터 학습/검증 샘플을 구성한다.

    각 변수별 ground truth span을 BIO 태그로 변환하여 라벨링한다.
    """
    # 모든 텍스트로 어휘 사전 구축
    all_texts = []
    for lang_data in MULTILINGUAL_CORPUS.values():
        for tc in lang_data:
            all_texts.append(tc.text)
    vocab = build_char_vocab(all_texts)
    pad_id = vocab["[PAD]"]
    unk_id = vocab["[UNK]"]

    # 모든 샘플 수집 (언어별)
    all_samples = []
    for lang, lang_data in MULTILINGUAL_CORPUS.items():
        for tc in lang_data:
            gt = tc.ground_truth
            all_samples.append((tc.text, gt, lang))

    random.shuffle(all_samples)
    split_idx = int(len(all_samples) * train_ratio)
    train_samples = all_samples[:split_idx]
    val_samples = all_samples[split_idx:]

    def encode_samples(samples):
        input_ids_list = []
        mask_list = []
        labels_dict: dict[str, list[list[int]]] = {vt: [] for vt in VARIABLE_TYPES}

        for text, gt, lang in samples:
            input_ids, tokens, mask = encode_text(text, vocab, max_len=max_len)
            input_ids_list.append(input_ids.squeeze(0))
            mask_list.append(mask.squeeze(0))

            # 각 변수별 BIO 라벨 생성
            for var_type in VARIABLE_TYPES:
                labels = [TAG_TO_ID["O"]] * len(tokens)
                gt_values = gt.get(var_type, [])
                for gt_val in gt_values:
                    gt_chars = list(gt_val.replace(" ", ""))
                    # 토큰 시퀀스에서 gt_chars와 일치하는 구간 찾기
                    found = False
                    for i in range(len(tokens) - len(gt_chars) + 1):
                        if tokens[i:i + len(gt_chars)] == gt_chars:
                            labels[i] = TAG_TO_ID["B"]
                            for j in range(1, len(gt_chars)):
                                if i + j < len(tokens):
                                    labels[i + j] = TAG_TO_ID["I"]
                            found = True
                            break
                    if not found:
                        # 정확한 매칭 실패 시 부분 매칭 시도
                        pass
                labels_dict[var_type].append(labels)

        input_ids_tensor = torch.stack(input_ids_list)
        mask_tensor = torch.stack(mask_list)
        labels_tensors = {
            vt: torch.tensor(labels_dict[vt], dtype=torch.long)
            for vt in VARIABLE_TYPES
        }
        return input_ids_tensor, mask_tensor, labels_tensors

    train_input_ids, train_mask, train_labels = encode_samples(train_samples)
    val_input_ids, val_mask, val_labels = encode_samples(val_samples)

    return (
        train_input_ids, train_mask, train_labels,
        val_input_ids, val_mask, val_labels,
        vocab,
    )


def train_model(
    epochs: int = 20,
    batch_size: int = 16,
    lr: float = 1e-3,
    d_model: int = 64,
    max_len: int = 128,
) -> LightweightBindingModel:
    """경량 신경망 모델을 학습한다."""
    (
        train_input_ids, train_mask, train_labels,
        val_input_ids, val_mask, val_labels,
        vocab,
    ) = build_training_samples(max_len=max_len)

    vocab_size = len(vocab)
    model = LightweightBindingModel(
        vocab_size=vocab_size,
        d_model=d_model,
        pad_token_id=vocab["[PAD]"],
    )

    optimizer = torch.optim.Adam(model.parameters(), lr=lr)

    # 데이터로더
    train_dataset = TensorDataset(
        train_input_ids, train_mask,
        *[train_labels[vt] for vt in VARIABLE_TYPES]
    )
    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)

    val_dataset = TensorDataset(
        val_input_ids, val_mask,
        *[val_labels[vt] for vt in VARIABLE_TYPES]
    )
    val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False)

    best_val_loss = float("inf")
    best_state = None

    for epoch in range(epochs):
        # 학습
        model.train()
        train_loss = 0.0
        for batch in train_loader:
            input_ids = batch[0]
            mask = batch[1]
            var_labels = batch[2:]

            optimizer.zero_grad()
            output = model(input_ids, mask)
            logits_dict = output["logits"]

            loss = 0.0
            for i, var_type in enumerate(VARIABLE_TYPES):
                logits = logits_dict[var_type]  # (batch, seq_len, 3)
                labels = var_labels[i]  # (batch, seq_len)
                loss += nn.CrossEntropyLoss(ignore_index=TAG_TO_ID["O"])(
                    logits.transpose(1, 2), labels
                )
            loss = loss / len(VARIABLE_TYPES)

            loss.backward()
            optimizer.step()
            train_loss += loss.item()

        train_loss /= len(train_loader)

        # 검증
        model.eval()
        val_loss = 0.0
        with torch.no_grad():
            for batch in val_loader:
                input_ids = batch[0]
                mask = batch[1]
                var_labels = batch[2:]

                output = model(input_ids, mask)
                logits_dict = output["logits"]

                loss = 0.0
                for i, var_type in enumerate(VARIABLE_TYPES):
                    logits = logits_dict[var_type]
                    labels = var_labels[i]
                    loss += nn.CrossEntropyLoss(ignore_index=TAG_TO_ID["O"])(
                        logits.transpose(1, 2), labels
                    )
                loss = loss / len(VARIABLE_TYPES)
                val_loss += loss.item()

        val_loss /= len(val_loader)

        print(
            f"Epoch {epoch+1}/{epochs} | "
            f"Train Loss: {train_loss:.4f} | Val Loss: {val_loss:.4f}"
        )

        if val_loss < best_val_loss:
            best_val_loss = val_loss
            best_state = {k: v.clone() for k, v in model.state_dict().items()}

    # 최고 가중치 복원
    if best_state is not None:
        model.load_state_dict(best_state)

    # 모델 저장
    model_path = os.path.join(MODEL_DIR, "lightweight_binding.pt")
    torch.save({
        "model_state_dict": model.state_dict(),
        "vocab": vocab,
        "d_model": d_model,
        "pad_token_id": vocab["[PAD]"],
    }, model_path)
    print(f"\n모델 저장: {model_path}")

    # 어휘 사전 저장
    vocab_path = os.path.join(MODEL_DIR, "vocab.json")
    with open(vocab_path, "w", encoding="utf-8") as f:
        json.dump(vocab, f, ensure_ascii=False, indent=2)
    print(f"어휘 사전 저장: {vocab_path}")

    return model


if __name__ == "__main__":
    print("=== 경량 신경망 바인딩 모델 학습 시작 ===")
    model = train_model(epochs=20, batch_size=16, lr=1e-3, d_model=64, max_len=128)
    print("=== 학습 완료 ===")
