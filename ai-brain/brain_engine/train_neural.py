"""경량 신경망 바인딩 모델 학습 스크립트.

데이터 증강을 통해 학습 데이터를 확대하고,
TransformerBindingModel 또는 LightweightBindingModel을 약한 감독 학습(weak supervision)으로 학습한다.

Attention is All You Need (Vaswani et al., 2017) 아키텍처를 적용한
Transformer 인코더를 기본 모델로 사용한다.

서브워드 토크나이저 (SentencePiece) 를 사용하여 다언어 텍스트를 통합 처리한다.
"""

from __future__ import annotations

import json
import os
import random
from typing import Optional

import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

from brain_engine.data_augmentation import build_augmented_corpus
from brain_engine.neural_binding import (
    LightweightBindingModel,
    VARIABLE_TYPES,
    TAG_TO_ID,
    ID_TO_TAG,
    encode_text,
    build_sentencepiece_tokenizer_for_texts,
)
from brain_engine.transformer_binding import TransformerBindingModel
from brain_engine.tokenizer_utils import SentencePieceTokenizer

# 모델 저장 디렉토리
MODEL_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "models")
os.makedirs(MODEL_DIR, exist_ok=True)

# 랜덤 시드 고정
random.seed(42)
torch.manual_seed(42)


def build_training_samples(
    samples_per_original: int = 3,
    max_total: Optional[int] = None,
    max_len: int = 128,
    train_ratio: float = 0.8,
    spm_vocab_size: int = 1000,
    spm_model_type: str = "bpe",
) -> tuple[
    torch.Tensor,  # train_input_ids
    torch.Tensor,  # train_attention_mask
    dict[str, torch.Tensor],  # train_labels (var_type -> (batch, seq_len))
    torch.Tensor,  # val_input_ids
    torch.Tensor,  # val_attention_mask
    dict[str, torch.Tensor],  # val_labels
    SentencePieceTokenizer,  # tokenizer
]:
    """증강된 코퍼스로부터 학습/검증 샘플을 구성한다.

    SentencePiece 토크나이저를 학습하고, 각 변수별 ground truth span을 BIO 태그로 변환하여 라벨링한다.
    """
    # 증강된 샘플 리스트 생성
    all_samples = build_augmented_corpus(
        samples_per_original=samples_per_original,
        max_total=max_total,
    )

    # 모든 텍스트로 SentencePiece 토크나이저 학습
    all_texts = [s["text"] for s in all_samples]
    spm_model_path = os.path.join(MODEL_DIR, "spm_model")
    tokenizer = build_sentencepiece_tokenizer_for_texts(
        texts=all_texts,
        model_prefix=spm_model_path,
        vocab_size=spm_vocab_size,
        model_type=spm_model_type,
    )
    print(f"SentencePiece 모델 학습 완료: 어휘 사전 크기 {tokenizer.vocab_size}")

    pad_id = tokenizer.pad_token_id

    random.shuffle(all_samples)
    split_idx = int(len(all_samples) * train_ratio)
    train_samples = all_samples[:split_idx]
    val_samples = all_samples[split_idx:]

    def encode_samples(samples):
        input_ids_list = []
        mask_list = []
        labels_dict: dict[str, list[list[int]]] = {vt: [] for vt in VARIABLE_TYPES}

        for sample in samples:
            text = sample["text"]
            gt = sample["ground_truth"]
            input_ids, tokens, mask = encode_text(text, tokenizer, max_len=max_len)
            input_ids_list.append(input_ids.squeeze(0))
            mask_list.append(mask.squeeze(0))

            # 각 변수별 BIO 라벨 생성 (max_len 길이로 패딩)
            for var_type in VARIABLE_TYPES:
                labels = [TAG_TO_ID["O"]] * max_len
                gt_values = gt.get(var_type, [])
                for gt_val in gt_values:
                    gt_chars = list(gt_val.replace(" ", ""))
                    # 토큰 시퀀스에서 gt_chars와 일치하는 구간 찾기
                    # 서브워드 토크나이저이므로 서브워드 단위로 매칭 시도
                    found = False
                    # 원본 텍스트에서 gt_val의 위치를 찾아 해당 서브워드 범위를 결정
                    # 간단한 접근: 서브워드 시퀀스에서 gt_val을 구성하는 서브워드들을 찾음
                    gt_pieces = tokenizer._sp.encode(gt_val, out_type=str) if tokenizer._sp else [gt_val]
                    gt_ids = [tokenizer._sp.piece_to_id(p) for p in gt_pieces] if tokenizer._sp else []

                    if gt_ids and len(gt_ids) > 0:
                        input_id_list = input_ids.squeeze(0).tolist()
                        for i in range(len(input_id_list) - len(gt_ids) + 1):
                            if input_id_list[i:i + len(gt_ids)] == gt_ids:
                                if i + len(gt_ids) <= max_len:
                                    labels[i] = TAG_TO_ID["B"]
                                    for j in range(1, len(gt_ids)):
                                        if i + j < max_len:
                                            labels[i + j] = TAG_TO_ID["I"]
                                    found = True
                                    break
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
        tokenizer,
    )


def train_model(
    epochs: int = 20,
    batch_size: int = 16,
    lr: float = 1e-3,
    d_model: int = 128,
    n_heads: int = 4,
    n_layers: int = 2,
    d_ff: int = 512,
    max_len: int = 128,
    samples_per_original: int = 3,
    max_total: Optional[int] = None,
    model_type: str = "transformer",  # "transformer" 또는 "lightweight"
    spm_vocab_size: int = 1000,
    spm_model_type: str = "bpe",
) -> nn.Module:
    """경량 신경망 모델을 증강된 데이터로 학습한다.

    Args:
        model_type: "transformer" (기본, Attention is All You Need) 또는 "lightweight"
    """
    (
        train_input_ids, train_mask, train_labels,
        val_input_ids, val_mask, val_labels,
        tokenizer,
    ) = build_training_samples(
        samples_per_original=samples_per_original,
        max_total=max_total,
        max_len=max_len,
        spm_vocab_size=spm_vocab_size,
        spm_model_type=spm_model_type,
    )

    vocab_size = tokenizer.vocab_size
    pad_token_id = tokenizer.pad_token_id

    if model_type == "transformer":
        model = TransformerBindingModel(
            vocab_size=vocab_size,
            d_model=d_model,
            n_heads=n_heads,
            n_layers=n_layers,
            d_ff=d_ff,
            max_len=max_len,
            pad_token_id=pad_token_id,
        )
    else:
        model = LightweightBindingModel(
            vocab_size=vocab_size,
            d_model=d_model,
            pad_token_id=pad_token_id,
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
    model_path = os.path.join(MODEL_DIR, f"{model_type}_binding_spm.pt")
    torch.save({
        "model_state_dict": model.state_dict(),
        "tokenizer_model": os.path.join(MODEL_DIR, "spm_model.model"),
        "model_type": model_type,
        "d_model": d_model,
        "n_heads": n_heads if model_type == "transformer" else None,
        "n_layers": n_layers if model_type == "transformer" else None,
        "d_ff": d_ff if model_type == "transformer" else None,
        "pad_token_id": tokenizer.pad_token_id,
    }, model_path)
    print(f"\n모델 저장: {model_path}")

    return model, tokenizer


if __name__ == "__main__":
    print("=== Transformer 기반 신경망 바인딩 모델 학습 시작 (서브워드 토크나이저 적용) ===")
    print("아키텍처: Attention is All You Need (Transformer Encoder)")
    print("토크나이저: SentencePiece (BPE)")
    model, tokenizer = train_model(
        epochs=20,
        batch_size=16,
        lr=1e-3,
        d_model=128,
        n_heads=4,
        n_layers=2,
        d_ff=512,
        max_len=128,
        samples_per_original=3,
        max_total=None,
        model_type="transformer",
        spm_vocab_size=1000,
        spm_model_type="bpe",
    )
    print("=== 학습 완료 ===")
