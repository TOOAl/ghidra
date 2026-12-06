"""데이터 유틸리티 모듈.

stratified_split: 언어 계층화된 train/val 분할.
load_items_all: 다국어 주석 데이터 로드.
compute_hybrid_loss: 하이브리드 모델 손실 함수 (exist loss + BIO loss).
items_to_tensors_hybrid: 아이템을 텐서로 변환.
"""

from __future__ import annotations

import json
import random
from pathlib import Path
from typing import Optional

import torch
import torch.nn.functional as F

from brain_engine.label import BIOLabelGenerator
from brain_engine.subword_tokenizer import SubwordTokenizer

_PIPELINE_ROOT = Path(__file__).resolve().parent.parent


def stratified_split(
    items: list[dict], train_ratio: float = 0.8, seed: int = 42
) -> tuple[list[dict], list[dict]]:
    """언어별 계층화된 train/val 분할."""
    random.seed(seed)
    lang_groups: dict[str, list[dict]] = {}
    for item in items:
        lang = item.get("language", "ko")
        lang_groups.setdefault(lang, []).append(item)
    train_items = []
    val_items = []
    for lang, group in lang_groups.items():
        random.shuffle(group)
        n_train = int(len(group) * train_ratio)
        train_items.extend(group[:n_train])
        val_items.extend(group[n_train:])
    return train_items, val_items


def load_items_all(
    data_dir: Path = _PIPELINE_ROOT / "data" / "annotated",
    tokenizer: Optional[SubwordTokenizer] = None,
) -> tuple[list[dict], SubwordTokenizer]:
    """다국어 주석 데이터를 로드한다."""
    all_items = []
    seen_texts = set()
    for lang in ("ko", "en", "zh", "ja", "ru"):
        file_path = data_dir / f"{lang}_clean.jsonl"
        if not file_path.exists():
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
    print(f"고품질 주석 데이터 로드: {len(all_items)}개")
    if tokenizer is None:
        tokenizer_path = Path(_PIPELINE_ROOT) / "models" / "tokenizer" / "subword_tokenizer.json"
        if tokenizer_path.exists():
            tokenizer = SubwordTokenizer.load(tokenizer_path)
        else:
            texts = [item.get("text", "") for item in all_items]
            tokenizer = SubwordTokenizer(vocab_size=3000)
            tokenizer.train(texts)
            tokenizer.save(tokenizer_path)
    return all_items, tokenizer


def compute_hybrid_loss(
    output_logits: dict,
    targets: dict,
    device: str,
    focal_alpha: float = 0.25,
    focal_gamma: float = 2.0,
    exist_loss_weight: float = 1.0,
    bio_loss_weight: float = 0.5,
) -> torch.Tensor:
    """하이브리드 모델 손실 함수 (exist loss + BIO loss)."""
    total_loss = 0.0
    num_vars = len(output_logits["variable_outputs"])
    for vi in range(num_vars):
        var_name = list(output_logits["variable_outputs"].keys())[vi]
        target = targets[var_name]
        exist_logits = output_logits["exist_logits"][var_name]
        exist_target = target["exist"].to(device)
        exist_probs = torch.softmax(exist_logits, dim=-1)
        pt = exist_probs.gather(1, exist_target.unsqueeze(1)).squeeze(1)
        exist_loss = -((1 - pt) ** focal_gamma) * torch.log(pt + 1e-8)
        exist_loss = focal_alpha * exist_loss.mean()
        bio_logits = output_logits["variable_outputs"][var_name]
        bio_target = target["bio"].to(device)
        bio_loss = F.cross_entropy(
            bio_logits.transpose(1, 2), bio_target, ignore_index=-100
        )
        total_loss += exist_loss_weight * exist_loss + bio_loss_weight * bio_loss
    return total_loss / max(num_vars, 1)


def items_to_tensors_hybrid(
    items: list[dict],
    tokenizer: SubwordTokenizer,
    max_len: int = 128,
    var_names: Optional[list[str]] = None,
) -> tuple[torch.Tensor, dict, list[str], list[str], object]:
    """아이템 리스트를 모델 입력 텐서로 변환한다."""
    if var_names is None:
        var_names = ["시간", "장소", "행위자", "목적", "수단", "조건", "결과"]
    all_input_ids = []
    all_targets = {i: {"exist": [], "bio": []} for i in range(len(var_names))}
    all_texts = []
    all_langs = []
    bio_generator = BIOLabelGenerator(tokenizer, max_len=max_len)
    for item in items:
        text = item.get("text", "")
        lang = item.get("language", "ko")
        variables = item.get("variables", {})
        ids = tokenizer.encode(text, add_special=True)
        if len(ids) > max_len:
            ids = ids[:max_len]
        while len(ids) < max_len:
            ids.append(0)
        all_input_ids.append(ids)
        all_texts.append(text)
        all_langs.append(lang)
        for vi, vn in enumerate(var_names):
            va = variables.get(vn, {})
            value = va.get("value")
            gt_tag = 1 if value is not None else 0
            all_targets[vi]["exist"].append(gt_tag)
            bio = bio_generator.generate(text, value)
            all_targets[vi]["bio"].append(bio)
    input_ids_tensor = torch.tensor(all_input_ids, dtype=torch.long)
    targets_tensor = {}
    for vi in range(len(var_names)):
        targets_tensor[vi] = {
            "exist": torch.tensor(all_targets[vi]["exist"], dtype=torch.long),
            "bio": torch.tensor(all_targets[vi]["bio"], dtype=torch.long),
        }
    return input_ids_tensor, targets_tensor, all_texts, all_langs, bio_generator
