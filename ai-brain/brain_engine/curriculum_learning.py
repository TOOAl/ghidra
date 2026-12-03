"""
점진적 학습(Curriculum Learning) 연구 모듈

CPU 환경에서도 실행 가능한 점진적 학습 프레임워크입니다.
데이터를 난이도별로 나누어 단계별로 학습함으로써,
작은 모델로도 높은 성능을 달성할 수 있는지 연구합니다.

실행 방법:
    python curriculum_learning.py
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
    TAG_TO_ID,
    ID_TO_TAG,
)

# ---------------------------------------------------------------------------
# 설정
# ---------------------------------------------------------------------------


@dataclass
class CurriculumConfig:
    """점진적 학습 설정."""

    # 모델 크기 (CPU 환경에 최적화)
    vocab_size: int = 1000
    d_model: int = 64       # 128 → 64 (반으로 축소)
    n_heads: int = 2        # 4 → 2
    n_layers: int = 1       # 2 → 1
    d_ff: int = 256         # 512 → 256
    max_len: int = 64       # 512 → 64
    dropout: float = 0.1
    pad_token_id: int = 0

    # 학습 하이퍼파라미터
    batch_size: int = 8
    learning_rate: float = 1e-3
    epochs_per_level: int = 3  # 각 난이도별 학습 에폭 수
    weight_decay: float = 0.01

    # 데이터
    verified_file: str = "verified_output.jsonl"
    output_dir: str = "ai-brain/models/curriculum_learning"

    # 난이도별 샘플 수 (CPU 환경에 맞게 소규모)
    max_samples_per_level: int = 20

    # 난이도 정의
    difficulty_levels: tuple[str, ...] = ("level_1", "level_2", "level_3")


# ---------------------------------------------------------------------------
# 데이터셋
# ---------------------------------------------------------------------------


class CurriculumDataset(Dataset):
    """
    난이도별로 데이터를 분리하여 제공하는 데이터셋.
    실제 BIO 태그 시퀀스를 생성하여 모델 학습에 사용합니다.
    """

    def __init__(
        self,
        items: list[dict],
        max_len: int = 64,
        difficulty_filter: Optional[str] = None,
        vocab_size: int = 1000,
    ) -> None:
        self.items = items
        self.max_len = max_len
        self.difficulty_filter = difficulty_filter
        self.vocab_size = vocab_size

        # 난이도별로 필터링
        if difficulty_filter:
            self.items = [
                item for item in items
                if item.get("difficulty_level", "level_1") == difficulty_filter
            ]

    def __len__(self) -> int:
        return len(self.items)

    def __getitem__(self, idx: int) -> dict:
        item = self.items[idx]
        text = item.get("text", "")

        # --- 1. 토큰 ID 생성 (문자 기반, CPU 환경 최적화) ---
        token_ids = [ord(c) % self.vocab_size for c in text[: self.max_len]]
        # 패딩
        while len(token_ids) < self.max_len:
            token_ids.append(0)

        input_ids = torch.tensor(token_ids, dtype=torch.long)
        attention_mask = torch.tensor(
            [1 if t != 0 else 0 for t in token_ids], dtype=torch.long
        )

        # --- 2. 변수별 BIO 태그 라벨 생성 ---
        # BIO 태그: 0=O(Outside), 1=B(begin), 2=I(inside)
        variable_labels: dict[str, torch.Tensor] = {}
        bio_labels_all: dict[str, torch.Tensor] = {}
        exist_labels: dict[str, torch.Tensor] = {}

        variables = item.get("variables", {})

        for vt in VARIABLE_TYPES:
            va = variables.get(vt, {})
            va_type = va.get("type", "not_mentioned")
            va_value = va.get("value")
            va_start = va.get("start")
            va_end = va.get("end")

            # 존재 여부 라벨 (0=not_mentioned, 1=extractive, 2=abstractive)
            if va_type == "not_mentioned" or va_value is None:
                exist_label = 0
            elif va_type == "extractive":
                exist_label = 1
            else:
                exist_label = 2
            exist_labels[vt] = torch.tensor(exist_label, dtype=torch.long)

            # BIO 태그 시퀀스 생성
            bio_tags = torch.zeros(self.max_len, dtype=torch.long)

            if va_value and va_start is not None and va_end is not None:
                # 변수 값이 있는 토큰 위치에 B/I 태그 할당
                for pos in range(va_start, min(va_end, self.max_len)):
                    if pos == va_start:
                        bio_tags[pos] = 1  # B(begin)
                    else:
                        bio_tags[pos] = 2  # I(inside)

            bio_labels_all[vt] = bio_tags

            # 변수별 전체 라벨 (존재 여부 + BIO)
            variable_labels[vt] = {
                "exist": exist_labels[vt],
                "bio": bio_tags,
            }

        return {
            "input_ids": input_ids,
            "attention_mask": attention_mask,
            "variable_labels": variable_labels,
            "bio_labels": bio_labels_all,
            "exist_labels": exist_labels,
            "text": text,
        }


def load_verified_dataset(filepath: str) -> list[dict]:
    """검증된 데이터셋을 로드한다 (NLI 검증 결과 형식 지원)."""
    items = []
    with open(filepath, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                data = json.loads(line)
                # NLI 검증 결과 형식 (premise → text)
                item = {
                    "item_id": data.get("item_id", ""),
                    "text": data.get("premise", data.get("text", "")),
                    "language": data.get("language", "ko"),
                    "is_entailed": data.get("is_entailed", True),
                    # 문장 길이에 기반한 난이도 자동 할당
                    "difficulty_level": _assign_difficulty(data.get("premise", data.get("text", ""))),
                    # 변수 라벨 (간접 추론)
                    "variables": _infer_variables(data.get("premise", data.get("text", "")), data.get("language", "ko")),
                }
                items.append(item)
    return items


def _assign_difficulty(text: str) -> str:
    """문장 길이에 기반한 난이도 자동 할당."""
    length = len(text)
    if length <= 20:
        return "level_1"
    elif length <= 40:
        return "level_2"
    else:
        return "level_3"


def _infer_variables(text: str, language: str) -> dict:
    """
    간단한 키워드 기반으로 변수를 추론한다 (더미 데이터 생성용).
    실제로는 주석 가이드라인에 따라 수동 주석이 필요함.
    """
    variables = {}
    for vt in VARIABLE_TYPES:
        variables[vt] = {
            "value": None,
            "type": "not_mentioned",
            "confidence": None,
        }

    # 간단한 키워드 매칭 (예시)
    time_keywords = {
        "ko": ["어제", "오늘", "내일", "지난주", "토요일", "일요일", "월요일", "화요일", "수요일", "목요일", "금요일", "2024", "2025"],
        "en": ["yesterday", "today", "tomorrow", "last week", "monday", "tuesday", "wednesday", "thursday", "friday", "saturday", "sunday"],
        "zh": ["昨天", "今天", "明天", "上周", "星期六", "星期日", "星期一", "星期二", "星期三", "星期四", "星期五"],
        "ja": ["昨日", "今日", "明日", "先週", "土曜日", "日曜日", "月曜日", "火曜日", "수요일", "목요일", "금요일"],
        "ru": ["вчера", "сегодня", "завтра", "на прошлой неделе", "в субботу", "в воскресенье"],
    }

    place_keywords = {
        "ko": ["학교", "시장", "공원", "도서관", "부산", "도쿄", "사무실"],
        "en": ["school", "market", "park", "library", "busan", "tokyo", "office"],
        "zh": ["学校", "市场", "公园", "图书馆", "釜山", "东京", "办公室"],
        "ja": ["学校", "市場", "公園", "図書館", "釜山", "東京", "オフィス"],
        "ru": ["школа", "рынок", "парк", "библиотека", "пусан", "токио", "офис"],
    }

    agent_keywords = {
        "ko": ["지민", "소방관", "엄마", "아빠", "제인", "제인 스미스", "소방관"],
        "en": ["jimin", "firefighter", "mother", "father", "jane", "jane smith", "john"],
        "zh": ["小明", "消防员", "妈妈", "爸爸", "简", "简·史密스", "존"],
        "ja": ["ジミン", "消防士", "お母さん", "お父さん", "ジェーン", "ジェーン·スミス"],
        "ru": ["мишаня", "пожарный", "мама", "папа", "джейн", "джейн смит", "джон"],
    }

    lang_kw_time = time_keywords.get(language, [])
    lang_kw_place = place_keywords.get(language, [])
    lang_kw_agent = agent_keywords.get(language, [])

    text_lower = text.lower()

    for kw in lang_kw_time:
        if kw.lower() in text_lower:
            variables["시간"] = {"value": kw, "type": "extractive", "confidence": "HIGH"}
            break

    for kw in lang_kw_place:
        if kw.lower() in text_lower:
            variables["장소"] = {"value": kw, "type": "extractive", "confidence": "HIGH"}
            break

    for kw in lang_kw_agent:
        if kw.lower() in text_lower:
            variables["행위자"] = {"value": kw, "type": "extractive", "confidence": "HIGH"}
            break

    return variables


def split_by_difficulty(
    items: list[dict],
) -> dict[str, list[dict]]:
    """난이도별로 데이터를 분리한다."""
    split: dict[str, list[dict]] = {
        "level_1": [],
        "level_2": [],
        "level_3": [],
    }

    for item in items:
        level = item.get("difficulty_level", "level_1")
        if level in split:
            split[level].append(item)
        else:
            split["level_1"].append(item)  # 기본값은 level_1

    return split


# ---------------------------------------------------------------------------
# 손실 함수
# ---------------------------------------------------------------------------


def compute_variable_loss(
    output_logits: dict[str, torch.Tensor],
    targets: dict[str, dict[str, torch.Tensor]],
    device: str,
    bio_class_weights: Optional[list[float]] = None,
) -> tuple[torch.Tensor, dict[str, float]]:
    """
    변수별 BIO 태그 손실과 존재 여부 손실을 계산한다.

    Args:
        output_logits: 모델 출력 (variable_logits: {변수명: (batch, seq_len, 3)})
        targets: 정답 라벨 ({변수명: {"exist": tensor, "bio": tensor}})
        device: 연산 장치
        bio_class_weights: BIO 태그 클래스 가중치 [O, B, I] (기본값: [1.0, 5.0, 5.0])

    Returns:
        (총 손실, 손실 구성요소 딕셔너리)
    """
    if bio_class_weights is None:
        bio_class_weights = [1.0, 5.0, 5.0]  # O, B, I - 클래스 불균형 보정

    weight_tensor = torch.tensor(bio_class_weights, device=device)
    criterion_bio = nn.CrossEntropyLoss(ignore_index=-100, weight=weight_tensor)
    criterion_exist = nn.CrossEntropyLoss()

    total_loss = torch.tensor(0.0, device=device)
    components: dict[str, float] = {}

    for vt in VARIABLE_TYPES:
        if vt not in output_logits or vt not in targets:
            continue

        # 1. BIO 태그 손실 (토큰 수준 분류)
        bio_logits = output_logits[vt]  # (batch, seq_len, 3)
        bio_targets = targets[vt]["bio"].to(device)  # (batch, seq_len)

        loss_bio = criterion_bio(
            bio_logits.view(-1, bio_logits.size(-1)),
            bio_targets.view(-1),
        )
        components[f"{vt}_bio"] = loss_bio.item()

        # 2. 존재 여부 손실 (문장 수준 분류)
        exist_targets = targets[vt]["exist"].to(device)  # (batch,)
        # 존재 여부를 BIO 태그에서 유추: B 또는 I 태그가 하나라도 있으면 존재
        exist_from_bio = (bio_targets > 0).any(dim=1).long()  # (batch,)
        loss_exist = criterion_exist(
            torch.stack([1 - exist_from_bio.float(), exist_from_bio.float()], dim=1),
            exist_targets,
        )
        components[f"{vt}_exist"] = loss_exist.item()

        total_loss = total_loss + loss_bio + loss_exist

    return total_loss, components


# ---------------------------------------------------------------------------
# 학습기
# ---------------------------------------------------------------------------


class CurriculumTrainer:
    """
    점진적 학습을 수행하는 학습기.
    난이도별로 단계별 학습을 진행합니다.
    """

    def __init__(
        self,
        model: CoreBrainModel,
        config: CurriculumConfig,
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

        self.output_dir = Path(config.output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)

        self.global_step = 0
        self.history: list[dict] = []

    def train_level(
        self,
        level: str,
        train_loader: DataLoader,
        epoch: int,
    ) -> dict[str, float]:
        """특정 난이도에서 한 에폭 학습."""
        self.model.train()
        total_loss = 0.0
        num_batches = 0

        for batch in train_loader:
            self.optimizer.zero_grad()

            input_ids = batch["input_ids"].to(self.device)
            attention_mask = batch["attention_mask"].to(self.device)

            # 순전파 - 실제 모델 출력 사용
            output = self.model(
                input_ids=input_ids,
                attention_mask=attention_mask,
            )

            # 실제 손실 계산 (모델 출력의 variable_logits 사용)
            loss, components = compute_variable_loss(
                output.variable_logits,
                batch["variable_labels"],
                self.device,
            )

            # 역전파
            loss.backward()
            torch.nn.utils.clip_grad_norm_(self.model.parameters(), 1.0)
            self.optimizer.step()

            total_loss += loss.item()
            num_batches += 1
            self.global_step += 1

        avg_loss = total_loss / max(num_batches, 1)

        return {
            "level": level,
            "epoch": epoch,
            "loss": avg_loss,
            **components,
        }

    def evaluate_level(
        self,
        level: str,
        val_loader: DataLoader,
    ) -> dict[str, float]:
        """특정 난이도에서 평가."""
        self.model.eval()
        total_loss = 0.0
        num_batches = 0

        with torch.no_grad():
            for batch in val_loader:
                input_ids = batch["input_ids"].to(self.device)
                attention_mask = batch["attention_mask"].to(self.device)

                output = self.model(
                    input_ids=input_ids,
                    attention_mask=attention_mask,
                )

                loss, _ = compute_variable_loss(
                    output.variable_logits,
                    batch["variable_labels"],
                    self.device,
                )
                total_loss += loss.item()
                num_batches += 1

        avg_loss = total_loss / max(num_batches, 1)

        return {
            "level": level,
            "eval_loss": avg_loss,
        }

    def save_checkpoint(
        self,
        level: str,
        epoch: int,
        loss: float,
    ) -> str:
        """체크포인트 저장."""
        checkpoint = {
            "level": level,
            "epoch": epoch,
            "model_state_dict": self.model.state_dict(),
            "optimizer_state_dict": self.optimizer.state_dict(),
            "loss": loss,
            "global_step": self.global_step,
            "config": self.config.__dict__,
        }

        checkpoint_path = (
            self.output_dir
            / f"checkpoint_{level}_epoch{epoch}_loss{loss:.4f}.pt"
        )
        torch.save(checkpoint, str(checkpoint_path))

        return str(checkpoint_path)

    def train_curriculum(
        self,
        difficulty_split: dict[str, list[dict]],
    ) -> None:
        """점진적 학습 메인 루프."""
        print("=" * 60)
        print("점진적 학습(Curriculum Learning) 시작")
        print("=" * 60)
        print(f"장치: {self.device}")
        print(f"모델 크기: d_model={self.config.d_model}, "
              f"n_layers={self.config.n_layers}, n_heads={self.config.n_heads}")
        print(f"파라미터 수: {sum(p.numel() for p in self.model.parameters()):,}")
        print("=" * 60)

        for level in self.config.difficulty_levels:
            level_items = difficulty_split.get(level, [])
            if not level_items:
                print(f"\n[난이도 {level}] 데이터 없음, 건너뜀")
                continue

            print(f"\n{'='*40}")
            print(f"난이도 {level} 학습 시작 ({len(level_items)}개 샘플)")
            print(f"{'='*40}")

            # 데이터셋 및 로더 생성
            dataset = CurriculumDataset(
                level_items,
                max_len=self.config.max_len,
                difficulty_filter=level,
                vocab_size=self.config.vocab_size,
            )
            loader = DataLoader(
                dataset,
                batch_size=self.config.batch_size,
                shuffle=True,
            )

            # 해당 난이도별 학습
            for epoch in range(1, self.config.epochs_per_level + 1):
                metrics = self.train_level(level, loader, epoch)
                self.history.append(metrics)

                loss_str = f"손실={metrics['loss']:.4f}"
                comp_str = ", ".join(
                    f"{k}={v:.4f}" for k, v in metrics.items()
                    if k not in ("level", "epoch", "loss")
                )
                if comp_str:
                    loss_str += f" ({comp_str})"
                print(f"  에폭 {epoch}/{self.config.epochs_per_level}: {loss_str}")

            # 체크포인트 저장
            ckpt_path = self.save_checkpoint(
                level, self.config.epochs_per_level, metrics["loss"]
            )
            print(f"  체크포인트 저장: {ckpt_path}")

            # 중간 평가 (동일 난이도)
            eval_metrics = self.evaluate_level(level, loader)
            print(f"  평가 손실: {eval_metrics['eval_loss']:.4f}")

        # 최종 결과 저장
        self.save_history()
        print("\n" + "=" * 60)
        print("점진적 학습 완료!")
        print(f"최종 모델 저장: {self.output_dir}")
        print("=" * 60)

    def save_history(self) -> None:
        """학습 이력을 저장한다."""
        history_path = self.output_dir / "training_history.json"
        with open(history_path, "w", encoding="utf-8") as f:
            json.dump(self.history, f, ensure_ascii=False, indent=2)
        print(f"학습 이력 저장: {history_path}")


def create_model_from_config(
    config: CurriculumConfig,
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
    """메인 실행 함수."""
    config = CurriculumConfig(
        verified_file="verified_output.jsonl",
        output_dir="ai-brain/models/curriculum_learning",
    )

    # 검증된 데이터 로드
    if not os.path.exists(config.verified_file):
        print(f"오류: 검증된 데이터 파일을 찾을 수 없습니다: {config.verified_file}")
        print("먼저 NLI 검증을 실행하여 verified_output.jsonl을 생성하세요.")
        return

    items = load_verified_dataset(config.verified_file)
    print(f"로드된 데이터: {len(items)}개")

    # 난이도별 분리
    difficulty_split = split_by_difficulty(items)
    for level, level_items in difficulty_split.items():
        print(f"  {level}: {len(level_items)}개")

    # 모델 생성
    model = create_model_from_config(config)
    print(f"\n모델 생성: {sum(p.numel() for p in model.parameters()):,} 파라미터")

    # 학습기 생성 및 실행
    trainer = CurriculumTrainer(model, config)
    trainer.train_curriculum(difficulty_split)


if __name__ == "__main__":
    main()
