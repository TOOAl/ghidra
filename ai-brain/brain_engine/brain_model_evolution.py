"""
뇌 모델 진화 모듈 (Brain Model Evolution)

우리 두뇌 모델을 점진적으로 진화시켜 표현력을 높입니다.

진화 경로:
- v1.0: 1 레이어, d_model=64 (현재, 122K 파라미터)
- v2.0: 2 레이어, d_model=96 (표현력 2.7배, 336K 파라미터)
- v3.0: 3 레이어, d_model=128 (표현력 6.1배, 753K 파라미터)

각 단계에서 이전 모델의 가중치를 전이 학습하여 안정적으로 진화합니다.

실행 방법:
    python brain_model_evolution.py
"""

from __future__ import annotations

import json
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
from brain_engine.curriculum_learning import (
    CurriculumDataset,
    compute_variable_loss,
)
from brain_engine.model_complexity_scheduler import (
    ComplexityScheduler,
    ComplexityConfig,
    ComplexityStage,
    build_model_for_stage,
    transfer_weights,
)
from brain_engine.objective_evaluation import (
    ObjectiveEvaluator,
    create_evaluator,
)


# ---------------------------------------------------------------------------
# 데이터 클래스
# ---------------------------------------------------------------------------


@dataclass
class EvolutionConfig:
    """뇌 모델 진화 설정."""
    vocab_size: int = 1000
    device: str = "cpu"
    batch_size: int = 16
    learning_rate: float = 1e-3
    epochs_per_stage: int = 20
    patience: int = 5
    min_improvement: float = 0.01
    bio_class_weights: list = field(default_factory=lambda: [1.0, 20.0, 20.0])


@dataclass
class EvolutionStageResult:
    """단계별 진화 결과."""
    stage_id: int
    description: str
    epochs: int
    train_losses: list[float] = field(default_factory=list)
    val_losses: list[float] = field(default_factory=list)
    best_val_loss: float = float("inf")
    params: int = 0
    training_time: str = ""


@dataclass
class EvolutionResult:
    """전체 진화 결과."""
    stages: list[EvolutionStageResult] = field(default_factory=list)
    final_stage_id: int = 0
    total_epochs: int = 0
    total_training_time: str = ""
    best_overall_loss: float = float("inf")
    created_at: str = field(default_factory=lambda: datetime.now().isoformat())


# ---------------------------------------------------------------------------
# 데이터 로더 (고품질 주석 데이터)
# ---------------------------------------------------------------------------


def load_high_quality_items(
    data_dir: Path = Path("ai-brain/data/annotated"),
) -> list[dict]:
    """
    모든 언어의 고품질 주석 데이터를 로드합니다.
    """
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

    print(f"고품질 주석 데이터 로드: {len(all_items)}개 (중복 제거 후)")
    return all_items


def items_to_tensors(
    items: list[dict],
    max_len: int = 64,
    vocab_size: int = 1000,
) -> tuple[torch.Tensor, dict]:
    """
    주석 데이터를 텐서로 변환합니다.

    Returns:
        input_ids: [num_items, max_len]
        targets: {변수인덱스: {'exist': tensor, 'bio': tensor}}
    """
    num_vars = len(VARIABLE_TYPES)
    input_ids_list = []
    targets = {i: {'exist': [], 'bio': []} for i in range(num_vars)}

    # 언어별 변수 이름 매핑
    LANG_VAR_NAMES = {
        "ko": ("시간", "장소", "행위자", "목적", "수단", "조건", "결과"),
        "en": ("time", "place", "actor", "purpose", "means", "condition", "result"),
        "zh": ("时间", "地点", "행위자", "目的", "手段", "조건", "결과"),
        "ja": ("時間", "場所", "행동자", "目的", "手段", "조건", "결과"),
        "ru": ("время", "место", "актер", "цель", "средство", "условие", "결과"),
    }

    for item in items:
        text = item["text"]

        # 문자 수준 토크나이징
        char_to_idx = {chr(i): i + 2 for i in range(256)}
        char_to_idx["<PAD>"] = 0
        char_to_idx["<UNK>"] = 1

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
# 뇌 모델 진화기
# ---------------------------------------------------------------------------


class BrainModelEvolver:
    """
    우리 두뇌 모델을 점진적으로 진화시키는 클래스.

    단계별로 모델 복잡도를 높이며 학습을 수행하고,
    이전 단계의 가중치를 전이 학습합니다.
    """

    def __init__(
        self,
        config: Optional[EvolutionConfig] = None,
    ) -> None:
        self.config = config or EvolutionConfig()
        self.device = torch.device(self.config.device)

        # 복잡도 스케줄러
        scheduler_config = ComplexityConfig(
            current_stage=1,
            auto_advance=False,  # 수동으로 단계 제어
            patience=self.config.patience,
            min_improvement=self.config.min_improvement,
        )
        self.scheduler = ComplexityScheduler(config=scheduler_config)

        # 현재 단계 모델 생성
        self.model = build_model_for_stage(
            self.scheduler.current_stage,
            vocab_size=self.config.vocab_size,
            pad_token_id=0,
            device=self.config.device,
        )

        self.total_params = count_trainable_params(self.model)
        self.stage_results: list[EvolutionStageResult] = []

        print(f"초기 모델 생성: {self.total_params:,} 파라미터")
        print(f"초기 단계: {self.scheduler.current_stage.description}")

    def train_stage(
        self,
        train_input_ids: torch.Tensor,
        train_targets: dict,
        val_input_ids: torch.Tensor,
        val_targets: dict,
    ) -> EvolutionStageResult:
        """
        현재 단계에서 모델을 학습합니다.
        """
        stage = self.scheduler.current_stage
        result = EvolutionStageResult(
            stage_id=stage.stage_id,
            description=stage.description,
            epochs=0,
            params=self.total_params,
        )

        optimizer = optim.AdamW(
            self.model.parameters(),
            lr=self.config.learning_rate,
        )

        print(f"\n{'=' * 70}")
        print(f"뇌 모델 진화 단계 {stage.stage_id}: {stage.description}")
        print(f"{'=' * 70}")
        print(f"파라미터: {self.total_params:,}개")
        print(f"구조: {stage.n_layers} 레이어, d_model={stage.d_model}, "
              f"n_heads={stage.n_heads}, d_ff={stage.d_ff}")

        start_time = time.time()
        best_val_loss = float("inf")
        stagnation_count = 0

        for epoch in range(self.config.epochs_per_stage):
            self.model.train()
            num_items = train_input_ids.size(0)
            num_batches = (num_items + self.config.batch_size - 1) // self.config.batch_size
            indices = torch.randperm(num_items)
            total_loss = 0.0

            for b in range(num_batches):
                batch_indices = indices[b * self.config.batch_size:(b + 1) * self.config.batch_size]
                input_ids_batch = train_input_ids[batch_indices].to(self.device)
                attention_mask = (input_ids_batch != 0).long()

                batch_targets = {}
                for vi in range(len(VARIABLE_TYPES)):
                    batch_targets[vi] = {
                        'exist': train_targets[vi]['exist'][batch_indices].to(self.device),
                        'bio': train_targets[vi]['bio'][batch_indices].to(self.device),
                    }

                optimizer.zero_grad()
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
                optimizer.step()
                total_loss += loss.item()

            avg_loss = total_loss / num_batches if num_batches > 0 else 0.0
            result.train_losses.append(avg_loss)

            # 검증
            self.model.eval()
            with torch.no_grad():
                if val_input_ids.size(0) > 0:
                    val_attention = (val_input_ids != 0).long()
                    val_batch = {}
                    for vi in range(len(VARIABLE_TYPES)):
                        val_batch[vi] = {
                            'exist': val_targets[vi]['exist'].to(self.device),
                            'bio': val_targets[vi]['bio'].to(self.device),
                        }
                    val_output = self.model(val_input_ids, val_attention)
                    val_logits = {}
                    for vt, vo in val_output["variable_outputs"].items():
                        val_logits[vt] = vo["logits"]
                    val_korean = {}
                    for vi in range(len(VARIABLE_TYPES)):
                        val_korean[VARIABLE_TYPES[vi]] = val_batch[vi]
                    val_loss, _ = compute_variable_loss(
                        output_logits=val_logits,
                        targets=val_korean,
                        device=str(self.device),
                        bio_class_weights=self.config.bio_class_weights,
                    )
                else:
                    val_loss = avg_loss

            result.val_losses.append(val_loss)

            if val_loss < best_val_loss:
                best_val_loss = val_loss
                stagnation_count = 0
            else:
                stagnation_count += 1

            result.total_epochs = epoch + 1
            result.epochs = epoch + 1

            if epoch % 5 == 0 or epoch == self.config.epochs_per_stage - 1:
                print(f"  Epoch {epoch + 1:3d}/{self.config.epochs_per_stage}: "
                      f"Train={avg_loss:.4f}, Val={val_loss:.4f}")

            # 조기 중단 (손실 정체)
            if stagnation_count >= self.config.patience:
                print(f"  ⚠️ 손실 정체 (epoch {epoch + 1})")
                break

        result.best_val_loss = best_val_loss
        result.training_time = f"{time.time() - start_time:.1f}초"

        self.stage_results.append(result)
        return result

    def evolve_to_next_stage(self) -> bool:
        """
        다음 복잡도 단계로 진화합니다.
        기존 모델의 가중치를 전이 학습합니다.
        """
        next_stage = self.scheduler.advance()
        if next_stage is None:
            print("⚠️ 이미 마지막 진화 단계입니다.")
            return False

        print(f"\n{'=' * 70}")
        print(f"뇌 모델 진화: 단계 {self.scheduler.current_stage.stage_id - 1} → {next_stage.stage_id}")
        print(f"{'=' * 70}")
        print(f"기존 파라미터: {self.total_params:,}개")
        prev_params = self.total_params

        # 새 모델 생성
        new_model = build_model_for_stage(
            next_stage,
            vocab_size=self.config.vocab_size,
            pad_token_id=0,
            device=self.config.device,
        )

        # 가중치 전이
        transferred = transfer_weights(self.model, new_model)
        self.model = new_model
        self.total_params = count_trainable_params(self.model)

        print(f"전이된 레이어: {len(transferred)}개")
        print(f"새 모델 파라미터: {self.total_params:,}개")
        print(f"파라미터 증가: {self.total_params - prev_params:,}개 ({self.total_params / max(1, prev_params):.1f}배)")

        return True

    def evolve_all_stages(
        self,
        train_input_ids: torch.Tensor,
        train_targets: dict,
        val_input_ids: torch.Tensor,
        val_targets: dict,
    ) -> EvolutionResult:
        """
        모든 복잡도 단계를 순차적으로 진화시킵니다.
        """
        result = EvolutionResult()

        while True:
            stage_result = self.train_stage(
                train_input_ids,
                train_targets,
                val_input_ids,
                val_targets,
            )
            result.stages.append(stage_result)
            result.total_epochs += stage_result.epochs

            if stage_result.best_val_loss < result.best_overall_loss:
                result.best_overall_loss = stage_result.best_val_loss

            # 다음 단계로 진화 시도
            if not self.evolve_to_next_stage():
                break

        result.final_stage_id = self.scheduler.current_stage.stage_id
        total_time = sum(
            float(s.training_time.replace("초", ""))
            for s in self.stage_results
            if s.training_time
        )
        result.total_training_time = f"{total_time:.1f}초"

        return result

    def save_model(self, file_path: Path) -> None:
        """현재 모델을 저장합니다."""
        file_path.parent.mkdir(parents=True, exist_ok=True)
        torch.save(self.model.state_dict(), str(file_path))
        print(f"모델 저장: {file_path}")

    def get_evolution_status(self) -> dict:
        """진화 상태를 반환합니다."""
        return {
            "current_stage": self.scheduler.get_status(),
            "total_params": self.total_params,
            "stage_results": [
                {
                    "stage_id": s.stage_id,
                    "description": s.description,
                    "epochs": s.epochs,
                    "best_val_loss": s.best_val_loss,
                    "params": s.params,
                    "training_time": s.training_time,
                }
                for s in self.stage_results
            ],
        }


# ---------------------------------------------------------------------------
# 메인 실행
# ---------------------------------------------------------------------------


def main():
    print("=" * 70)
    print("뇌 모델 진화 모듈 (Brain Model Evolution)")
    print("=" * 70)

    # 데이터 로드
    print("\n[1단계] 고품질 주석 데이터 로드")
    print("-" * 70)
    items = load_high_quality_items()

    if len(items) == 0:
        print("⚠️ 데이터가 없습니다. 파이프라인을 중단합니다.")
        return

    # 데이터 분할 (80% 학습, 20% 검증)
    split_idx = int(len(items) * 0.8)
    train_items = items[:split_idx]
    val_items = items[split_idx:]
    print(f"학습 데이터: {len(train_items)}개")
    print(f"검증 데이터: {len(val_items)}개")

    # 텐서 변환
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
    print(f"학습 입력 shape: {train_input_ids.shape}")
    print(f"검증 입력 shape: {val_input_ids.shape}")

    # 진화기 생성 및 실행
    print("\n[3단계] 뇌 모델 점진적 진화")
    print("-" * 70)

    config = EvolutionConfig(
        vocab_size=1000,
        device="cpu",
        batch_size=16,
        learning_rate=1e-3,
        epochs_per_stage=15,
        patience=5,
    )

    evolver = BrainModelEvolver(config=config)
    evolution_result = evolver.evolve_all_stages(
        train_input_ids,
        train_targets,
        val_input_ids,
        val_targets,
    )

    # 최종 모델 저장
    model_dir = Path("ai-brain/models/evolved")
    model_dir.mkdir(parents=True, exist_ok=True)
    model_path = model_dir / "evolved_brain_model.pt"
    evolver.save_model(model_path)

    # 결과 출력
    print("\n" + "=" * 70)
    print("뇌 모델 진화 완료!")
    print("=" * 70)
    print(f"최종 단계: {evolution_result.final_stage_id}")
    print(f"총 에폭: {evolution_result.total_epochs}")
    print(f"총 학습 시간: {evolution_result.total_training_time}")
    print(f"최고 검증 손실: {evolution_result.best_overall_loss:.4f}")
    print(f"최종 파라미터: {evolver.total_params:,}개")

    print("\n--- 단계별 결과 ---")
    for stage in evolution_result.stages:
        print(f"  단계 {stage.stage_id}: {stage.description}")
        print(f"    에폭: {stage.epochs}, 최종 검증 손실: {stage.best_val_loss:.4f}")
        print(f"    파라미터: {stage.params:,}개")

    print("\n✅ 뇌 모델 진화 모듈 테스트 완료!")


if __name__ == "__main__":
    main()
