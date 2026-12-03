"""
모델 구조 점진적 복잡화 모듈 (Model Complexity Scheduler)

현재 1 레이어, d_model=64에서 2-3 레이어, d_model=128로
점진적으로 모델 복잡도를 높여 학습 능력을 향상시킵니다.

CPU 환경에서도 실행 가능하도록 파라미터 수를 조절합니다.

단계:
- 단계 1: 1 레이어, d_model=64 (현재, 122K 파라미터)
- 단계 2: 2 레이어, d_model=96 (중간, 약 300K 파라미터)
- 단계 3: 3 레이어, d_model=128 (고급, 약 700K 파라미터)

실행 방법:
    python model_complexity_scheduler.py
"""

from __future__ import annotations

import math
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

_PIPELINE_ROOT = Path(__file__).resolve().parent.parent.parent
if str(_PIPELINE_ROOT) not in sys.path:
    sys.path.insert(0, str(_PIPELINE_ROOT))

import torch
import torch.nn as nn

from brain_engine.model_architecture_improvement import (
    build_improved_model,
    count_trainable_params,
    ImprovedCoreBrainModel,
    VARIABLE_TYPES,
    NUM_TAGS,
)


# ---------------------------------------------------------------------------
# 데이터 클래스
# ---------------------------------------------------------------------------


@dataclass
class ComplexityStage:
    """모델 복잡도 단계 정의."""
    stage_id: int
    n_layers: int
    d_model: int
    n_heads: int
    d_ff: int
    description: str
    max_params: int  # 예상 최대 파라미터 수


@dataclass
class ComplexityConfig:
    """점진적 복잡화 설정."""
    current_stage: int = 1
    stages: list[ComplexityStage] = field(default_factory=list)
    auto_advance: bool = True  # 손실 정체 시 자동으로 다음 단계로
    patience: int = 5  # 손실 개선 없는 에폭 수
    min_improvement: float = 0.01  # 최소 손실 개선량


# ---------------------------------------------------------------------------
# 복잡도 단계 정의
# ---------------------------------------------------------------------------


def create_default_stages() -> list[ComplexityStage]:
    """기본 복잡도 단계 리스트를 반환합니다."""
    return [
        ComplexityStage(
            stage_id=1,
            n_layers=1,
            d_model=64,
            n_heads=2,
            d_ff=256,
            description="기초 단계: 1 레이어, d_model=64 (경량, CPU 최적화)",
            max_params=150_000,
        ),
        ComplexityStage(
            stage_id=2,
            n_layers=2,
            d_model=96,
            n_heads=3,
            d_ff=384,
            description="중간 단계: 2 레이어, d_model=96 (표현력 향상)",
            max_params=400_000,
        ),
        ComplexityStage(
            stage_id=3,
            n_layers=3,
            d_model=128,
            n_heads=4,
            d_ff=512,
            description="고급 단계: 3 레이어, d_model=128 (최고 표현력)",
            max_params=800_000,
        ),
    ]


# ---------------------------------------------------------------------------
# 점진적 복잡화 스케줄러
# ---------------------------------------------------------------------------


class ComplexityScheduler:
    """
    모델 복잡도 점진적 상승 스케줄러.

    손실이 정체될 때 자동으로 다음 복잡도 단계로 승격하여
    학습 능력을 높입니다.
    """

    def __init__(self, config: Optional[ComplexityConfig] = None) -> None:
        self.config = config or ComplexityConfig()
        if not self.config.stages:
            self.config.stages = create_default_stages()

        self.current_stage = self.config.stages[self.config.current_stage - 1]
        self.stage_history: list[dict] = []
        self.loss_history: list[float] = []
        self.stagnation_count = 0

    def get_current_stage(self) -> ComplexityStage:
        """현재 복잡도 단계를 반환합니다."""
        return self.current_stage

    def can_advance(self) -> bool:
        """다음 단계로 승격 가능한지 확인합니다."""
        stage_idx = self.current_stage.stage_id - 1
        return stage_idx < len(self.config.stages) - 1

    def advance(self) -> Optional[ComplexityStage]:
        """
        다음 복잡도 단계로 승격합니다.

        Returns:
            승격된 단계, 또는 이미 마지막 단계면 None
        """
        if not self.can_advance():
            return None

        next_idx = self.current_stage.stage_id  # 0-based 인덱스
        self.current_stage = self.config.stages[next_idx]

        self.stage_history.append({
            "advanced_to": self.current_stage.stage_id,
            "description": self.current_stage.description,
            "stagnation_count": self.stagnation_count,
        })

        self.stagnation_count = 0
        return self.current_stage

    def record_loss(self, loss: float) -> bool:
        """
        손실을 기록하고 정체 여부를 판단합니다.

        Returns:
            자동 승격 수행 여부
        """
        self.loss_history.append(loss)

        if len(self.loss_history) < 2:
            return False

        improvement = self.loss_history[-2] - self.loss_history[-1]

        if improvement < self.config.min_improvement:
            self.stagnation_count += 1
        else:
            self.stagnation_count = 0

        # 자동 승격 조건: 정체 횟수가 patience를 초과하고 다음 단계가 있음
        if (
            self.config.auto_advance
            and self.stagnation_count >= self.config.patience
            and self.can_advance()
        ):
            return True

        return False

    def get_status(self) -> dict:
        """현재 상태를 반환합니다."""
        return {
            "current_stage": self.current_stage.stage_id,
            "description": self.current_stage.description,
            "n_layers": self.current_stage.n_layers,
            "d_model": self.current_stage.d_model,
            "n_heads": self.current_stage.n_heads,
            "d_ff": self.current_stage.d_ff,
            "max_params": self.current_stage.max_params,
            "stagnation_count": self.stagnation_count,
            "total_stages": len(self.config.stages),
            "stage_history": self.stage_history,
        }


# ---------------------------------------------------------------------------
# 모델 빌더 (단계별)
# ---------------------------------------------------------------------------


def build_model_for_stage(
    stage: ComplexityStage,
    vocab_size: int,
    pad_token_id: int = 0,
    device: str = "cpu",
) -> ImprovedCoreBrainModel:
    """
    지정된 복잡도 단계에 맞는 모델을 생성합니다.

    Args:
        stage: 복잡도 단계
        vocab_size: 어휘 크기
        pad_token_id: 패딩 토큰 ID
        device: 연산 장치

    Returns:
        생성된 모델
    """
    model = build_improved_model(
        vocab_size=vocab_size,
        d_model=stage.d_model,
        n_heads=stage.n_heads,
        n_layers=stage.n_layers,
        d_ff=stage.d_ff,
        pad_token_id=pad_token_id,
    ).to(device)

    return model


def transfer_weights(
    source_model: ImprovedCoreBrainModel,
    target_model: ImprovedCoreBrainModel,
) -> dict:
    """
    소스 모델의 가중치를 타겟 모델로 전이 학습합니다.

    같은 구조의 레이어만 가중치를 복사하고,
    새로 추가된 레이어는 초기화된 상태로 유지합니다.

    Returns:
        전이된 레이어 리스트
    """
    transferred_layers = []
    source_dict = source_model.state_dict()
    target_dict = target_model.state_dict()

    for name, param in source_dict.items():
        if name in target_dict:
            if param.shape == target_dict[name].shape:
                target_dict[name].copy_(param)
                transferred_layers.append(name)
            else:
                # 크기가 다른 경우 부분 복사 (가능한 범위만)
                min_shape = tuple(
                    min(s, t) for s, t in zip(param.shape, target_dict[name].shape)
                )
                slices = tuple(slice(0, m) for m in min_shape)
                target_dict[name][slices].copy_(param[slices])
                transferred_layers.append(f"{name}(부분)")

    target_model.load_state_dict(target_dict)
    return transferred_layers


# ---------------------------------------------------------------------------
# 점진적 복잡화 학습기
# ---------------------------------------------------------------------------


class ProgressiveComplexityTrainer:
    """
    복잡도 점진적 상승 학습기.

    단계별로 모델 복잡도를 높이며 학습을 수행합니다.
    """

    def __init__(
        self,
        vocab_size: int,
        device: str = "cpu",
        scheduler: Optional[ComplexityScheduler] = None,
    ) -> None:
        self.vocab_size = vocab_size
        self.device = torch.device(device)
        self.scheduler = scheduler or ComplexityScheduler()

        # 현재 단계 모델 생성
        self.model = build_model_for_stage(
            self.scheduler.current_stage,
            vocab_size=vocab_size,
            device=device,
        )

        self.total_params = count_trainable_params(self.model)
        self.stage_training_history: list[dict] = []

    def train_stage(
        self,
        train_input_ids: torch.Tensor,
        train_targets: dict,
        val_input_ids: torch.Tensor,
        val_targets: dict,
        epochs: int = 10,
        batch_size: int = 16,
        learning_rate: float = 1e-3,
    ) -> dict:
        """
        현재 단계에서 모델을 학습합니다.

        Returns:
            단계별 학습 결과
        """
        import torch.optim as optim
        from torch.utils.data import TensorDataset
        from brain_engine.curriculum_learning import compute_variable_loss

        stage = self.scheduler.current_stage
        print(f"\n{'=' * 60}")
        print(f"복잡도 단계 {stage.stage_id}: {stage.description}")
        print(f"{'=' * 60}")
        print(f"파라미터: {self.total_params:,}개")
        print(f"구조: {stage.n_layers} 레이어, d_model={stage.d_model}, "
              f"n_heads={stage.n_heads}, d_ff={stage.d_ff}")

        optimizer = optim.Adam(self.model.parameters(), lr=learning_rate)
        stage_losses = []

        for epoch in range(epochs):
            self.model.train()
            num_items = train_input_ids.size(0)
            num_batches = (num_items + batch_size - 1) // batch_size
            indices = torch.randperm(num_items)
            total_loss = 0.0

            for b in range(num_batches):
                batch_indices = indices[b * batch_size:(b + 1) * batch_size]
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
                    bio_class_weights=[1.0, 20.0, 20.0],
                )

                loss.backward()
                optimizer.step()
                total_loss += loss.item()

            avg_loss = total_loss / num_batches if num_batches > 0 else 0.0
            stage_losses.append(avg_loss)

            # 검증 손실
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
                        bio_class_weights=[1.0, 20.0, 20.0],
                    )
                else:
                    val_loss = avg_loss

            print(f"  Epoch {epoch + 1:3d}/{epochs}: "
                  f"Train={avg_loss:.4f}, Val={val_loss:.4f}")

            # 자동 승격 판단
            if self.scheduler.record_loss(val_loss):
                print(f"  ⚠️ 손실 정체 감지 → 다음 단계로 승격!")
                break

        stage_result = {
            "stage_id": stage.stage_id,
            "epochs_run": len(stage_losses),
            "losses": stage_losses,
            "final_loss": stage_losses[-1] if stage_losses else 0.0,
            "params": self.total_params,
        }
        self.stage_training_history.append(stage_result)

        return stage_result

    def advance_to_next_stage(self) -> bool:
        """
        다음 복잡도 단계로 승격하고 모델을 재구성합니다.
        기존 가중치는 전이 학습합니다.

        Returns:
            승격 성공 여부
        """
        next_stage = self.scheduler.advance()
        if next_stage is None:
            print("⚠️ 이미 마지막 복잡도 단계입니다.")
            return False

        print(f"\n{'=' * 60}")
        print(f"단계 승격: {self.scheduler.current_stage.stage_id - 1} → {next_stage.stage_id}")
        print(f"{'=' * 60}")
        print(f"기존 모델 파라미터: {self.total_params:,}개")

        # 새 모델 생성
        new_model = build_model_for_stage(
            next_stage,
            vocab_size=self.vocab_size,
            device=str(self.device),
        )

        # 가중치 전이
        transferred = transfer_weights(self.model, new_model)
        self.model = new_model
        self.total_params = count_trainable_params(self.model)

        print(f"전이된 레이어: {len(transferred)}개")
        print(f"새 모델 파라미터: {self.total_params:,}개")
        print(f"파라미터 증가: {self.total_params - (self.total_params - (self.total_params - count_trainable_params(new_model))):,}개")

        return True

    def get_full_status(self) -> dict:
        """전체 상태를 반환합니다."""
        return {
            "scheduler": self.scheduler.get_status(),
            "total_params": self.total_params,
            "stage_history": self.stage_training_history,
        }


# ---------------------------------------------------------------------------
# 메인 테스트
# ---------------------------------------------------------------------------


def main():
    print("=" * 70)
    print("모델 구조 점진적 복잡화 모듈 테스트")
    print("=" * 70)

    # 스케줄러 생성
    scheduler = ComplexityScheduler()
    print(f"초기 단계: {scheduler.get_current_stage().description}")

    # 단계별 모델 생성 테스트
    for stage in create_default_stages():
        model = build_model_for_stage(stage, vocab_size=1000)
        params = count_trainable_params(model)
        print(f"\n단계 {stage.stage_id}: {stage.description}")
        print(f"  파라미터: {params:,}개")
        print(f"  구조: {stage.n_layers}L, d_model={stage.d_model}, "
              f"n_heads={stage.n_heads}, d_ff={stage.d_ff}")

    # 더미 입력으로 순전파 테스트
    print("\n--- 순전파 테스트 (단계 3) ---")
    stage3 = create_default_stages()[2]
    model3 = build_model_for_stage(stage3, vocab_size=1000)
    dummy_input = torch.randint(0, 1000, (2, 32))
    dummy_mask = torch.ones(2, 32, dtype=torch.long)
    with torch.no_grad():
        output = model3(dummy_input, dummy_mask)
    print(f"출력 변수 수: {len(output['variable_outputs'])}")
    print(f"순전파 성공!")

    print("\n✅ 모델 구조 점진적 복잡화 모듈 테스트 완료!")


if __name__ == "__main__":
    main()
