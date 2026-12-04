"""
학습률 스케줄러 모듈 (Learning Rate Scheduler)

우리 두뇌 모델 학습의 안정성과 수렴을 개선하기 위한 학습률 스케줄러들입니다.

지원 스케줄러:
1. CosineAnnealingLR - 코사인 주기 학습률 감소 (수렴 개선)
2. WarmupCosineAnnealing - 워밍업 후 코사인 감소 (Transformer 표준)
3. ReduceLROnPlateau - 검증 손실 정체 시 학습률 감소 (적응형)
4. StepLR - 고정 주기별 학습률 감소 (단순)
5. ExponentialLR - 지수적 학습률 감소 (점진적 감소)

실행 방법:
    python learning_rate_scheduler.py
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
import torch.optim as optim
from torch.optim.lr_scheduler import (
    CosineAnnealingLR,
    ReduceLROnPlateau,
    StepLR,
    ExponentialLR,
    _LRScheduler,
)


# ---------------------------------------------------------------------------
# 데이터 클래스
# ---------------------------------------------------------------------------


@dataclass
class LRSchedulerConfig:
    """학습률 스케줄러 설정."""
    scheduler_type: str = "cosine"  # cosine, warmup_cosine, plateau, step, exponential
    initial_lr: float = 1e-3
    min_lr: float = 1e-6
    max_lr: float = 1e-3
    warmup_epochs: int = 5
    total_epochs: int = 100
    step_size: int = 10
    gamma: float = 0.5
    patience: int = 5
    factor: float = 0.5
    threshold: float = 1e-4
    cooldown: int = 0
    verbose: bool = True


# ---------------------------------------------------------------------------
# Warmup + Cosine Annealing 스케줄러
# ---------------------------------------------------------------------------


class WarmupCosineAnnealingLR(_LRScheduler):
    """
    워밍업 + 코사인 어닐링 학습률 스케줄러.

    Transformer 모델 학습에서 표준적으로 사용되는 스케줄러입니다.
    초기에는 학습률을 서서히 증가시킨 후 (Warmup),
    코사인 함수로 감소시켜 수렴을 돕습니다.

    학습률 곡선:
        0 에폭:     warmup 시작 (min_lr 또는 0에서 시작)
        warmup 에폭: max_lr에 도달
        warmup~총 에폭: 코사인 곡선으로 min_lr까지 감소

    Args:
        optimizer: PyTorch 옵티마이저
        warmup_epochs: 워밍업 에폭 수
        total_epochs: 총 에폭 수
        max_lr: 최대 학습률
        min_lr: 최소 학습률
        last_epoch: 마지막 에폭 (재개 시 사용)
        verbose: 출력 여부
    """

    def __init__(
        self,
        optimizer: optim.Optimizer,
        warmup_epochs: int = 5,
        total_epochs: int = 100,
        max_lr: float = 1e-3,
        min_lr: float = 1e-6,
        last_epoch: int = -1,
        verbose: bool = True,
    ) -> None:
        self.warmup_epochs = warmup_epochs
        self.total_epochs = total_epochs
        self.max_lr = max_lr
        self.min_lr = min_lr
        self.verbose = verbose
        super().__init__(optimizer, last_epoch)

    def get_lr(self) -> list[float]:
        """현재 에폭의 학습률을 계산합니다."""
        if self.last_epoch < self.warmup_epochs:
            # Warmup: min_lr에서 max_lr까지 선형 증가
            progress = self.last_epoch / max(1, self.warmup_epochs)
            lr = self.min_lr + (self.max_lr - self.min_lr) * progress
        else:
            # Cosine Annealing: max_lr에서 min_lr까지 감소
            progress = (self.last_epoch - self.warmup_epochs) / max(
                1, self.total_epochs - self.warmup_epochs
            )
            progress = min(progress, 1.0)
            lr = self.min_lr + (self.max_lr - self.min_lr) * 0.5 * (
                1.0 + math.cos(math.pi * progress)
            )

        return [lr for _ in self.base_lrs]


# ---------------------------------------------------------------------------
# 스케줄러 팩토리
# ---------------------------------------------------------------------------


class LRSchedulerFactory:
    """
    학습률 스케줄러 생성 팩토리.

    설정값에 따라 적절한 스케줄러 인스턴스를 생성합니다.
    """

    @staticmethod
    def create_scheduler(
        optimizer: optim.Optimizer,
        config: LRSchedulerConfig,
    ) -> tuple[_LRScheduler, str]:
        """
        스케줄러를 생성합니다.

        Returns:
            (scheduler, scheduler_name)
        """
        scheduler_type = config.scheduler_type.lower()

        if scheduler_type == "cosine":
            scheduler = CosineAnnealingLR(
                optimizer,
                T_max=config.total_epochs,
                eta_min=config.min_lr,
            )
            name = "CosineAnnealingLR"

        elif scheduler_type == "warmup_cosine":
            scheduler = WarmupCosineAnnealingLR(
                optimizer,
                warmup_epochs=config.warmup_epochs,
                total_epochs=config.total_epochs,
                max_lr=config.max_lr,
                min_lr=config.min_lr,
                
            )
            name = "WarmupCosineAnnealingLR"

        elif scheduler_type == "plateau":
            scheduler = ReduceLROnPlateau(
                optimizer,
                mode="min",
                factor=config.factor,
                patience=config.patience,
                threshold=config.threshold,
                cooldown=config.cooldown,
                min_lr=config.min_lr,
                
            )
            name = "ReduceLROnPlateau"

        elif scheduler_type == "step":
            scheduler = StepLR(
                optimizer,
                step_size=config.step_size,
                gamma=config.gamma,
            )
            name = "StepLR"

        elif scheduler_type == "exponential":
            scheduler = ExponentialLR(
                optimizer,
                gamma=config.gamma,
            )
            name = "ExponentialLR"

        else:
            raise ValueError(
                f"지원하지 않는 스케줄러 타입: {scheduler_type}. "
                f"사용 가능: cosine, warmup_cosine, plateau, step, exponential"
            )

        if config.verbose:
            print(f"학습률 스케줄러 생성: {name}")
            print(f"  초기 학습률: {config.initial_lr}")
            print(f"  최소 학습률: {config.min_lr}")

        return scheduler, name


# ---------------------------------------------------------------------------
# 학습률 모니터
# ---------------------------------------------------------------------------


class LRSchedulerMonitor:
    """
    학습률 스케줄러 모니터.

    학습률 변화 추이를 기록하고 시각화 정보를 제공합니다.
    """

    def __init__(self) -> None:
        self.lr_history: list[float] = []
        self.epoch_history: list[int] = []
        self.loss_history: list[float] = []

    def record(
        self,
        epoch: int,
        lr: float,
        loss: Optional[float] = None,
    ) -> None:
        """학습률과 손실을 기록합니다."""
        self.lr_history.append(lr)
        self.epoch_history.append(epoch)
        if loss is not None:
            self.loss_history.append(loss)

    def get_lr_at_epoch(self, epoch: int) -> Optional[float]:
        """특정 에폭의 학습률을 반환합니다."""
        for e, lr in zip(self.epoch_history, self.lr_history):
            if e == epoch:
                return lr
        return None

    def get_summary(self) -> dict:
        """학습률 변경 요약을 반환합니다."""
        if not self.lr_history:
            return {}

        changes = []
        prev_lr = self.lr_history[0]
        for i, lr in enumerate(self.lr_history[1:], start=1):
            if abs(lr - prev_lr) > 1e-12:
                changes.append(
                    {
                        "epoch": self.epoch_history[i],
                        "lr_before": prev_lr,
                        "lr_after": lr,
                    }
                )
                prev_lr = lr

        return {
            "initial_lr": self.lr_history[0],
            "final_lr": self.lr_history[-1],
            "min_lr": min(self.lr_history),
            "max_lr": max(self.lr_history),
            "num_changes": len(changes),
            "changes": changes,
        }

    def print_summary(self) -> None:
        """학습률 변경 요약을 출력합니다."""
        summary = self.get_summary()
        if not summary:
            print("기록된 학습률이 없습니다.")
            return

        print("\n" + "=" * 60)
        print("학습률 스케줄러 요약")
        print("=" * 60)
        print(f"초기 학습률: {summary['initial_lr']:.2e}")
        print(f"최종 학습률: {summary['final_lr']:.2e}")
        print(f"최소 학습률: {summary['min_lr']:.2e}")
        print(f"최대 학습률: {summary['max_lr']:.2e}")
        print(f"학습률 변경 횟수: {summary['num_changes']}")

        if summary["changes"]:
            print("\n학습률 변경 이력:")
            for change in summary["changes"][:10]:  # 최대 10개만 출력
                print(
                    f"  에폭 {change['epoch']:3d}: "
                    f"{change['lr_before']:.2e} → {change['lr_after']:.2e}"
                )
            if len(summary["changes"]) > 10:
                print(f"  ... 및 {len(summary['changes']) - 10}개 더")
        print("=" * 60)


# ---------------------------------------------------------------------------
# 학습률 스케줄러 테스트
# ---------------------------------------------------------------------------


def test_all_schedulers():
    """모든 스케줄러를 테스트합니다."""
    print("=" * 70)
    print("학습률 스케줄러 테스트")
    print("=" * 70)

    # 간단한 모델과 옵티마이저 생성
    model = nn.Linear(10, 1)
    total_epochs = 50

    scheduler_configs = [
        LRSchedulerConfig(
            scheduler_type="cosine",
            initial_lr=1e-3,
            min_lr=1e-6,
            total_epochs=total_epochs,
        ),
        LRSchedulerConfig(
            scheduler_type="warmup_cosine",
            initial_lr=1e-3,
            max_lr=1e-3,
            min_lr=1e-6,
            warmup_epochs=5,
            total_epochs=total_epochs,
        ),
        LRSchedulerConfig(
            scheduler_type="plateau",
            initial_lr=1e-3,
            min_lr=1e-6,
            factor=0.5,
            patience=5,
            total_epochs=total_epochs,
        ),
        LRSchedulerConfig(
            scheduler_type="step",
            initial_lr=1e-3,
            min_lr=1e-6,
            step_size=10,
            gamma=0.5,
            total_epochs=total_epochs,
        ),
        LRSchedulerConfig(
            scheduler_type="exponential",
            initial_lr=1e-3,
            min_lr=1e-6,
            gamma=0.95,
            total_epochs=total_epochs,
        ),
    ]

    for config in scheduler_configs:
        print(f"\n{'=' * 70}")
        print(f"스케줄러: {config.scheduler_type}")
        print(f"{'=' * 70}")

        optimizer = optim.Adam(model.parameters(), lr=config.initial_lr)
        scheduler, name = LRSchedulerFactory.create_scheduler(optimizer, config)

        monitor = LRSchedulerMonitor()

        for epoch in range(total_epochs):
            # 더미 손실 (plateau 스케줄러용)
            dummy_loss = 10.0 * math.exp(-epoch / 15.0) + 0.1 * (
                epoch % 5
            )

            current_lr = optimizer.param_groups[0]["lr"]
            monitor.record(epoch, current_lr, dummy_loss)

            # 학습 스텝 (더미)
            optimizer.step()

            # 스케줄러 스텝
            if config.scheduler_type == "plateau":
                scheduler.step(dummy_loss)
            else:
                scheduler.step()

        monitor.print_summary()

    print("\n✅ 모든 학습률 스케줄러 테스트 완료!")


# ---------------------------------------------------------------------------
# 두뇌 모델 학습 통합 예시
# ---------------------------------------------------------------------------


def create_brain_training_scheduler(
    optimizer: optim.Optimizer,
    scheduler_type: str = "warmup_cosine",
    total_epochs: int = 100,
    warmup_epochs: int = 10,
    initial_lr: float = 1e-3,
    min_lr: float = 1e-6,
) -> tuple[_LRScheduler, str, LRSchedulerMonitor]:
    """
    두뇌 모델 학습용 학습률 스케줄러를 생성합니다.

    Args:
        optimizer: PyTorch 옵티마이저
        scheduler_type: 스케줄러 타입 (추천: warmup_cosine)
        total_epochs: 총 에폭 수
        warmup_epochs: 워밍업 에폭 수
        initial_lr: 초기 학습률
        min_lr: 최소 학습률

    Returns:
        (scheduler, scheduler_name, monitor)
    """
    config = LRSchedulerConfig(
        scheduler_type=scheduler_type,
        initial_lr=initial_lr,
        max_lr=initial_lr,
        min_lr=min_lr,
        warmup_epochs=warmup_epochs,
        total_epochs=total_epochs,
        verbose=True,
    )

    scheduler, name = LRSchedulerFactory.create_scheduler(optimizer, config)
    monitor = LRSchedulerMonitor()

    return scheduler, name, monitor


def train_with_scheduler(
    model: nn.Module,
    optimizer: optim.Optimizer,
    scheduler: _LRScheduler,
    monitor: LRSchedulerMonitor,
    train_input_ids,
    train_targets,
    val_input_ids,
    val_targets,
    epochs: int = 100,
    batch_size: int = 16,
    device: str = "cpu",
    scheduler_type: str = "cosine",
) -> dict:
    """
    학습률 스케줄러를 사용하여 두뇌 모델을 학습합니다.

    Args:
        model: 학습할 모델
        optimizer: 옵티마이저
        scheduler: 학습률 스케줄러
        monitor: 학습률 모니터
        train_input_ids: 학습 입력 텐서
        train_targets: 학습 타겟
        val_input_ids: 검증 입력 텐서
        val_targets: 검증 타겟
        epochs: 총 에폭
        batch_size: 배치 크기
        device: 학습 장치
        scheduler_type: 스케줄러 타입 (plateau인 경우 검증 손실 사용)

    Returns:
        학습 결과 딕셔너리
    """
    from brain_engine.curriculum_learning import compute_variable_loss
    from brain_engine.model_architecture_improvement import VARIABLE_TYPES

    device = torch.device(device)
    model = model.to(device)
    model.train()

    results = {
        "train_losses": [],
        "val_losses": [],
        "lrs": [],
        "best_val_loss": float("inf"),
        "best_epoch": 0,
    }

    start_time = __import__("time").time()

    for epoch in range(epochs):
        # 학습
        model.train()
        num_items = train_input_ids.size(0)
        num_batches = (num_items + batch_size - 1) // batch_size
        indices = torch.randperm(num_items)
        total_loss = 0.0

        for b in range(num_batches):
            batch_indices = indices[b * batch_size:(b + 1) * batch_size]
            input_ids_batch = train_input_ids[batch_indices].to(device)
            attention_mask = (input_ids_batch != 0).long()

            batch_targets = {}
            for vi in range(len(VARIABLE_TYPES)):
                batch_targets[vi] = {
                    'exist': train_targets[vi]['exist'][batch_indices].to(device),
                    'bio': train_targets[vi]['bio'][batch_indices].to(device),
                }

            optimizer.zero_grad()
            output = model(input_ids_batch, attention_mask)

            variable_logits = {}
            for vt, vo in output["variable_outputs"].items():
                variable_logits[vt] = vo["logits"]

            korean_targets = {}
            for vi in range(len(VARIABLE_TYPES)):
                korean_targets[VARIABLE_TYPES[vi]] = batch_targets[vi]

            loss, _ = compute_variable_loss(
                output_logits=variable_logits,
                targets=korean_targets,
                device=str(device),
                bio_class_weights=[1.0, 20.0, 20.0],
            )

            loss.backward()
            optimizer.step()
            total_loss += loss.item()

        avg_train_loss = total_loss / num_batches if num_batches > 0 else 0.0

        # 검증
        model.eval()
        with torch.no_grad():
            if val_input_ids.size(0) > 0:
                val_attention = (val_input_ids != 0).long()
                val_batch = {}
                for vi in range(len(VARIABLE_TYPES)):
                    val_batch[vi] = {
                        'exist': val_targets[vi]['exist'].to(device),
                        'bio': val_targets[vi]['bio'].to(device),
                    }
                val_output = model(val_input_ids, val_attention)
                val_logits = {}
                for vt, vo in val_output["variable_outputs"].items():
                    val_logits[vt] = vo["logits"]
                val_korean = {}
                for vi in range(len(VARIABLE_TYPES)):
                    val_korean[VARIABLE_TYPES[vi]] = val_batch[vi]
                val_loss, _ = compute_variable_loss(
                    output_logits=val_logits,
                    targets=val_korean,
                    device=str(device),
                    bio_class_weights=[1.0, 20.0, 20.0],
                )
            else:
                val_loss = avg_train_loss

        # 학습률 기록
        current_lr = optimizer.param_groups[0]["lr"]
        monitor.record(epoch, current_lr, val_loss)

        results["train_losses"].append(avg_train_loss)
        results["val_losses"].append(val_loss)
        results["lrs"].append(current_lr)

        if val_loss < results["best_val_loss"]:
            results["best_val_loss"] = val_loss
            results["best_epoch"] = epoch

        # 스케줄러 스텝
        if scheduler_type == "plateau":
            scheduler.step(val_loss)
        else:
            scheduler.step()

        if epoch % 10 == 0 or epoch == epochs - 1:
            print(
                f"  Epoch {epoch + 1:3d}/{epochs}: "
                f"Train={avg_train_loss:.4f}, Val={val_loss:.4f}, LR={current_lr:.2e}"
            )

    elapsed = __import__("time").time() - start_time
    results["training_time"] = f"{elapsed:.1f}초"

    return results


# ---------------------------------------------------------------------------
# 메인 실행
# ---------------------------------------------------------------------------


def main():
    test_all_schedulers()


if __name__ == "__main__":
    main()
