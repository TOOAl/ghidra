#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
효율적 신경망 계층 모듈.

저랭크 분해 선형 계층, 저랭크 FFN, 지식 증류 손실을 포함한다.
KR-ELECTRA-Small-KD (MDPI 2025) 및 LoRA without GPUs (arXiv 2507.01806)
연구 결과를 기반으로, CPU-only 환경에서 학습 가능한 경량 계층을 제공한다.
"""

from __future__ import annotations

from typing import Optional

import torch
import torch.nn as nn
import torch.nn.functional as F


class LowRankLinear(nn.Module):
    """
    저랭크 분해 선형 계층.

    W (d_out × d_in) ≈ B (d_out × r) @ A (r × d_in), r << min(d_out, d_in)

    파라미터 수: d_out × d_in → d_out × r + r × d_in
    예: 128 × 512 = 65,536 → 128 × 64 + 64 × 512 = 40,960 (약 38% 감소)
    """

    def __init__(self, d_in: int, d_out: int, rank: int, bias: bool = True) -> None:
        super().__init__()
        self.d_in = d_in
        self.d_out = d_out
        self.rank = min(rank, min(d_in, d_out))

        self.A = nn.Linear(d_in, self.rank, bias=False)  # down-projection
        self.B = nn.Linear(self.rank, d_out, bias=bias)  # up-projection

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.B(self.A(x))

    def extra_repr(self) -> str:
        return f"d_in={self.d_in}, d_out={self.d_out}, rank={self.rank}"


class EfficientFeedForward(nn.Module):
    """
    저랭크 분해 적용 FFN (KR-ELECTRA-Small-KD 기법).

    기존: Linear(d_model, d_ff) → Linear(d_ff, d_model)
    저랭크: Linear(d_model, r) → Linear(r, d_model)
    """

    def __init__(
        self,
        d_model: int,
        d_ff: int,
        dropout: float = 0.1,
        use_low_rank: bool = False,
        ffn_rank: Optional[int] = None,
    ) -> None:
        super().__init__()
        self.use_low_rank = use_low_rank
        rank = ffn_rank if ffn_rank is not None else max(1, d_model // 2)

        if use_low_rank:
            self.net = nn.Sequential(
                LowRankLinear(d_model, rank, rank),
                nn.ReLU(),
                nn.Dropout(dropout),
                LowRankLinear(rank, d_model, rank),
                nn.Dropout(dropout),
            )
        else:
            self.net = nn.Sequential(
                nn.Linear(d_model, d_ff),
                nn.ReLU(),
                nn.Dropout(dropout),
                nn.Linear(d_ff, d_model),
                nn.Dropout(dropout),
            )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


def distill_loss(
    student_logits: torch.Tensor,
    teacher_logits: torch.Tensor,
    temperature: float = 2.0,
    alpha: float = 0.5,
) -> torch.Tensor:
    """
    지식 증류 손실 (Knowledge Distillation Loss).

    학생 모델이 교사 모델의 소프트맥스 분포를 모방하도록 유도.

    Args:
        student_logits: 학생 모델 출력 로짓
        teacher_logits: 교사 모델 출력 로짓
        temperature: 온도 파라미터 (높을수록 soft distribution)
        alpha: task loss와 distillation loss 가중치

    Returns:
        결합 손실 (task_loss * alpha + kd_loss * (1 - alpha))
    """
    # soft targets from teacher
    teacher_probs = F.softmax(teacher_logits / temperature, dim=-1)
    student_log_probs = F.log_softmax(student_logits / temperature, dim=-1)

    kd_loss = F.kl_div(student_log_probs, teacher_probs, reduction="batchmean") * (
        temperature ** 2
    )

    return kd_loss * (1.0 - alpha)


__all__ = ["LowRankLinear", "EfficientFeedForward", "distill_loss"]
