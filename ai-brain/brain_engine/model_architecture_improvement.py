"""
모델 구조 개선 (Architecture Improvement)

더 적은 양의 주석 데이터로도 더 높은 성능을 낼 수 있도록
세 가지 기법을 적용합니다:

1. Adapter 모듈: 작은 파라미터 추가로 기존 모델 성능 향상
2. Layer-wise Learning Rate: 층별로 다른 학습률 (낮은 층은 보존, 높은 층은 학습)
3. Multi-task Head: 7개 변수를 동시에 학습하여 공유 표현 학습

CPU 환경에서도 실행 가능하도록 경량화되어 있습니다.

실행 방법:
    python model_architecture_improvement.py
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Optional

import torch
import torch.nn as nn
import torch.nn.functional as F

from brain_engine.core_brain_model import (
    CoreBrainModel,
    VARIABLE_TYPES,
    NUM_TAGS,
    BIO_TAGS,
    TAG_TO_ID,
    ID_TO_TAG,
)


# ---------------------------------------------------------------------------
# 1. Adapter 모듈 (작은 파라미터 추가로 성능 향상)
# ---------------------------------------------------------------------------


class AdapterModule(nn.Module):
    """
    Adapter 모듈.

    기존 Transformer 레이어 사이에 작은 병목 레이어를 삽입하여,
    기존 가중치를 고정한 채 소량의 파라미터만 학습시킵니다.
    적은 데이터로도 과적합 없이 성능을 높일 수 있습니다.

    구조: Down-project -> ReLU -> Up-project -> Residual
    """

    def __init__(self, d_model: int, adapter_dim: int = 16) -> None:
        super().__init__()
        self.down = nn.Linear(d_model, adapter_dim)
        self.up = nn.Linear(adapter_dim, d_model)
        self.dropout = nn.Dropout(0.1)

        # Adapter 가중치 초기화: 처음에 거의 영향을 주지 않도록
        nn.init.zeros_(self.up.weight)
        nn.init.zeros_(self.up.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: (batch, seq_len, d_model)

        Returns:
            x + adapter_output: (batch, seq_len, d_model)
        """
        down = self.down(x)  # (batch, seq_len, adapter_dim)
        down = F.relu(down)
        up = self.up(down)   # (batch, seq_len, d_model)
        up = self.dropout(up)
        return x + up        # Residual connection


class AdapterTransformerLayer(nn.Module):
    """
    Adapter가 적용된 Transformer 레이어.

    기존 EncoderLayer에 Adapter를 추가하여,
    소량의 파라미터 추가로 표현 능력을 향상시킵니다.
    """

    def __init__(
        self,
        d_model: int,
        n_heads: int,
        d_ff: int,
        dropout: float = 0.1,
        adapter_dim: int = 16,
    ) -> None:
        super().__init__()
        from brain_engine.attention_utils import MultiHeadAttention, PositionwiseFeedForward

        self.self_attn = MultiHeadAttention(d_model, n_heads, dropout)
        self.feed_forward = PositionwiseFeedForward(d_model, d_ff, dropout)
        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)
        self.dropout1 = nn.Dropout(dropout)
        self.dropout2 = nn.Dropout(dropout)

        # Adapter 모듈 (Self-Attention 출력 뒤에)
        self.adapter_attn = AdapterModule(d_model, adapter_dim)
        # Adapter 모듈 (FFN 출력 뒤에)
        self.adapter_ffn = AdapterModule(d_model, adapter_dim)

    def forward(
        self, x: torch.Tensor, mask: torch.Tensor | None = None
    ) -> tuple[torch.Tensor, torch.Tensor]:
        # Multi-Head Self-Attention + Residual + LayerNorm
        attn_output, attn_weights = self.self_attn(x, x, x, mask)
        x = self.norm1(x + self.dropout1(attn_output))
        x = self.adapter_attn(x)  # Adapter 추가

        # Position-wise FFN + Residual + LayerNorm
        ff_output = self.feed_forward(x)
        x = self.norm2(x + self.dropout2(ff_output))
        x = self.adapter_ffn(x)   # Adapter 추가

        return x, attn_weights


# ---------------------------------------------------------------------------
# 2. Layer-wise Learning Rate 스케줄러
# ---------------------------------------------------------------------------


class LayerWiseLearningRateScheduler:
    """
    층별로 다른 학습률을 적용하는 스케줄러.

    낮은 층(초기 층)은 일반 특성을 포착하므로 학습률을 낮게,
    높은 층(마지막 층)은 태스크 특화 특성을 포착하므로 학습률을 높게 설정합니다.
    적은 데이터에서도 과적합을 방지하면서 태스크 적응력을 높입니다.

    학습률 공식: lr_layer = base_lr * (decay_factor ** layer_index_from_top)
    """

    def __init__(
        self,
        model: nn.Module,
        base_lr: float = 1e-3,
        decay_factor: float = 0.5,
    ) -> None:
        self.model = model
        self.base_lr = base_lr
        self.decay_factor = decay_factor
        self.layer_lrs: dict[str, float] = {}

        self._compute_layer_lrs()

    def _compute_layer_lrs(self) -> None:
        """각 파라미터 그룹에 층별 학습률을 할당합니다."""
        # 모델 내 모든 모듈을 순회하며 층 인덱스 할당
        named_modules = list(self.model.named_modules())

        # 마지막 층부터 역순으로 인덱스 할당 (마지막 층이 인덱스 0)
        for i, (name, module) in enumerate(reversed(named_modules)):
            if len(list(module.parameters())) > 0:
                lr = self.base_lr * (self.decay_factor ** i)
                self.layer_lrs[name] = lr

    def get_optimizer_param_groups(self) -> list[dict]:
        """
        옵티마이저에 전달할 파라미터 그룹을 반환합니다.

        Returns:
            [{'params': [...], 'lr': ...}, ...]
        """
        param_groups: dict[str, list] = {}

        for name, param in self.model.named_parameters():
            if not param.requires_grad:
                continue

            # 해당 파라미터가 속한 모듈의 학습률 찾기
            lr = self.base_lr  # 기본값
            for module_name, module_lr in self.layer_lrs.items():
                if name.startswith(module_name):
                    lr = module_lr
                    break

            if lr not in param_groups:
                param_groups[lr] = []
            param_groups[lr].append(param)

        return [
            {"params": params, "lr": lr}
            for lr, params in param_groups.items()
        ]


# ---------------------------------------------------------------------------
# 3. Multi-task Head (7개 변수 동시 학습)
# ---------------------------------------------------------------------------


class MultiTaskBindingHead(nn.Module):
    """
    7개 변수를 동시에 분류하는 Multi-task Head.

    공유 인코더 출력을 받아 각 변수별로 독립적인 분류 헤드를 가집니다.
    각 변수별로 신뢰도와 중요도를 동시에 출력하여,
    불확실한 예측은 유보할 수 있도록 합니다.
    """

    def __init__(
        self,
        d_model: int,
        num_variables: int = len(VARIABLE_TYPES),
        num_tags: int = NUM_TAGS,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        self.num_variables = num_variables
        self.num_tags = num_tags

        # 각 변수별 분류 헤드
        self.heads = nn.ModuleList(
            [nn.Linear(d_model, num_tags) for _ in range(num_variables)]
        )

        # 각 변수별 신뢰도 헤드 (0~1)
        self.confidence_heads = nn.ModuleList(
            [nn.Linear(d_model, 1) for _ in range(num_variables)]
        )

        # 각 변수별 중요도 헤드 (어떤 토큰이 중요한지)
        self.importance_heads = nn.ModuleList(
            [nn.Linear(d_model, 1) for _ in range(num_variables)]
        )

        self.dropout = nn.Dropout(dropout)

    def forward(
        self,
        encoded: torch.Tensor,
    ) -> dict[str, dict[str, torch.Tensor]]:
        """
        Args:
            encoded: (batch, seq_len, d_model) 인코더 출력

        Returns:
            {
                '시간': {'logits': (batch, seq_len, 3), 'confidence': (batch, seq_len, 1), 'importance': (batch, seq_len, 1)},
                ...
            }
        """
        results: dict[str, dict[str, torch.Tensor]] = {}

        for i, vt in enumerate(VARIABLE_TYPES[: self.num_variables]):
            # 분류 로짓
            logits = self.heads[i](self.dropout(encoded))  # (batch, seq_len, 3)

            # 신뢰도 (해당 변수에 대한 예측 확신도)
            confidence = torch.sigmoid(
                self.confidence_heads[i](self.dropout(encoded))
            )  # (batch, seq_len, 1)

            # 중요도 (어떤 토큰이 이 변수에 중요한지)
            importance = torch.sigmoid(
                self.importance_heads[i](self.dropout(encoded))
            )  # (batch, seq_len, 1)

            results[vt] = {
                "logits": logits,
                "confidence": confidence,
                "importance": importance,
            }

        return results


# ---------------------------------------------------------------------------
# 4. 통합 개선 모델 (Adapter + Layer-wise LR + Multi-task)
# ---------------------------------------------------------------------------


class ImprovedCoreBrainModel(nn.Module):
    """
    개선된 핵심 두뇌 모델.

    기존 TransformerBindingModel에 다음을 추가합니다:
    1. Adapter 모듈 (소량 파라미터 추가)
    2. Multi-task Head (7개 변수 동시 학습 + 신뢰도 + 중요도)
    3. Layer-wise Learning Rate 지원

    적은 데이터로도 높은 성능을 낼 수 있도록 설계되었습니다.
    """

    def __init__(
        self,
        vocab_size: int,
        d_model: int = 64,
        n_heads: int = 2,
        n_layers: int = 1,
        d_ff: int = 256,
        max_len: int = 64,
        dropout: float = 0.1,
        pad_token_id: int = 0,
        num_variables: int = len(VARIABLE_TYPES),
        adapter_dim: int = 16,
    ) -> None:
        super().__init__()

        self.vocab_size = vocab_size
        self.d_model = d_model
        self.num_variables = num_variables
        self.pad_token_id = pad_token_id

        # 임베딩
        self.embedding = nn.Embedding(vocab_size, d_model, padding_idx=pad_token_id)
        self.pos_dropout = nn.Dropout(dropout)

        # 위치 인코딩 (사인/코사인)
        self.register_buffer(
            "pos_encoding",
            self._create_positional_encoding(max_len, d_model),
        )

        # 개선된 인코더 레이어 (Adapter 포함)
        self.layers = nn.ModuleList(
            [
                AdapterTransformerLayer(
                    d_model=d_model,
                    n_heads=n_heads,
                    d_ff=d_ff,
                    dropout=dropout,
                    adapter_dim=adapter_dim,
                )
                for _ in range(n_layers)
            ]
        )
        self.norm = nn.LayerNorm(d_model)

        # Multi-task Head (7개 변수 동시 학습)
        self.multi_task_head = MultiTaskBindingHead(
            d_model=d_model,
            num_variables=num_variables,
            num_tags=NUM_TAGS,
            dropout=dropout,
        )

        # 전체 문장 신뢰도
        self.sentence_confidence = nn.Linear(d_model, 1)

    @staticmethod
    def _create_positional_encoding(max_len: int, d_model: int) -> torch.Tensor:
        """사인/코사인 위치 인코딩 생성."""
        pe = torch.zeros(max_len, d_model)
        position = torch.arange(0, max_len, dtype=torch.float).unsqueeze(1)
        div_term = torch.exp(
            torch.arange(0, d_model, 2).float() * (-math.log(10000.0) / d_model)
        )
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        return pe.unsqueeze(0)  # (1, max_len, d_model)

    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor | None = None,
        return_attn_weights: bool = False,
    ) -> dict:
        """
        Args:
            input_ids: (batch, seq_len)
            attention_mask: (batch, seq_len) 1=실제 토큰, 0=패딩
            return_attn_weights: 어텐션 가중치 반환 여부

        Returns:
            {
                'variable_outputs': {변수명: {'logits', 'confidence', 'importance'}},
                'sentence_confidence': (batch, 1),
                'attn_weights' (선택): 각 레이어 어텐션 가중치
            }
        """
        if attention_mask is None:
            attention_mask = (input_ids != self.pad_token_id).unsqueeze(1)
        else:
            attention_mask = attention_mask.unsqueeze(1)

        batch_size, seq_len = input_ids.size()

        # 임베딩 + 위치 인코딩
        x = self.embedding(input_ids)  # (batch, seq_len, d_model)
        x = x * math.sqrt(self.d_model)
        x = x + self.pos_encoding[:, :seq_len, :]
        x = self.pos_dropout(x)

        # 인코더 레이어 (Adapter 포함)
        all_attn_weights = []
        for layer in self.layers:
            x, attn_weights = layer(x, attention_mask)
            all_attn_weights.append(attn_weights)

        x = self.norm(x)  # (batch, seq_len, d_model)

        # Multi-task Head
        variable_outputs = self.multi_task_head(x)

        # 전체 문장 신뢰도 (풀링 후)
        pooled = x.mean(dim=1)  # (batch, d_model)
        sentence_confidence = torch.sigmoid(self.sentence_confidence(pooled))

        result: dict = {
            "variable_outputs": variable_outputs,
            "sentence_confidence": sentence_confidence,
        }

        if return_attn_weights:
            result["attn_weights"] = all_attn_weights

        return result

    def get_layer_wise_lr_scheduler(
        self,
        base_lr: float = 1e-3,
        decay_factor: float = 0.5,
    ) -> LayerWiseLearningRateScheduler:
        """층별 학습률 스케줄러를 반환합니다."""
        return LayerWiseLearningRateScheduler(
            model=self,
            base_lr=base_lr,
            decay_factor=decay_factor,
        )


# ---------------------------------------------------------------------------
# 편의 함수
# ---------------------------------------------------------------------------


def build_improved_model(
    vocab_size: int,
    d_model: int = 64,
    n_heads: int = 2,
    n_layers: int = 1,
    d_ff: int = 256,
    max_len: int = 64,
    pad_token_id: int = 0,
    adapter_dim: int = 16,
) -> ImprovedCoreBrainModel:
    """개선된 핵심 두뇌 모델을 생성합니다."""
    return ImprovedCoreBrainModel(
        vocab_size=vocab_size,
        d_model=d_model,
        n_heads=n_heads,
        n_layers=n_layers,
        d_ff=d_ff,
        max_len=max_len,
        pad_token_id=pad_token_id,
        adapter_dim=adapter_dim,
    )


def count_trainable_params(model: nn.Module) -> int:
    """학습 가능한 파라미터 수를 반환합니다."""
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def count_adapter_params(model: nn.Module) -> int:
    """Adapter 모듈의 파라미터 수만 반환합니다."""
    count = 0
    for name, param in model.named_parameters():
        if "adapter" in name.lower() and param.requires_grad:
            count += param.numel()
    return count


if __name__ == "__main__":
    # 테스트
    model = build_improved_model(vocab_size=1000)
    total_params = count_trainable_params(model)
    adapter_params = count_adapter_params(model)

    print("=" * 50)
    print("개선된 핵심 두뇌 모델 (Adapter + Multi-task)")
    print("=" * 50)
    print(f"총 파라미터: {total_params:,}")
    print(f"Adapter 파라미터: {adapter_params:,}")
    print(f"Adapter 비율: {adapter_params / total_params * 100:.2f}%")
    print("=" * 50)

    # 더미 입력으로 순전파 테스트
    dummy_input = torch.randint(0, 1000, (2, 32))
    dummy_mask = torch.ones(2, 32, dtype=torch.long)

    output = model(dummy_input, dummy_mask)
    print(f"\n출력 변수 수: {len(output['variable_outputs'])}")
    print(f"문장 신뢰도 shape: {output['sentence_confidence'].shape}")
    print("\n✅ 모델 구조 개선 모듈 테스트 완료!")
