"""어텐션 모듈.

LNSAttention (LayerNorm-based Scaled Dot-Product Attention)과
TransformerBlock을 포함한다. 순수 PyTorch 구현.
"""

from __future__ import annotations

import math
from typing import Optional

import torch
import torch.nn as nn

from brain_engine.efficient_layers import LowRankLinear, EfficientFeedForward


class LNSAttention(nn.Module):
    """LayerNorm 기반 Scaled Dot-Product Attention.

    QKV 투영 후 다중 헤드 어텐션을 수행하며, 패딩 마스크를 지원한다.
    """

    def __init__(self, d_model: int, n_heads: int, dropout: float = 0.1) -> None:
        super().__init__()
        if d_model % n_heads != 0:
            raise ValueError(f"d_model({d_model})이 n_heads({n_heads})로 나누어떨어져야 합니다")
        self.d_model = d_model
        self.n_heads = n_heads
        self.head_dim = d_model // n_heads
        self.qkv = nn.Linear(d_model, d_model * 3)
        self.out = nn.Linear(d_model, d_model)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor, mask: Optional[torch.Tensor] = None) -> torch.Tensor:
        if x.dim() != 3:
            raise ValueError(
                f"입력 텐서는 3차원이어야 합니다 (batch, seq_len, d_model), 받은 값: {x.dim()}차원"
            )
        batch_size, seq_len, _ = x.shape
        if mask is not None:
            if mask.dim() != 2:
                raise ValueError(
                    f"마스크는 2차원이어야 합니다 (batch, seq_len), 받은 값: {mask.dim()}차원"
                )
            if mask.shape[0] != batch_size or mask.shape[1] != seq_len:
                raise ValueError(
                    f"마스크 크기({mask.shape})가 입력 크기(batch={batch_size}, seq_len={seq_len})와 일치하지 않습니다"
                )
        qkv = self.qkv(x).reshape(batch_size, seq_len, self.n_heads, 3 * self.head_dim)
        qkv = qkv.permute(0, 2, 1, 3)  # [batch, n_heads, seq_len, 3*head_dim]
        q, k, v = qkv.chunk(3, dim=-1)  # each: [batch, n_heads, seq_len, head_dim]
        scores = torch.matmul(q, k.transpose(-2, -1)) / math.sqrt(self.head_dim)
        if mask is not None:
            mask_bool = mask[:, None, None, :] == 0
            scores = scores.masked_fill(mask_bool, float("-inf"))
        attn = torch.softmax(scores, dim=-1)
        attn = self.dropout(attn)
        out = torch.matmul(attn, v)  # [batch, n_heads, seq_len, head_dim]
        out = out.transpose(1, 2).reshape(batch_size, seq_len, self.d_model)
        return self.out(out)


class TransformerBlock(nn.Module):
    """Transformer 블록: LNSAttention + FeedForward + LayerNorm + Residual.

    저랭크 분해 FFN 옵션을 지원하여 파라미터 수를 대폭 줄일 수 있다.
    """

    def __init__(
        self,
        d_model: int,
        n_heads: int,
        d_ff: int,
        dropout: float = 0.1,
        use_low_rank: bool = False,
        ffn_rank: Optional[int] = None,
    ) -> None:
        super().__init__()
        self.attention = LNSAttention(d_model, n_heads, dropout)
        rank = ffn_rank if ffn_rank is not None else max(1, d_model // 2)

        if use_low_rank:
            self.feed_forward = nn.Sequential(
                LowRankLinear(d_model, rank, rank),
                nn.ReLU(),
                nn.Dropout(dropout),
                LowRankLinear(rank, d_model, rank),
                nn.Dropout(dropout),
            )
        else:
            self.feed_forward = nn.Sequential(
                nn.Linear(d_model, d_ff),
                nn.ReLU(),
                nn.Dropout(dropout),
                nn.Linear(d_ff, d_model),
            )
        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor, mask: Optional[torch.Tensor] = None) -> torch.Tensor:
        attended = self.attention(x, mask)
        x = self.norm1(x + self.dropout(attended))
        fed = self.feed_forward(x)
        x = self.norm2(x + self.dropout(fed))
        return x
