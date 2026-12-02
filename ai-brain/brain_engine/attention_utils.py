"""Attention is All You Need (Vaswani et al., 2017) 핵심 구성 요소.

Transformer 아키텍처의 주요 구성 요소를 순수 PyTorch로 구현.
- Scaled Dot-Product Attention
- Multi-Head Attention
- Positional Encoding (사인/코사인)
- Position-wise Feed-Forward Network
- Encoder Layer (Multi-Head Attention + FFN + Residual + LayerNorm)
- Transformer Encoder (N층 스택)

우리 프로젝트에는 인코더만 사용 (7개 변수 span 분류 작업).
"""

from __future__ import annotations

import math
import torch
import torch.nn as nn
import torch.nn.functional as F


class ScaledDotProductAttention(nn.Module):
    """확대된 점곱 어텐션 (Scaled Dot-Product Attention).

    Attention(Q, K, V) = softmax(QK^T / sqrt(d_k)) V
    """

    def __init__(self, dropout: float = 0.1) -> None:
        super().__init__()
        self.dropout = nn.Dropout(dropout)

    def forward(
        self,
        query: torch.Tensor,
        key: torch.Tensor,
        value: torch.Tensor,
        mask: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """
        Args:
            query: (batch, n_heads, seq_len, d_k)
            key:   (batch, n_heads, seq_len, d_k)
            value: (batch, n_heads, seq_len, d_v)
            mask:  (batch, 1, 1, seq_len) 또는 브로드캐스트 가능

        Returns:
            output: (batch, n_heads, seq_len, d_v)
            attn_weights: (batch, n_heads, seq_len, seq_len)
        """
        d_k = query.size(-1)
        scores = torch.matmul(query, key.transpose(-2, -1)) / math.sqrt(d_k)

        if mask is not None:
            scores = scores.masked_fill(mask == 0, -1e9)

        attn_weights = F.softmax(scores, dim=-1)
        attn_weights = self.dropout(attn_weights)
        output = torch.matmul(attn_weights, value)
        return output, attn_weights


class MultiHeadAttention(nn.Module):
    """멀티 헤드 어텐션 (Multi-Head Attention).

    여러 헤드가 서로 다른 표현 부분 공간에서 병렬로 어텐션을 계산하고,
    결과를 연결(concatenate)한 후 선형 변환한다.
    """

    def __init__(self, d_model: int, n_heads: int, dropout: float = 0.1) -> None:
        super().__init__()
        assert d_model % n_heads == 0, "d_model must be divisible by n_heads"

        self.d_model = d_model
        self.n_heads = n_heads
        self.d_k = d_model // n_heads

        self.w_q = nn.Linear(d_model, d_model)
        self.w_k = nn.Linear(d_model, d_model)
        self.w_v = nn.Linear(d_model, d_model)
        self.w_o = nn.Linear(d_model, d_model)

        self.attention = ScaledDotProductAttention(dropout)
        self.dropout = nn.Dropout(dropout)

    def forward(
        self,
        query: torch.Tensor,
        key: torch.Tensor,
        value: torch.Tensor,
        mask: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """
        Args:
            query, key, value: (batch, seq_len, d_model)
            mask: (batch, 1, seq_len) 또는 (batch, 1, 1, seq_len)

        Returns:
            output: (batch, seq_len, d_model)
            attn_weights: (batch, n_heads, seq_len, seq_len)
        """
        batch_size = query.size(0)

        # 1. 선형 투영 및 헤드 분할
        Q = self.w_q(query).view(batch_size, -1, self.n_heads, self.d_k).transpose(1, 2)
        K = self.w_k(key).view(batch_size, -1, self.n_heads, self.d_k).transpose(1, 2)
        V = self.w_v(value).view(batch_size, -1, self.n_heads, self.d_k).transpose(1, 2)

        # 마스크 차원 조정
        if mask is not None and mask.dim() == 3:
            mask = mask.unsqueeze(1)

        # 2. 스케일드 점곱 어텐션
        attn_output, attn_weights = self.attention(Q, K, V, mask)

        # 3. 헤드 연결
        attn_output = attn_output.transpose(1, 2).contiguous().view(
            batch_size, -1, self.d_model
        )

        # 4. 최종 선형 변환
        output = self.w_o(attn_output)
        output = self.dropout(output)
        return output, attn_weights


class PositionalEncoding(nn.Module):
    """위치 인코딩 (Positional Encoding).

    논문에서 제안한 사인/코사인 함수 기반 위치 인코딩.
    PE(pos, 2i)   = sin(pos / 10000^(2i/d_model))
    PE(pos, 2i+1) = cos(pos / 10000^(2i/d_model))
    """

    def __init__(self, d_model: int, max_len: int = 512, dropout: float = 0.1) -> None:
        super().__init__()
        self.dropout = nn.Dropout(dropout)

        pe = torch.zeros(max_len, d_model)
        position = torch.arange(0, max_len, dtype=torch.float).unsqueeze(1)
        div_term = torch.exp(
            torch.arange(0, d_model, 2).float() * (-math.log(10000.0) / d_model)
        )
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        pe = pe.unsqueeze(0)  # (1, max_len, d_model)
        self.register_buffer("pe", pe)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: (batch, seq_len, d_model)

        Returns:
            x + positional encoding: (batch, seq_len, d_model)
        """
        x = x + self.pe[:, : x.size(1)].detach()
        return self.dropout(x)


class PositionwiseFeedForward(nn.Module):
    """위치별 피드포워드 네트워크 (Position-wise FFN).

    FFN(x) = max(0, x W1 + b1) W2 + b2
    모든 위치에 동일한 가중치를 적용.
    """

    def __init__(self, d_model: int, d_ff: int, dropout: float = 0.1) -> None:
        super().__init__()
        self.linear1 = nn.Linear(d_model, d_ff)
        self.linear2 = nn.Linear(d_ff, d_model)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.linear1(x)
        x = F.relu(x)
        x = self.dropout(x)
        x = self.linear2(x)
        return x


class EncoderLayer(nn.Module):
    """인코더 레이어.

    Multi-Head Self-Attention -> Add & Norm -> Position-wise FFN -> Add & Norm
    """

    def __init__(
        self, d_model: int, n_heads: int, d_ff: int, dropout: float = 0.1
    ) -> None:
        super().__init__()
        self.self_attn = MultiHeadAttention(d_model, n_heads, dropout)
        self.feed_forward = PositionwiseFeedForward(d_model, d_ff, dropout)
        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)
        self.dropout1 = nn.Dropout(dropout)
        self.dropout2 = nn.Dropout(dropout)

    def forward(
        self, x: torch.Tensor, mask: torch.Tensor | None = None
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """
        Args:
            x: (batch, seq_len, d_model)
            mask: 어텐션 마스크

        Returns:
            output: (batch, seq_len, d_model)
            attn_weights: (batch, n_heads, seq_len, seq_len)
        """
        # Multi-Head Self-Attention + Residual + LayerNorm
        attn_output, attn_weights = self.self_attn(x, x, x, mask)
        x = self.norm1(x + self.dropout1(attn_output))

        # Position-wise FFN + Residual + LayerNorm
        ff_output = self.feed_forward(x)
        x = self.norm2(x + self.dropout2(ff_output))
        return x, attn_weights


class TransformerEncoder(nn.Module):
    """Transformer 인코더 (N층의 EncoderLayer 스택).

    인코더만 사용하여 입력 문장을 상황 변수 분류를 위한
    문맥화된 표현(contextual representation)으로 변환한다.
    """

    def __init__(
        self,
        vocab_size: int,
        d_model: int = 128,
        n_heads: int = 4,
        n_layers: int = 2,
        d_ff: int = 512,
        max_len: int = 512,
        dropout: float = 0.1,
        pad_token_id: int = 0,
    ) -> None:
        super().__init__()
        self.d_model = d_model
        self.pad_token_id = pad_token_id

        self.embedding = nn.Embedding(vocab_size, d_model, padding_idx=pad_token_id)
        self.pos_encoding = PositionalEncoding(d_model, max_len, dropout)
        self.layers = nn.ModuleList(
            [EncoderLayer(d_model, n_heads, d_ff, dropout) for _ in range(n_layers)]
        )
        self.dropout = nn.Dropout(dropout)

    def forward(
        self, input_ids: torch.Tensor, mask: torch.Tensor | None = None
    ) -> tuple[torch.Tensor, list[torch.Tensor]]:
        """
        Args:
            input_ids: (batch, seq_len)
            mask: (batch, 1, seq_len) 패딩 마스크 (1=실제 토큰, 0=패딩)

        Returns:
            output: (batch, seq_len, d_model) 문맥화된 표현
            all_attn_weights: 각 레이어의 어텐션 가중치 리스트
        """
        if mask is None:
            mask = (input_ids != self.pad_token_id).unsqueeze(1)  # (batch, 1, seq_len)

        x = self.embedding(input_ids) * math.sqrt(self.d_model)
        x = self.pos_encoding(x)

        all_attn_weights = []
        for layer in self.layers:
            x, attn_weights = layer(x, mask)
            all_attn_weights.append(attn_weights)

        return x, all_attn_weights
