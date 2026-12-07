"""신경망 인코더 모듈.

NeuralEncoder: 서브워드 임베딩 + 위치 인코딩 + Transformer 블록 스택.
"""

from __future__ import annotations

from typing import Optional

import torch
import torch.nn as nn

from brain_engine.attention import TransformerBlock


class NeuralEncoder(nn.Module):
    """서브워드 임베딩 + 위치 인코딩 + Transformer 블록 스택 인코더."""

    def __init__(self, config: "HybridConfig") -> None:
        super().__init__()
        self.embedding = nn.Embedding(config.vocab_size, config.d_model)
        self.pos_embedding = nn.Embedding(config.max_len, config.d_model)
        self.blocks = nn.ModuleList(
            [
                TransformerBlock(
                    config.d_model,
                    config.n_heads,
                    config.d_ff,
                    config.dropout,
                    use_low_rank=getattr(config, "low_rank_factorization", False),
                    ffn_rank=getattr(config, "ffn_rank", None),
                )
                for _ in range(config.n_layers)
            ]
        )
        self.dropout = nn.Dropout(config.dropout)

    def forward(
        self,
        input_ids: torch.Tensor,
        mask: Optional[torch.Tensor] = None,
        return_sequence: bool = False,
    ) -> torch.Tensor:
        batch_size, seq_len = input_ids.shape
        positions = torch.arange(seq_len, device=input_ids.device).unsqueeze(0).expand(batch_size, -1)
        x = self.embedding(input_ids) + self.pos_embedding(positions)
        x = self.dropout(x)
        for block in self.blocks:
            x = block(x, mask)
        if return_sequence:
            return x
        return x.mean(dim=1)
