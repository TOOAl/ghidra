"""경량 신경망 상황 변수 바인딩 모델.

구조 단순화 원칙 적용:
- 임베딩 + 단순 문맥 인코더 + 7개 변수별 분류 헤드
- 서브워드 토크나이저 (SentencePiece) 적용
- 기존 룰 기반 전문가 시스템과 하이브리드로 교차 검증 가능

입력: 토큰 ID 시퀀스
출력: 7개 변수(시간, 장소, 행위자, 목적, 수단, 조건, 결과)에 대한 BIO 태그
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import torch
import torch.nn as nn
import torch.nn.functional as F

from .tokenizer_utils import SentencePieceTokenizer


# 7개 변수 타입 (한국어 키)
VARIABLE_TYPES: tuple[str, ...] = (
    "시간",
    "장소",
    "행위자",
    "목적",
    "수단",
    "조건",
    "결과",
)

# BIO 태그: O(Outside), B(begin), I(inside)
BIO_TAGS: tuple[str, ...] = ("O", "B", "I")
TAG_TO_ID: dict[str, int] = {tag: idx for idx, tag in enumerate(BIO_TAGS)}
ID_TO_TAG: dict[int, str] = {idx: tag for tag, idx in TAG_TO_ID.items()}

NUM_TAGS = len(BIO_TAGS)  # 3


@dataclass
class BindingSpan:
    """추출된 상황 변수 span."""

    variable_type: str
    value: str
    start: int
    end: int
    confidence: float


class SimpleContextEncoder(nn.Module):
    """
    단순 문맥 인코더.

    각 토큰 임베딩에 대해, 문장 전체 평균 벡터를 쿼리로 사용하여
    토큰 간의 약한 문맥 관계를 포착한다. (완전한 Self-Attention보다 가볍고 해석 가능)
    """

    def __init__(self, d_model: int = 64, dropout: float = 0.1) -> None:
        super().__init__()
        self.d_model = d_model
        self.query_proj = nn.Linear(d_model, d_model)
        self.key_proj = nn.Linear(d_model, d_model)
        self.value_proj = nn.Linear(d_model, d_model)
        self.output_proj = nn.Linear(d_model, d_model)
        self.dropout = nn.Dropout(dropout)
        self.norm = nn.LayerNorm(d_model)

    def forward(self, x: torch.Tensor, mask: torch.Tensor | None = None) -> torch.Tensor:
        """
        Args:
            x: (batch, seq_len, d_model) 임베딩 시퀀스
            mask: (batch, seq_len) 1=실제 토큰, 0=패딩

        Returns:
            (batch, seq_len, d_model) 문맥화된 표현
        """
        batch_size, seq_len, _ = x.shape

        # 문장 전체 평균을 전역 쿼리로 사용 (문장 수준 문맥)
        if mask is not None:
            mask_float = mask.float().unsqueeze(-1)  # (batch, seq_len, 1)
            masked_sum = (x * mask_float).sum(dim=1)  # (batch, d_model)
            token_count = mask_float.sum(dim=1).clamp(min=1.0)  # (batch, 1)
            global_ctx = masked_sum / token_count  # (batch, d_model)
        else:
            global_ctx = x.mean(dim=1)  # (batch, d_model)

        # 각 토큰에 대해 글로벌 문맥과 상호 작용
        q = self.query_proj(global_ctx).unsqueeze(1)  # (batch, 1, d_model)
        k = self.key_proj(x)  # (batch, seq_len, d_model)
        v = self.value_proj(x)  # (batch, seq_len, d_model)

        # 단순 스케일드 점곱 어텐션 (쿼리=문장, 키/값=각 토큰)
        scores = torch.bmm(q, k.transpose(1, 2)) / (self.d_model ** 0.5)  # (batch, 1, seq_len)

        if mask is not None:
            scores = scores.masked_fill(mask == 0, -1e9)

        attn = F.softmax(scores, dim=-1)  # (batch, 1, seq_len)
        attended = torch.bmm(attn, v)  # (batch, 1, d_model)
        attended = attended[:, 0, :]  # (batch, d_model)

        # 각 토큰에 문맥 정보 주입 (잔차 연결)
        context = attended.unsqueeze(1).expand(-1, seq_len, -1)  # (batch, seq_len, d_model)
        out = self.output_proj(x + context)
        out = self.dropout(out)
        out = self.norm(out)
        return out


class LightweightBindingModel(nn.Module):
    """
    경량 상황 변수 바인딩 모델.

    각 변수별로 토큰 단위 BIO 태그를 독립적으로 분류한다.
    """

    def __init__(
        self,
        vocab_size: int,
        d_model: int = 64,
        dropout: float = 0.1,
        pad_token_id: int = 0,
        num_variables: int = len(VARIABLE_TYPES),
    ) -> None:
        super().__init__()

        self.vocab_size = vocab_size
        self.d_model = d_model
        self.num_variables = num_variables
        self.pad_token_id = pad_token_id

        # 임베딩
        self.embedding = nn.Embedding(vocab_size, d_model, padding_idx=pad_token_id)

        # 단순 문맥 인코더
        self.encoder = SimpleContextEncoder(d_model, dropout)

        # 각 변수별 분류 헤드 (토큰 단위 BIO 태깅)
        self.heads = nn.ModuleList(
            [nn.Linear(d_model, NUM_TAGS) for _ in range(num_variables)]
        )

        # 신뢰도 스케일링 온도
        self.temperature = nn.Parameter(torch.tensor(1.0))

    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor | None = None,
    ) -> dict[str, torch.Tensor]:
        """
        Args:
            input_ids: (batch, seq_len)
            attention_mask: (batch, seq_len) 1=실제 토큰, 0=패딩

        Returns:
            logits_dict: {변수타입: (batch, seq_len, 3)} 로짓
        """
        if attention_mask is None:
            attention_mask = (input_ids != self.pad_token_id).long()

        # 임베딩
        x = self.embedding(input_ids)  # (batch, seq_len, d_model)

        # 단순 문맥 인코더
        x = self.encoder(x, attention_mask)  # (batch, seq_len, d_model)

        # 각 변수별 헤드로 로짓 계산
        logits_dict: dict[str, torch.Tensor] = {}
        for i, var_type in enumerate(VARIABLE_TYPES[: self.num_variables]):
            logits = self.heads[i](x)  # (batch, seq_len, 3)
            logits_dict[var_type] = logits

        return {"logits": logits_dict}

    def predict_spans(
        self,
        input_ids: torch.Tensor,
        tokenizer: SentencePieceTokenizer,
        attention_mask: torch.Tensor | None = None,
        confidence_threshold: float = 0.7,
    ) -> list:
        """
        모델 순전파로 span 후보를 추출한다.

        Args:
            input_ids: (1, seq_len) 단일 문장
            tokenizer: SentencePieceTokenizer (토큰 조각 복원용)
            attention_mask: (1, seq_len)
            confidence_threshold: 신뢰도 임계값

        Returns:
            추출된 span 리스트 (딕셔너리 리스트)
        """
        self.eval()
        with torch.no_grad():
            output = self.forward(input_ids, attention_mask)
            logits_dict = output["logits"]

        spans = []
        seq_len = input_ids.size(1)

        for var_type in VARIABLE_TYPES[: self.num_variables]:
            logits = logits_dict[var_type][0]  # (seq_len, 3)
            probs = F.softmax(logits / self.temperature, dim=-1)
            pred_tags = probs.argmax(dim=-1)  # (seq_len,)
            max_probs = probs.max(dim=-1).values  # (seq_len,)

            # BIO 태그에서 span 추출
            i = 0
            while i < seq_len:
                tag_id = pred_tags[i].item()
                tag = ID_TO_TAG[tag_id]

                if tag == "B":
                    start = i
                    confidence = max_probs[i].item()
                    i += 1
                    # I 태그 이어받기
                    while i < seq_len:
                        next_tag = ID_TO_TAG[pred_tags[i].item()]
                        if next_tag == "I":
                            confidence = min(confidence, max_probs[i].item())
                            i += 1
                        else:
                            break
                    end = i  # exclusive

                    # 서브워드 토큰을 원래 텍스트로 복원
                    token_ids = input_ids[0, start:end].tolist()
                    pieces = [tokenizer.get_piece(tid) for tid in token_ids]
                    value = tokenizer._sp.decode(pieces) if tokenizer._sp else "".join(pieces)

                    if confidence >= confidence_threshold and value.strip():
                        spans.append({
                            "variable_type": var_type,
                            "value": value.strip(),
                            "start": start,
                            "end": end,
                            "confidence": confidence,
                        })
                else:
                    i += 1

        return spans


def build_sentencepiece_tokenizer_for_texts(
    texts: list[str],
    model_prefix: str = "models/spm",
    vocab_size: int = 1000,
    model_type: str = "bpe",
) -> SentencePieceTokenizer:
    """
    텍스트 리스트로부터 SentencePiece 토크나이저를 학습하고 반환한다.
    """
    from .tokenizer_utils import build_sentencepiece_tokenizer

    return build_sentencepiece_tokenizer(
        texts=texts,
        model_prefix=model_prefix,
        vocab_size=vocab_size,
        model_type=model_type,
    )


def encode_text(
    text: str,
    tokenizer: SentencePieceTokenizer,
    max_len: int = 128,
) -> tuple[torch.Tensor, list[str], torch.Tensor]:
    """
    텍스트를 서브워드 토큰 ID 시퀀스로 인코딩 (SentencePiece 기반).

    Returns:
        input_ids: (1, seq_len)
        tokens: 서브워드 토큰 리스트 (디버깅/표시용)
        attention_mask: (1, seq_len)
    """
    input_ids, attention_mask = tokenizer.encode(text, max_len=max_len)
    tokens = [tokenizer.get_piece(i) for i in input_ids if i != tokenizer.pad_token_id]

    input_ids_tensor = torch.tensor([input_ids], dtype=torch.long)
    attention_mask_tensor = torch.tensor([attention_mask], dtype=torch.long)

    return input_ids_tensor, tokens, attention_mask_tensor
