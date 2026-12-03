"""핵심 두뇌 모델 (Core Brain Model).

기존 Transformer Binding Model을 확장하여,
언어 이해 + 판단 + 계획 + 분석 + 추론 + 신뢰도 측정을
하나의 구조로 통합한다.

외부 LLM에 의존하지 않고, 우리 두뇌가 직접
핵심 역할을 수행하도록 설계한다.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import torch
import torch.nn as nn
import torch.nn.functional as F

from .attention_utils import TransformerEncoder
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
NUM_VARIABLES = len(VARIABLE_TYPES)


@dataclass
class CoreBrainOutput:
    """핵심 두뇌의 출력 결과."""

    variable_logits: dict[str, torch.Tensor]  # 변수별 BIO 로짓
    confidence_scores: dict[str, torch.Tensor]  # 변수별 신뢰도 (0~1)
    reasoning_scores: dict[str, torch.Tensor]  # 변수별 추론 점수 (0~1)
    token_importance: dict[str, torch.Tensor]  # 토큰별 중요도
    overall_confidence: torch.Tensor  # 전체 문장 신뢰도


class ReasoningHead(nn.Module):
    """
    추론 헤드.

    인코더 출력을 받아, 각 변수에 대해 '얼마나 깊이 생각했는가'를
    점수화한다. 값이 높을수록 모델이 해당 변수에 대해
    더 많은 추론 과정을 거쳤음을 의미한다.
    """

    def __init__(self, d_model: int, dropout: float = 0.1) -> None:
        super().__init__()
        self.reasoning_proj = nn.Linear(d_model, d_model // 2)
        self.reasoning_out = nn.Linear(d_model // 2, 1)
        self.dropout = nn.Dropout(dropout)

    def forward(self, encoded: torch.Tensor) -> torch.Tensor:
        """
        Args:
            encoded: (batch, seq_len, d_model)

        Returns:
            reasoning_score: (batch, seq_len, 1) 0~1 사이 값
        """
        x = self.dropout(F.relu(self.reasoning_proj(encoded)))
        score = torch.sigmoid(self.reasoning_out(x))
        return score


class ConfidenceHead(nn.Module):
    """
    신뢰도 헤드.

    각 변수별로 모델이 자신의 예측을 얼마나 확신하는지
    0~1 사이의 점수로 출력한다.
    """

    def __init__(self, d_model: int, num_variables: int, dropout: float = 0.1) -> None:
        super().__init__()
        self.confidence_proj = nn.Linear(d_model, d_model // 2)
        self.confidence_out = nn.Linear(d_model // 2, num_variables)
        self.dropout = nn.Dropout(dropout)

    def forward(self, encoded: torch.Tensor) -> torch.Tensor:
        """
        Args:
            encoded: (batch, seq_len, d_model)

        Returns:
            confidence: (batch, num_variables) 0~1 사이 값
        """
        # 문장 전체 평균 풀링
        pooled = encoded.mean(dim=1)  # (batch, d_model)
        x = self.dropout(F.relu(self.confidence_proj(pooled)))
        confidence = torch.sigmoid(self.confidence_out(x))  # (batch, num_variables)
        return confidence


class TokenImportanceHead(nn.Module):
    """
    토큰 중요도 헤드.

    각 변수별로 '어떤 토큰이 중요한가'를 나타낸다.
    핵심 두뇌가 어디에 집중했는지 시각화할 수 있다.
    """

    def __init__(self, d_model: int, num_variables: int, dropout: float = 0.1) -> None:
        super().__init__()
        self.importance_proj = nn.Linear(d_model, d_model // 2)
        self.importance_out = nn.Linear(d_model // 2, num_variables)
        self.dropout = nn.Dropout(dropout)

    def forward(self, encoded: torch.Tensor) -> torch.Tensor:
        """
        Args:
            encoded: (batch, seq_len, d_model)

        Returns:
            importance: (batch, seq_len, num_variables) 0~1 사이 값
        """
        x = self.dropout(F.relu(self.importance_proj(encoded)))
        importance = torch.sigmoid(self.importance_out(x))
        return importance


class CoreBrainModel(nn.Module):
    """
    핵심 두뇌 모델.

    기존 Transformer Encoder에 더하여,
    - 변수별 분류 헤드 (기존)
    - 신뢰도 헤드 (신규)
    - 추론 점수 헤드 (신규)
    - 토큰 중요도 헤드 (신규)

    를 통합하여, 우리 두뇌가 직접
    언어 이해, 판단, 계획, 분석, 추론, 신뢰도 측정을
    수행하도록 설계한다.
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
        num_variables: int = NUM_VARIABLES,
    ) -> None:
        super().__init__()

        self.vocab_size = vocab_size
        self.d_model = d_model
        self.num_variables = num_variables
        self.pad_token_id = pad_token_id

        # --- 핵심 인코더 (기존 Transformer) ---
        self.encoder = TransformerEncoder(
            vocab_size=vocab_size,
            d_model=d_model,
            n_heads=n_heads,
            n_layers=n_layers,
            d_ff=d_ff,
            max_len=max_len,
            dropout=dropout,
            pad_token_id=pad_token_id,
        )

        # --- 변수별 분류 헤드 (기존) ---
        self.heads = nn.ModuleList(
            [nn.Linear(d_model, NUM_TAGS) for _ in range(num_variables)]
        )

        # --- 핵심 두뇌 신규 구성 요소 ---
        self.confidence_head = ConfidenceHead(d_model, num_variables, dropout)
        self.reasoning_head = ReasoningHead(d_model, dropout)
        self.importance_head = TokenImportanceHead(d_model, num_variables, dropout)

        # 전체 문장 신뢰도 스케일링
        self.temperature = nn.Parameter(torch.tensor(1.0))

    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor | None = None,
        return_reasoning: bool = False,
    ) -> CoreBrainOutput:
        """
        Args:
            input_ids: (batch, seq_len)
            attention_mask: (batch, seq_len) 1=실제 토큰, 0=패딩
            return_reasoning: 추론 과정 반환 여부

        Returns:
            CoreBrainOutput: 변수 로짓, 신뢰도, 추론 점수, 토큰 중요도
        """
        if attention_mask is None:
            attention_mask = (input_ids != self.pad_token_id).unsqueeze(1)
        else:
            attention_mask = attention_mask.unsqueeze(1)

        # 1. 핵심 인코더
        encoded, all_attn_weights = self.encoder(input_ids, attention_mask)
        # encoded: (batch, seq_len, d_model)

        # 2. 변수별 분류 로짓 (기존)
        logits_dict: dict[str, torch.Tensor] = {}
        for i, var_type in enumerate(VARIABLE_TYPES[: self.num_variables]):
            logits = self.heads[i](encoded)  # (batch, seq_len, 3)
            logits_dict[var_type] = logits

        # 3. 신뢰도 (신규)
        confidence = self.confidence_head(encoded)  # (batch, num_variables)
        confidence_dict: dict[str, torch.Tensor] = {}
        for i, var_type in enumerate(VARIABLE_TYPES[: self.num_variables]):
            confidence_dict[var_type] = confidence[:, i]

        # 4. 추론 점수 (신규)
        reasoning_score = self.reasoning_head(encoded)  # (batch, seq_len, 1)
        reasoning_dict: dict[str, torch.Tensor] = {}
        # 변수별로 토큰 중요도와 추론 점수를 결합하여 변수별 추론 점수 계산
        importance = self.importance_head(encoded)  # (batch, seq_len, num_variables)
        for i, var_type in enumerate(VARIABLE_TYPES[: self.num_variables]):
            var_importance = importance[:, :, i]  # (batch, seq_len)
            var_reasoning = (reasoning_score.squeeze(-1) * var_importance).mean(
                dim=1
            )  # (batch,)
            reasoning_dict[var_type] = var_reasoning

        # 5. 전체 문장 신뢰도
        overall_confidence = confidence.mean(dim=1, keepdim=True)  # (batch, 1)

        # 토큰 중요도 딕셔너리
        importance_dict: dict[str, torch.Tensor] = {}
        for i, var_type in enumerate(VARIABLE_TYPES[: self.num_variables]):
            importance_dict[var_type] = importance[:, :, i]

        return CoreBrainOutput(
            variable_logits=logits_dict,
            confidence_scores=confidence_dict,
            reasoning_scores=reasoning_dict,
            token_importance=importance_dict,
            overall_confidence=overall_confidence,
        )

    def predict_spans_with_confidence(
        self,
        input_ids: torch.Tensor,
        tokenizer: SentencePieceTokenizer,
        attention_mask: torch.Tensor | None = None,
        confidence_threshold: float = 0.6,
    ) -> list:
        """
        신뢰도를 포함한 span 추출.

        Args:
            input_ids: (1, seq_len)
            tokenizer: SentencePieceTokenizer
            attention_mask: (1, seq_len)
            confidence_threshold: 신뢰도 임계값

        Returns:
            span 리스트 (확신도 정보 포함)
        """
        self.eval()
        with torch.no_grad():
            output = self.forward(input_ids, attention_mask, return_reasoning=True)

        spans = []
        seq_len = input_ids.size(1)

        for var_type in VARIABLE_TYPES[: self.num_variables]:
            logits = output.variable_logits[var_type][0]  # (seq_len, 3)
            probs = F.softmax(logits / self.temperature, dim=-1)
            pred_tags = probs.argmax(dim=-1)
            max_probs = probs.max(dim=-1).values

            var_confidence = output.confidence_scores[var_type][0].item()
            var_reasoning = output.reasoning_scores[var_type][0].item()

            # BIO 태그에서 span 추출
            i = 0
            while i < seq_len:
                tag_id = pred_tags[i].item()
                tag = ID_TO_TAG[tag_id]

                if tag == "B":
                    start = i
                    span_confidence = max_probs[i].item()
                    i += 1
                    while i < seq_len:
                        next_tag = ID_TO_TAG[pred_tags[i].item()]
                        if next_tag == "I":
                            span_confidence = min(
                                span_confidence, max_probs[i].item()
                            )
                            i += 1
                        else:
                            break
                    end = i

                    token_ids = input_ids[0, start:end].tolist()
                    pieces = [tokenizer.get_piece(tid) for tid in token_ids]
                    value = (
                        tokenizer._sp.decode(pieces) if tokenizer._sp else ""
                    )

                    # 신뢰도 임계값 확인
                    if (
                        span_confidence >= confidence_threshold
                        and var_confidence >= confidence_threshold
                        and value.strip()
                    ):
                        spans.append({
                            "variable_type": var_type,
                            "value": value.strip(),
                            "start": start,
                            "end": end,
                            "span_confidence": span_confidence,
                            "variable_confidence": var_confidence,
                            "reasoning_score": var_reasoning,
                        })
                else:
                    i += 1

        return spans


def build_core_brain_model(
    vocab_size: int,
    d_model: int = 128,
    n_heads: int = 4,
    n_layers: int = 2,
    d_ff: int = 512,
    max_len: int = 128,
    pad_token_id: int = 0,
) -> CoreBrainModel:
    """
    핵심 두뇌 모델을 생성한다.
    """
    return CoreBrainModel(
        vocab_size=vocab_size,
        d_model=d_model,
        n_heads=n_heads,
        n_layers=n_layers,
        d_ff=d_ff,
        max_len=max_len,
        pad_token_id=pad_token_id,
    )
