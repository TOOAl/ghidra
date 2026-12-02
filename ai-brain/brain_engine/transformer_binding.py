"""Transformer 기반 상황 변수 바인딩 모델.

"Attention is All You Need" (Vaswani et al., 2017) 아키텍처를 적용하여,
입력 문장을 인코딩하고 7개 상황 변수(시간, 장소, 행위자, 목적, 수단, 조건, 결과)에
대한 span을 BIO 태깅 방식으로 분류한다.

구조:
  입력 문장 → 토크나이저 → Transformer Encoder →
  7개 변수별 분류 헤드 (각 변수당 BIO 3태그: B, I, O) →
  span 추출 → 상황 바인딩

기존 룰 기반 전문가 시스템과 하이브리드로 사용 가능:
  - 신경망이 7개 변수를 예측
  - 룰 기반 전문가도 동일 문장에 대해 예측
  - 두 결과 교차 검증 → 신뢰도 높은 것만 확정
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import torch
import torch.nn as nn
import torch.nn.functional as F

from .attention_utils import TransformerEncoder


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


class TransformerBindingModel(nn.Module):
    """
    Transformer 기반 상황 변수 바인딩 모델.

    Multi-Head Self-Attention을 통해 토큰 간 문맥 관계를 포착하고,
    각 변수별로 토큰 단위 BIO 태그를 독립적으로 분류한다.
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
        num_variables: int = len(VARIABLE_TYPES),
    ) -> None:
        super().__init__()

        self.vocab_size = vocab_size
        self.d_model = d_model
        self.num_variables = num_variables
        self.pad_token_id = pad_token_id

        # Transformer 인코더 (Attention is All You Need)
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

        # 각 변수별 분류 헤드 (BIO 태깅)
        # 입력: (batch, seq_len, d_model) -> 출력: (batch, seq_len, num_tags_per_var)
        self.heads = nn.ModuleList(
            [
                nn.Linear(d_model, NUM_TAGS)
                for _ in range(num_variables)
            ]
        )

        # 신뢰도 스케일링 온도 (학습 가능)
        self.temperature = nn.Parameter(torch.tensor(1.0))

    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor | None = None,
        return_attn_weights: bool = False,
    ) -> dict[str, torch.Tensor]:
        """
        Args:
            input_ids: (batch, seq_len)
            attention_mask: (batch, seq_len) 1=실제 토큰, 0=패딩
            return_attn_weights: 어텐션 가중치 반환 여부

        Returns:
            logits_dict: {변수타입: (batch, seq_len, 3)} 로짓
            attn_weights (선택): 각 레이어 어텐션 가중치
        """
        # 패딩 마스크: (batch, 1, seq_len)
        if attention_mask is None:
            attention_mask = (input_ids != self.pad_token_id).unsqueeze(1)
        else:
            attention_mask = attention_mask.unsqueeze(1)

        # Transformer 인코더
        encoded, all_attn_weights = self.encoder(input_ids, attention_mask)
        # encoded: (batch, seq_len, d_model)

        # 각 변수별 헤드로 로짓 계산
        logits_dict: dict[str, torch.Tensor] = {}
        for i, var_type in enumerate(VARIABLE_TYPES[: self.num_variables]):
            logits = self.heads[i](encoded)  # (batch, seq_len, 3)
            logits_dict[var_type] = logits

        result: dict[str, torch.Tensor] = {"logits": logits_dict}

        if return_attn_weights:
            result["attn_weights"] = all_attn_weights

        return result

    def predict_spans(
        self,
        input_ids: torch.Tensor,
        tokens: list[str],
        attention_mask: torch.Tensor | None = None,
        confidence_threshold: float = 0.7,
    ) -> list[BindingSpan]:
        """
        모델 순전파로 span 후보를 추출한다.

        Args:
            input_ids: (1, seq_len) 단일 문장
            tokens: 토큰 문자열 리스트 (span 값 재구성용)
            attention_mask: (1, seq_len)
            confidence_threshold: 신뢰도 임계값

        Returns:
            추출된 span 리스트
        """
        self.eval()
        with torch.no_grad():
            output = self.forward(input_ids, attention_mask)
            logits_dict = output["logits"]

        spans: list[BindingSpan] = []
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

                    # span 값 구성
                    span_tokens = tokens[start:end]
                    # 한국어/중국어/일본어는 공백 없이 결합, 영어는 공백 결합
                    value = "".join(span_tokens)

                    if confidence >= confidence_threshold and value.strip():
                        spans.append(
                            BindingSpan(
                                variable_type=var_type,
                                value=value.strip(),
                                start=start,
                                end=end,
                                confidence=confidence,
                            )
                        )
                else:
                    i += 1

        return spans


def build_char_vocab(texts: list[str]) -> dict[str, int]:
    """간단한 문자 수준 토크나이저 (한국어 등 agglutinative 언어에 적합).

    실제 사용 시에는 SentencePiece 또는 WordPiece 토크나이저를 권장.
    """
    token_to_id: dict[str, int] = {}
    for text in texts:
        for ch in text.replace(" ", ""):
            if ch not in token_to_id:
                token_to_id[ch] = len(token_to_id)
    token_to_id["[PAD]"] = len(token_to_id)
    token_to_id["[UNK]"] = len(token_to_id)
    return token_to_id


def encode_text(
    text: str,
    token_to_id: dict[str, int],
    max_len: int = 128,
) -> tuple[torch.Tensor, list[str], torch.Tensor]:
    """텍스트를 토큰 ID 시퀀스로 인코딩 (문자 수준).

    Returns:
        input_ids: (1, seq_len)
        tokens: 토큰 문자열 리스트
        attention_mask: (1, seq_len)
    """
    tokens = list(text.replace(" ", ""))
    if len(tokens) > max_len:
        tokens = tokens[:max_len]

    unk_id = token_to_id.get("[UNK]", len(token_to_id) - 1)
    pad_id = token_to_id.get("[PAD]", len(token_to_id) - 2)

    input_ids = [token_to_id.get(t, unk_id) for t in tokens]
    attention_mask = [1] * len(input_ids)

    while len(input_ids) < max_len:
        input_ids.append(pad_id)
        attention_mask.append(0)

    input_ids_tensor = torch.tensor([input_ids], dtype=torch.long)
    attention_mask_tensor = torch.tensor([attention_mask], dtype=torch.long)

    return input_ids_tensor, tokens, attention_mask_tensor
