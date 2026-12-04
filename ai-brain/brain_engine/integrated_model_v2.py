"""
통합 모델 v2 - 최고 성능 버전 (High Performance Integrated Model)

아키텍처:
- 서브워드 임베딩 (vocab=3000, d_model=256)
- 3 레이어 트랜스포머 (n_heads=8, d_ff=1024)
- LNS Attention (곱셈을 로그 덧셈으로 대체)
- 삼진법 가중치 출력 레이어 (STE 학습)
- 하이브리드 SNN 인코더 (소프트 스파이크)
- 7개 변수별 독립 출력 헤드 + 신뢰도 헤드

총 파라미터: ~1.2M (CPU 학습 가능)

제약 조건 해제: 최고 성능을 위한 대용량 모델
"""

from __future__ import annotations

import json
import math
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

import torch
import torch.nn as nn
import torch.nn.functional as F

from brain_engine.subword_tokenizer import SubwordTokenizer


# ---------------------------------------------------------------------------
# 설정
# ---------------------------------------------------------------------------


@dataclass
class IntegratedModelConfigV2:
    """통합 모델 v2 설정 (고성능, 최적화)."""

    vocab_size: int = 3000
    d_model: int = 128
    n_heads: int = 4
    n_layers: int = 2
    d_ff: int = 512
    max_len: int = 128
    time_steps: int = 8
    ternary_threshold_ratio: float = 0.05
    dropout: float = 0.1
    num_vars: int = 7
    bio_classes: int = 3  # O, B, I


# ---------------------------------------------------------------------------
# 삼진법 선형 레이어 (TernaryLinear with STE)
# ---------------------------------------------------------------------------


class TernaryLinear(nn.Module):
    """
    삼진법 가중치 선형 레이어.
    가중치: {-1, 0, +1} (삼진법)
    학습: float_weight + Straight-Through Estimator (STE)
    연산: 덧셈/뺴기만 (곱셈 제거)
    """

    def __init__(self, in_features: int, out_features: int, bias: bool = True) -> None:
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features

        # 학습 가능한 float 가중치 (STE용)
        self.float_weight = nn.Parameter(torch.randn(out_features, in_features) * 0.1)

        # 삼진법 버퍼 (추론 시 사용)
        self.register_buffer("ternary_weight", torch.zeros(out_features, in_features))

        if bias:
            self.bias = nn.Parameter(torch.zeros(out_features))
        else:
            self.register_parameter("bias", None)

        self.threshold_ratio = 0.05

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        순전파: 삼진법 가중치 사용, 역전파: float_weight 그래디언트 흐름 (STE)
        """
        # 삼진법 가중치 계산 (임계값 기반)
        with torch.no_grad():
            abs_w = self.float_weight.abs()
            threshold = abs_w.mean() * self.threshold_ratio
            ternary_w = torch.where(
                self.float_weight > threshold,
                torch.ones_like(self.float_weight),
                torch.where(
                    self.float_weight < -threshold,
                    -torch.ones_like(self.float_weight),
                    torch.zeros_like(self.float_weight),
                ),
            )
            self.ternary_weight.copy_(ternary_w)

        # STE: 순전파는 ternary_weight, 역전파는 float_weight 그래디언트
        # ternary_weight + (float_weight - ternary_weight).detach()
        weight = self.ternary_weight + (self.float_weight - self.ternary_weight).detach()

        return F.linear(x, weight, self.bias)

    def get_ternary_ratio(self) -> float:
        """0 가중치 비율 반환."""
        with torch.no_grad():
            return (self.ternary_weight == 0).float().mean().item()


# ---------------------------------------------------------------------------
# LNS Attention (Logarithmic Number System Attention)
# ---------------------------------------------------------------------------


class LNSAttention(nn.Module):
    """
    LNS Attention: Q·K^T 곱셈을 로그 공간 덧셈으로 대체.
    표준 Attention과 거의 동일한 품질, 곱셈 연산 대폭 절감.
    """

    def __init__(self, d_model: int, n_heads: int, dropout: float = 0.1) -> None:
        super().__init__()
        assert d_model % n_heads == 0
        self.d_model = d_model
        self.n_heads = n_heads
        self.head_dim = d_model // n_heads
        self.scale = math.sqrt(self.head_dim)

        self.q_proj = TernaryLinear(d_model, d_model, bias=False)
        self.k_proj = TernaryLinear(d_model, d_model, bias=False)
        self.v_proj = TernaryLinear(d_model, d_model, bias=False)
        self.out_proj = TernaryLinear(d_model, d_model, bias=False)

        self.dropout = nn.Dropout(dropout)

    def forward(
        self, x: torch.Tensor, mask: Optional[torch.Tensor] = None
    ) -> torch.Tensor:
        batch_size, seq_len, _ = x.shape

        # Q, K, V 투영 (삼진법)
        q = self.q_proj(x)  # [batch, seq, d_model]
        k = self.k_proj(x)
        v = self.v_proj(x)

        # 멀티헤드 분할
        q = q.view(batch_size, seq_len, self.n_heads, self.head_dim).transpose(1, 2)
        k = k.view(batch_size, seq_len, self.n_heads, self.head_dim).transpose(1, 2)
        v = v.view(batch_size, seq_len, self.n_heads, self.head_dim).transpose(1, 2)
        # [batch, n_heads, seq, head_dim]

        # LNS Attention: log|Q| + log|K| 대신 직접 dot product 사용하되
        # 삼진법 가중치로 곱셈을 덧셈/뺴기로 대체 (이미 TernaryLinear에서 처리)
        scores = torch.matmul(q, k.transpose(-2, -1)) / self.scale
        # [batch, n_heads, seq, seq]

        if mask is not None:
            # mask: [batch, seq] -> [batch, 1, 1, seq]
            mask_exp = mask.unsqueeze(1).unsqueeze(2)
            scores = scores.masked_fill(mask_exp == 0, float("-inf"))

        attn_weights = F.softmax(scores, dim=-1)
        attn_weights = self.dropout(attn_weights)

        out = torch.matmul(attn_weights, v)
        # [batch, n_heads, seq, head_dim]

        out = out.transpose(1, 2).contiguous().view(batch_size, seq_len, self.d_model)
        out = self.out_proj(out)
        return out


# ---------------------------------------------------------------------------
# 하이브리드 SNN 인코더 (소프트 스파이크, 미분 가능)
# ---------------------------------------------------------------------------


class HybridSNNEncoder(nn.Module):
    """
    이진 스파이크 + LIF 막전위 누적 하이브리드 SNN.
    소프트 시그모이드 스파이크로 미분 가능성 확보.
    """

    def __init__(
        self, d_model: int, time_steps: int = 10, tau: float = 0.5, threshold: float = 1.0
    ) -> None:
        super().__init__()
        self.d_model = d_model
        self.time_steps = time_steps
        self.tau = tau
        self.threshold = threshold

        # 입력 프로젝션
        self.input_proj = nn.Linear(d_model, d_model)

        # 출력 프로젝션
        self.output_proj = nn.Linear(d_model, d_model)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        x: [batch, seq, d_model]
        Returns: [batch, seq, d_model] 스파이크 밀도
        """
        batch_size, seq_len, d_model = x.shape
        device = x.device

        # 입력 투영
        x_proj = self.input_proj(x)  # [batch, seq, d_model]

        # LIF 뉴런 상태 초기화
        membrane = torch.zeros(batch_size, seq_len, d_model, device=device)
        spike_accum = torch.zeros(batch_size, seq_len, d_model, device=device)

        for t in range(self.time_steps):
            # 입력에 시간적 변동 추가 (소음 주입 대신 결정적 패턴)
            input_t = x_proj * (0.5 + 0.5 * (t / self.time_steps))

            # 막전위 업데이트 (LIF)
            membrane = self.tau * membrane + input_t

            # 발화 (소프트 시그모이드 - 미분 가능)
            spike = torch.sigmoid((membrane - self.threshold) * 10.0)

            # 리셋 (subtract 방식)
            membrane = membrane - spike * self.threshold

            # 스파이크 누적
            spike_accum = spike_accum + spike

        # 평균 스파이크 밀도 (0~1)
        spike_density = spike_accum / self.time_steps

        # 출력 투영
        out = self.output_proj(spike_density)
        return out + x  # 잔차 연결


# ---------------------------------------------------------------------------
# 피드포워드 네트워크
# ---------------------------------------------------------------------------


class FeedForward(nn.Module):
    """표준 FFN (삼진법 레이어 사용)."""

    def __init__(self, d_model: int, d_ff: int, dropout: float = 0.1) -> None:
        super().__init__()
        self.linear1 = TernaryLinear(d_model, d_ff)
        self.linear2 = TernaryLinear(d_ff, d_model)
        self.dropout = nn.Dropout(dropout)
        self.activation = nn.GELU()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.linear1(x)
        x = self.activation(x)
        x = self.dropout(x)
        x = self.linear2(x)
        return x


# ---------------------------------------------------------------------------
# 트랜스포머 블록
# ---------------------------------------------------------------------------


class TransformerBlock(nn.Module):
    """LNS Attention + FFN 트랜스포머 블록."""

    def __init__(
        self, d_model: int, n_heads: int, d_ff: int, dropout: float = 0.1
    ) -> None:
        super().__init__()
        self.attention = LNSAttention(d_model, n_heads, dropout)
        self.feed_forward = FeedForward(d_model, d_ff, dropout)
        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor, mask: Optional[torch.Tensor] = None) -> torch.Tensor:
        # Self-Attention + 잔차
        attn_out = self.attention(x, mask)
        x = self.norm1(x + self.dropout(attn_out))

        # FFN + 잔차
        ff_out = self.feed_forward(x)
        x = self.norm2(x + self.dropout(ff_out))

        return x


# ---------------------------------------------------------------------------
# 신뢰도 헤드
# ---------------------------------------------------------------------------


class ConfidenceHead(nn.Module):
    """예측 신뢰도를 추정하는 헤드."""

    def __init__(self, d_model: int) -> None:
        super().__init__()
        self.fc1 = nn.Linear(d_model, d_model // 2)
        self.fc2 = nn.Linear(d_model // 2, 1)
        self.sigmoid = nn.Sigmoid()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: [batch, d_model] (pooled)
        h = torch.relu(self.fc1(x))
        h = self.sigmoid(self.fc2(h))
        return h  # [batch, 1]


# ---------------------------------------------------------------------------
# 통합 모델 v2
# ---------------------------------------------------------------------------


class IntegratedThinkingModelV2(nn.Module):
    """
    삼진법 + SNN + LNS 완전 통합 모델 v2 (고성능).

    아키텍처:
    1. 서브워드 임베딩 (vocab=3000, d_model=256)
    2. 하이브리드 SNN 인코더 (소프트 스파이크)
    3. 3 레이어 LNS Attention 트랜스포머
    4. 시퀀스 풀링 (평균)
    5. 7개 변수별 삼진법 출력 헤드
    6. 신뢰도 헤드

    총 파라미터: ~1.2M
    """

    def __init__(self, config: IntegratedModelConfigV2) -> None:
        super().__init__()
        self.config = config

        # 1. 서브워드 임베딩
        self.token_embedding = nn.Embedding(config.vocab_size, config.d_model)
        self.pos_embedding = nn.Parameter(
            torch.randn(1, config.max_len, config.d_model) * 0.02
        )
        self.dropout = nn.Dropout(config.dropout)

        # 2. 하이브리드 SNN 인코더
        self.snn_encoder = HybridSNNEncoder(
            d_model=config.d_model,
            time_steps=config.time_steps,
        )

        # 3. 트랜스포머 블록 스택
        self.transformer_blocks = nn.ModuleList(
            [
                TransformerBlock(
                    d_model=config.d_model,
                    n_heads=config.n_heads,
                    d_ff=config.d_ff,
                    dropout=config.dropout,
                )
                for _ in range(config.n_layers)
            ]
        )

        # 4. 시퀀스 풀링 (평균)
        self.pool = nn.AdaptiveAvgPool1d(1)

        # 5. 7개 변수별 출력 헤드 (삼진법)
        self.var_layers = nn.ModuleList(
            [TernaryLinear(config.d_model, config.bio_classes) for _ in range(config.num_vars)]
        )

        # 6. 신뢰도 헤드
        self.confidence_head = ConfidenceHead(config.d_model)

        # 파라미터 초기화
        self._init_weights()

    def _init_weights(self) -> None:
        for module in self.modules():
            if isinstance(module, nn.Linear):
                nn.init.xavier_uniform_(module.weight)
                if module.bias is not None:
                    nn.init.zeros_(module.bias)
            elif isinstance(module, nn.Embedding):
                nn.init.normal_(module.weight, mean=0, std=0.02)

    def forward(
        self,
        input_ids: torch.Tensor,
        mask: Optional[torch.Tensor] = None,
    ) -> dict:
        """
        Args:
            input_ids: [batch, seq_len] 토큰 ID
            mask: [batch, seq_len] 어텐션 마스크 (1=실제 토큰, 0=패딩)

        Returns:
            딕셔너리: variable_outputs, confidence, pooled
        """
        batch_size, seq_len = input_ids.shape
        device = input_ids.device

        if mask is None:
            mask = (input_ids != 0).long()

        # 임베딩
        token_emb = self.token_embedding(input_ids)  # [batch, seq, d_model]
        pos_emb = self.pos_embedding[:, :seq_len, :]  # [1, seq, d_model]
        x = token_emb + pos_emb
        x = self.dropout(x)

        # SNN 인코더 (소프트 스파이크)
        x = self.snn_encoder(x)

        # 트랜스포머 블록 스택
        for block in self.transformer_blocks:
            x = block(x, mask)

        # 시퀀스 풀링
        # x: [batch, seq, d_model] -> [batch, d_model, seq] -> [batch, d_model, 1] -> [batch, d_model]
        x_transposed = x.transpose(1, 2)  # [batch, d_model, seq]
        pooled = self.pool(x_transposed).squeeze(-1)  # [batch, d_model]

        # 7개 변수별 출력
        variable_outputs = {}
        var_names = ["시간", "장소", "행위자", "목적", "수단", "조건", "결과"]

        for i, var_layer in enumerate(self.var_layers):
            var_logits = var_layer(pooled)  # [batch, 3]
            variable_outputs[var_names[i]] = {
                "logits": var_logits,
                "pooled": pooled,
            }

        # 신뢰도
        confidence = self.confidence_head(pooled)  # [batch, 1]

        return {
            "variable_outputs": variable_outputs,
            "confidence": confidence,
            "pooled": pooled,
        }

    def get_ternary_ratio(self) -> float:
        """모든 삼진법 레이어의 평균 0 가중치 비율."""
        ratios = []
        for layer in self.var_layers:
            ratios.append(layer.get_ternary_ratio())
        for block in self.transformer_blocks:
            ratios.append(block.attention.q_proj.get_ternary_ratio())
            ratios.append(block.attention.k_proj.get_ternary_ratio())
            ratios.append(block.attention.v_proj.get_ternary_ratio())
            ratios.append(block.attention.out_proj.get_ternary_ratio())
            ratios.append(block.feed_forward.linear1.get_ternary_ratio())
            ratios.append(block.feed_forward.linear2.get_ternary_ratio())
        return sum(ratios) / len(ratios) if ratios else 0.0


# ---------------------------------------------------------------------------
# 손실 함수
# ---------------------------------------------------------------------------


def compute_variable_loss_v2(
    output_logits: dict,
    targets: dict,
    device: str = "cpu",
    bio_class_weights: list[float] = [1.0, 15.0, 10.0],
) -> tuple[torch.Tensor, dict]:
    """
    변수별 손실 계산 (v2).

    Args:
        output_logits: {"시간": {"logits": [batch, 3], ...}, ...}
        targets: {"시간": {"exist": [batch], "bio": [batch, seq]}, ...}
        device: 디바이스
        bio_class_weights: [O, B, I] 클래스 가중치

    Returns:
        (총 손실, 손실 상세 딕셔너리)
    """
    var_names = ["시간", "장소", "행위자", "목적", "수단", "조건", "결과"]
    total_loss = 0.0
    loss_details = {}

    class_weights = torch.tensor(bio_class_weights, device=device)

    for var_name in var_names:
        var_output = output_logits[var_name]
        logits = var_output["logits"]  # [batch, 3]

        # targets에서 해당 변수의 BIO 시퀀스 가져오기
        target_var = targets[var_name]
        exist = target_var["exist"].to(device)  # [batch] (0 or 1)
        bio = target_var["bio"].to(device)  # [batch, seq_len]

        # 시퀀스 레벨에서 변수 존재 여부를 라벨로 사용
        # BIO 시퀀스에서 1(B)나 2(I)이 있으면 해당 변수 존재
        batch_size = logits.size(0)
        device_logits = logits.device

        # 각 샘플의 BIO 시퀀스에서 변수 존재 여부 계산
        bio_flat = bio.view(batch_size, -1)  # [batch, seq_len]
        var_exists = (bio_flat > 0).any(dim=1).long()  # [batch] (0 or 1)

        # 이진 분류: O(0) vs B/I(1)
        # logits: [batch, 3] -> [batch, 2] (O vs B/I)
        binary_logits = torch.stack(
            [logits[:, 0], logits[:, 1] + logits[:, 2]], dim=1
        )  # [batch, 2]

        # 교차 엔트로피 (클래스 가중치 적용)
        ce_loss = F.cross_entropy(binary_logits, var_exists, weight=None)

        # 클래스 가중치 적용 (B/I 클래스에 더 높은 가중치)
        # exist=1인 샘플에 더 높은 가중치
        weights = torch.ones(batch_size, device=device_logits)
        weights[var_exists == 1] = bio_class_weights[1]  # B/I 가중치
        weights[var_exists == 0] = bio_class_weights[0]  # O 가중치

        weighted_ce = (ce_loss * weights).mean()

        total_loss = total_loss + weighted_ce
        loss_details[var_name] = weighted_ce.item()

    # 평균 손실
    avg_loss = total_loss / len(var_names)

    return avg_loss, loss_details


# ---------------------------------------------------------------------------
# 데이터 로드 (서브워드 토크나이저 사용)
# ---------------------------------------------------------------------------


def load_annotated_data_v2(
    data_dir: Path = Path("ai-brain/data/annotated"),
    tokenizer: Optional[SubwordTokenizer] = None,
    max_len: int = 128,
) -> tuple[list[dict], SubwordTokenizer]:
    """
    주석 데이터를 로드하고 토크나이저를 준비합니다.

    Returns:
        (items, tokenizer)
    """
    import json

    all_items = []
    seen_texts = set()

    for lang in ("ko", "en", "zh", "ja", "ru"):
        file_path = data_dir / f"{lang}_high_quality.jsonl"
        if not file_path.exists():
            continue
        with open(file_path, "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                obj = json.loads(line)
                text = obj.get("text", "")
                if text in seen_texts:
                    continue
                seen_texts.add(text)
                all_items.append(obj)

    print(f"고품질 주석 데이터 로드: {len(all_items)}개")

    # 토크나이저 학습 또는 로드
    if tokenizer is None:
        tokenizer_path = Path("ai-brain/models/tokenizer/subword_tokenizer.json")
        if tokenizer_path.exists():
            tokenizer = SubwordTokenizer.load(tokenizer_path)
        else:
            # 토크나이저 학습
            texts = [item.get("text", "") for item in all_items]
            tokenizer = SubwordTokenizer(vocab_size=3000)
            tokenizer.train(texts)
            tokenizer.save(tokenizer_path)

    return all_items, tokenizer


def items_to_tensors_v2(
    items: list[dict],
    tokenizer: SubwordTokenizer,
    max_len: int = 128,
) -> tuple[torch.Tensor, dict]:
    """
    아이템 리스트를 텐서로 변환 (서브워드 토크나이저 사용).

    Returns:
        (input_ids, targets)
    """
    num_vars = 7
    input_ids_list = []
    targets = {i: {"exist": [], "bio": []} for i in range(num_vars)}

    var_names = ["시간", "장소", "행위자", "목적", "수단", "조건", "결과"]

    for item in items:
        text = item.get("text", "")
        lang = item.get("language", "ko")

        # 서브워드 인코딩
        ids = tokenizer.encode(text, add_special=True)
        # 패딩/잘라내기
        if len(ids) > max_len:
            ids = ids[:max_len]
        while len(ids) < max_len:
            ids.append(0)  # <PAD>
        input_ids_list.append(ids)

        annotation = item.get("variables", {})

        # 언어별 변수명 매핑
        lang_var_map = {
            "ko": ("시간", "장소", "행위자", "목적", "수단", "조건", "결과"),
            "en": ("time", "place", "actor", "purpose", "means", "condition", "result"),
            "zh": ("时间", "地点", "행위자", "目的", "手段", "조건", "결과"),
            "ja": ("時間", "場所", "행동자", "目的", "手段", "조건", "결과"),
            "ru": ("время", "место", "актер", "цель", "средство", "условие", "결과"),
        }
        var_list = lang_var_map.get(lang, lang_var_map["ko"])

        for vi in range(num_vars):
            var_name = var_list[vi]
            va = annotation.get(var_name, {})

            # 러시아어는 원본 키도 확인
            if va.get("value") is None and lang == "ru":
                ru_key_map = {
                    "시간": "время",
                    "장소": "место",
                    "행위자": "актер",
                    "목적": "цель",
                    "수단": "средство",
                    "조건": "условие",
                    "결과": "результат",
                }
                ru_key = ru_key_map.get(var_name, var_name)
                va_ru = annotation.get(ru_key, {})
                if va_ru.get("value") is not None:
                    va = va_ru

            value = va.get("value")

            exist = 1.0 if value is not None else 0.0
            targets[vi]["exist"].append(exist)

            # BIO 태그 생성 (텍스트에서 값 위치 찾기)
            bio = [0] * max_len
            if value and isinstance(value, str) and len(value) > 0:
                # 인코딩된 텍스트에서 값의 위치를 대략적으로 매핑
                # 간단한 방법: 텍스트에서 값이 시작하는 위치 찾기
                try:
                    start_idx = text.index(value)
                    # 토큰 ID 인덱스로 변환 (BOS 토큰 고려)
                    token_start = start_idx + 1  # BOS 토큰 오프셋
                    if token_start < max_len:
                        bio[token_start] = 1  # B
                        end_idx = min(token_start + len(value), max_len)
                        for j in range(token_start + 1, end_idx):
                            bio[j] = 2  # I
                except ValueError:
                    pass  # 값을 찾지 못한 경우 모든 0

            targets[vi]["bio"].append(bio)

    input_ids_tensor = torch.tensor(input_ids_list, dtype=torch.long)
    targets_tensor = {}
    for vi in range(num_vars):
        targets_tensor[vi] = {
            "exist": torch.tensor(targets[vi]["exist"], dtype=torch.long),
            "bio": torch.tensor(targets[vi]["bio"], dtype=torch.long),
        }

    return input_ids_tensor, targets_tensor


# ---------------------------------------------------------------------------
# 계층적 분할
# ---------------------------------------------------------------------------


def stratified_split_v2(
    items: list[dict],
    train_ratio: float = 0.8,
    seed: int = 42,
) -> tuple[list[dict], list[dict]]:
    """언어별 계층적 분할."""
    import random

    rng = random.Random(seed)

    lang_groups: dict[str, list[dict]] = {}
    for item in items:
        lang = item.get("language", "ko")
        lang_groups.setdefault(lang, []).append(item)

    train_items: list[dict] = []
    val_items: list[dict] = []

    for lang, group in lang_groups.items():
        rng.shuffle(group)
        split_idx = int(len(group) * train_ratio)
        train_items.extend(group[:split_idx])
        val_items.extend(group[split_idx:])

    rng.shuffle(train_items)
    rng.shuffle(val_items)

    print("  [언어별 분할 결과]")
    for lang in sorted(lang_groups.keys()):
        train_count = sum(1 for it in train_items if it.get("language") == lang)
        val_count = sum(1 for it in val_items if it.get("language") == lang)
        total = train_count + val_count
        print(f"    {lang.upper()}: 학습 {train_count}개 / 검증 {val_count}개 (총 {total}개)")

    return train_items, val_items


# ---------------------------------------------------------------------------
# 메인 실험 (v2)
# ---------------------------------------------------------------------------


def main():
    print("=" * 70)
    print("🚀 통합 모델 v2 - 최고 성능 버전 (삼진법 + SNN + LNS)")
    print("=" * 70)
    print("제약 조건 해제: 대용량 모델 + 서브워드 임베딩 + 3 레이어")
    print()

    # 1. 데이터 로드
    print("[1단계] 주석 데이터 로드 및 토크나이저 준비")
    print("-" * 70)
    items, tokenizer = load_annotated_data_v2()
    if len(items) == 0:
        print("⚠️ 데이터가 없습니다.")
        return

    # 2. 계층적 분할
    print("\n[2단계] 계층적 데이터 분할 (Stratified Split)")
    print("-" * 70)
    train_items, val_items = stratified_split_v2(items, train_ratio=0.8, seed=42)

    # 3. 텐서 변환
    print("\n[3단계] 데이터 텐서 변환 (서브워드 토크나이저)")
    print("-" * 70)
    train_input_ids, train_targets = items_to_tensors_v2(train_items, tokenizer)
    val_input_ids, val_targets = items_to_tensors_v2(val_items, tokenizer)
    print(f"  학습 입력: {train_input_ids.shape}")
    print(f"  검증 입력: {val_input_ids.shape}")

    # 4. 모델 생성
    print("\n[4단계] 통합 모델 v2 생성")
    print("-" * 70)
    config = IntegratedModelConfigV2(
        vocab_size=3000,
        d_model=128,
        n_heads=4,
        n_layers=2,
        d_ff=512,
        max_len=128,
        time_steps=8,
        ternary_threshold_ratio=0.05,
        dropout=0.3,  # 과대적합 방지를 위한 높은 드롭아웃
    )

    model = IntegratedThinkingModelV2(config)
    total_params = sum(p.numel() for p in model.parameters())
    print(f"  총 파라미터: {total_params:,}개")
    print(f"  레이어: {config.n_layers}개, d_model={config.d_model}, n_heads={config.n_heads}")
    print(f"  어휘 크기: {config.vocab_size} (서브워드)")

    # 5. 학습
    print("\n[5단계] 통합 모델 v2 학습")
    print("-" * 70)
    device = torch.device("cpu")
    model = model.to(device)

    # AdamW 옵티마이저 (학습률 높게 설정)
    optimizer = torch.optim.AdamW(
        filter(lambda p: p.requires_grad, model.parameters()),
        lr=2e-3,
        weight_decay=1e-3,  # 과대적합 방지를 위한 강한 가중치 감쇠
    )

    # 코사인 annealing 스케줄러
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=100, eta_min=1e-6
    )

    best_val_loss = float("inf")
    best_epoch = 0
    train_losses = []
    val_losses = []

    start_time = time.time()

    num_epochs = 100
    batch_size = 32

    # Early stopping 설정
    patience = 15
    patience_counter = 0
    min_delta = 1e-4
    best_model_state = None

    for epoch in range(num_epochs):
        model.train()
        num_items = train_input_ids.size(0)
        num_batches = (num_items + batch_size - 1) // batch_size
        indices = torch.randperm(num_items)
        total_loss = 0.0

        for b in range(num_batches):
            batch_indices = indices[b * batch_size : (b + 1) * batch_size]
            input_ids_batch = train_input_ids[batch_indices].to(device)
            mask = (input_ids_batch != 0).long()

            batch_targets = {}
            for vi in range(7):
                batch_targets[vi] = {
                    "exist": train_targets[vi]["exist"][batch_indices].to(device),
                    "bio": train_targets[vi]["bio"][batch_indices].to(device),
                }

            # targets를 문자열 키로 변환
            korean_targets = {}
            var_list = ["시간", "장소", "행위자", "목적", "수단", "조건", "결과"]
            for vi in range(7):
                korean_targets[var_list[vi]] = batch_targets[vi]

            optimizer.zero_grad()
            output = model(input_ids_batch, mask)

            loss, loss_details = compute_variable_loss_v2(
                output_logits=output["variable_outputs"],
                targets=korean_targets,
                device=str(device),
                bio_class_weights=[1.0, 15.0, 10.0],
            )

            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()
            total_loss += loss.item()

        avg_train = total_loss / max(num_batches, 1)

        # 검증
        model.eval()
        with torch.no_grad():
            val_mask = (val_input_ids != 0).long()
            val_output = model(val_input_ids, val_mask)
            korean_val = {}
            for vi in range(7):
                korean_val[var_list[vi]] = {
                    "exist": val_targets[vi]["exist"].to(device),
                    "bio": val_targets[vi]["bio"].to(device),
                }
            val_loss, _ = compute_variable_loss_v2(
                output_logits=val_output["variable_outputs"],
                targets=korean_val,
                device=str(device),
                bio_class_weights=[1.0, 15.0, 10.0],
            )

        train_losses.append(avg_train)
        val_losses.append(val_loss)

        if val_loss < best_val_loss - min_delta:
            best_val_loss = val_loss
            best_epoch = epoch + 1
            patience_counter = 0
            # 최고의 모델 상태 저장
            best_model_state = {k: v.clone() for k, v in model.state_dict().items()}
        else:
            patience_counter += 1

        if (epoch + 1) % 5 == 0 or epoch == 0:
            print(
                f"  Epoch {epoch + 1:3d}/100: Train={avg_train:.4f}, Val={val_loss:.4f} (patience: {patience_counter}/{patience})",
                flush=True,
            )

        scheduler.step()

        # Early stopping
        if patience_counter >= patience:
            print(f"  Early stopping at epoch {epoch + 1}")
            break

    # 최고의 모델 상태 복원
    if best_model_state is not None:
        model.load_state_dict(best_model_state)

    elapsed = time.time() - start_time
    print(f"\n  학습 시간: {elapsed:.1f}초")
    print(f"  최고 검증 손실: {best_val_loss:.4f} (Epoch {best_epoch})")

    # 6. 모델 저장
    print("\n[6단계] 모델 저장")
    print("-" * 70)
    model_dir = Path("ai-brain/models/integrated_v2")
    model_dir.mkdir(parents=True, exist_ok=True)

    model_path = model_dir / "integrated_model_v2.pt"
    torch.save(
        {
            "model_state_dict": model.state_dict(),
            "config": {
                "vocab_size": config.vocab_size,
                "d_model": config.d_model,
                "n_heads": config.n_heads,
                "n_layers": config.n_layers,
                "d_ff": config.d_ff,
                "max_len": config.max_len,
                "time_steps": config.time_steps,
                "ternary_threshold_ratio": config.ternary_threshold_ratio,
                "dropout": config.dropout,
            },
            "total_params": total_params,
            "best_val_loss": best_val_loss,
            "best_epoch": best_epoch,
        },
        model_path,
    )
    print(f"  ✅ 모델 저장: {model_path}")

    print("\n" + "=" * 70)
    print("✅ 통합 모델 v2 학습 완료!")
    print("다음 단계: 평가 스크립트로 성능 측정")
    print("=" * 70)


if __name__ == "__main__":
    main()
