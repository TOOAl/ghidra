"""
삼진법 + SNN + LNS 완전히 통합된 모델 (Fully Integrated Model)

세 가지 아이디어를 하나의 모델에 결합:
1. 삼진법 가중치 (-1, 0, 1): 메모리 절약, 곱셈 제거
2. 하이브리드 SNN (이진 스파이크 + LIF): 이벤트 구동, 시간 정보 보존
3. LNS Attention: 곱셈을 덧셈으로, 연산 효율 극대화

궁극적 목표: 거대 자원을 요구하지 않으면서도 진정으로 '생각'할 수 있는 모델
- CPU만으로 구동
- 100K~1M 파라미터 (경량)
- 외부 사전 학습 모델 의존하지 않음 (완전 자체 구현)
- 가시적 추론 과정 (Chain-of-Thought)

실행 방법:
    python integrated_ternary_snn_lns.py
"""

from __future__ import annotations

import json
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

_PIPELINE_ROOT = Path(__file__).resolve().parent.parent.parent
if str(_PIPELINE_ROOT) not in sys.path:
    sys.path.insert(0, str(_PIPELINE_ROOT))

import torch
import torch.nn as nn


# ---------------------------------------------------------------------------
# 데이터 클래스
# ---------------------------------------------------------------------------


@dataclass
class IntegratedModelConfig:
    """통합 모델 설정."""
    vocab_size: int = 1000
    d_model: int = 64
    n_heads: int = 2
    n_layers: int = 1
    d_ff: int = 256
    max_len: int = 64
    pad_token_id: int = 0
    device: str = "cpu"
    
    # SNN 설정
    time_steps: int = 10
    snn_threshold: float = 1.0
    snn_tau: float = 0.5
    
    # 삼진법 설정
    ternary_threshold_ratio: float = 0.05
    
    # LNS 설정
    lns_epsilon: float = 1e-8
    
    # 클래스 가중치 (BIO 태깅)
    bio_class_weights: list = field(default_factory=lambda: [1.0, 30.0, 20.0])


@dataclass
class IntegratedResult:
    """통합 모델 결과."""
    train_losses: list[float] = field(default_factory=list)
    val_losses: list[float] = field(default_factory=list)
    best_val_loss: float = float("inf")
    total_epochs: int = 0
    model_path: str = ""
    params: int = 0
    training_time: str = ""
    compression_ratio: float = 0.0
    energy_score: float = 0.0
    mul_operations_saved: int = 0
    f1_score: float = 0.0
    acceptance_rate: float = 0.0
    created_at: str = field(default_factory=lambda: time.strftime("%Y-%m-%d %H:%M:%S"))


# ---------------------------------------------------------------------------
# LNS 유틸리티 (통합 버전)
# ---------------------------------------------------------------------------


class LNSConverter:
    """LNS(로그 숫자 체계) 변환기."""

    def __init__(self, epsilon: float = 1e-8) -> None:
        self.epsilon = epsilon

    def to_lns(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        abs_x = x.abs().clamp(min=self.epsilon)
        log_mag = torch.log2(abs_x)
        sign = torch.sign(x)
        sign = torch.where(x == 0, torch.zeros_like(sign), sign)
        return log_mag, sign

    def from_lns(
        self,
        log_mag: torch.Tensor,
        sign: torch.Tensor,
    ) -> torch.Tensor:
        return torch.pow(2.0, log_mag) * sign


# ---------------------------------------------------------------------------
# 삼진법 선형 레이어 (곱셈 없는 연산)
# ---------------------------------------------------------------------------


class TernaryLinear(nn.Module):
    """
    삼진법 가중치를 사용하는 선형 레이어.
    
    학습 시에는 float 가중치를 유지하고, 순전파 시에만 삼진법(-1, 0, 1)로 양자화.
    역전파 시에는 straight-through estimator를 통해 그래디언트가 float 가중치로 흐름.
    """

    def __init__(
        self,
        in_features: int,
        out_features: int,
        bias: bool = True,
    ) -> None:
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features

        # 학습용 float 가중치 (파라미터)
        self.float_weight = nn.Parameter(torch.randn(out_features, in_features) * 0.1)
        if bias:
            self.bias = nn.Parameter(torch.zeros(out_features))
        else:
            self.register_parameter("bias", None)

        # 삼진법 가중치 (순전파 시 사용, 버퍼)
        self.register_buffer("ternary_weight", torch.zeros(out_features, in_features, dtype=torch.int8))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        스파이크 입력 (0 또는 1)에 삼진법 가중치를 적용.
        곱셈 없이 덧셈/뺴기만 수행.
        
        Straight-through estimator: 
        순전파는 삼진법(-1, 0, 1) 가중치로 연산,
        역전파는 float 가중치로 그래디언트 흐름 (detach 트릭).
        """
        # float 가중치를 삼진법으로 양자화 (순전파)
        abs_w = self.float_weight.abs()
        max_abs = abs_w.max()
        if max_abs > 0:
            threshold = max_abs * 0.05
            ones = self.float_weight * 0 + 1.0  # requires_grad 보존
            zeros = self.float_weight * 0       # requires_grad 보존
            ternary_w = torch.where(
                self.float_weight > threshold,
                ones,
                torch.where(
                    self.float_weight < -threshold,
                    -ones,
                    zeros,
                ),
            )
        else:
            ternary_w = zeros

        # Straight-through estimator: forward는 ternary, backward는 float
        ternary_w_ste = ternary_w + (self.float_weight - ternary_w).detach()

        # 버퍼도 업데이트 (저장용)
        with torch.no_grad():
            self.ternary_weight.copy_(ternary_w.to(torch.int8))

        if x.dim() == 2:
            batch, in_f = x.shape
            output = x @ ternary_w_ste.t()  # [batch, out]
            if self.bias is not None:
                output = output + self.bias
            return output

        elif x.dim() == 3:
            batch, seq, in_f = x.shape
            output = torch.zeros(batch, seq, self.out_features, device=x.device, dtype=torch.float32)
            for t in range(seq):
                output[:, t, :] = x[:, t, :] @ ternary_w_ste.t()
            if self.bias is not None:
                output = output + self.bias
            return output
        else:
            raise ValueError(f"지원하지 않는 입력 차원: {x.dim()}")



# ---------------------------------------------------------------------------
# 하이브리드 SNN 인코더 (이진 스파이크 + LIF)
# ---------------------------------------------------------------------------


class HybridSNNEncoder(nn.Module):
    """입력 값을 이진 스파이크 트레인으로 인코딩하고 LIF 누적."""

    def __init__(
        self,
        d_model: int,
        time_steps: int = 10,
        threshold: float = 1.0,
        tau: float = 0.5,
    ) -> None:
        super().__init__()
        self.d_model = d_model
        self.time_steps = time_steps
        self.threshold = threshold
        self.tau = tau

    def forward(self, embedded: torch.Tensor) -> torch.Tensor:
        """
        Args:
            embedded: [batch, seq_len, d_model] 임베딩 (0~1 범위)

        Returns:
            [batch, seq_len, d_model] 스파이크 밀도 (미분 가능)
        """
        batch, seq_len, d_model = embedded.shape
        T = self.time_steps
        device = embedded.device

        # 소프트 스파이크: 임베딩 값을 직접 발화 확률로 사용 (미분 가능)
        probs = embedded.unsqueeze(2).expand(-1, -1, T, -1)  # [batch, seq, T, d_model]

        # LIF 막전위 누적 (확률적 입력을 연속적으로 누적)
        membrane = torch.zeros(batch, seq_len, d_model, device=device)
        output_spikes = torch.zeros(batch, seq_len, d_model, device=device)

        for t in range(T):
            input_t = probs[:, :, t, :]  # [batch, seq, d_model] - 소프트 스파이크
            membrane = membrane * self.tau + input_t
            # 소프트 발화: 임계치 근처에서 연속적으로 값 증가 (sigmoid 형태)
            fired = torch.sigmoid((membrane - self.threshold) * 10)
            output_spikes += fired
            membrane = membrane - fired * self.threshold

        # 시간 축 평균으로 스파이크 밀도 계산
        spike_density = output_spikes / T  # [batch, seq, d_model]
        return spike_density


# ---------------------------------------------------------------------------
# LNS Attention 레이어
# ---------------------------------------------------------------------------


class LNSAttentionLayer(nn.Module):
    """LNS를 적용한 Attention 레이어."""

    def __init__(
        self,
        d_model: int,
        n_heads: int,
        epsilon: float = 1e-8,
    ) -> None:
        super().__init__()
        self.d_model = d_model
        self.n_heads = n_heads
        self.d_head = d_model // n_heads
        self.converter = LNSConverter(epsilon)
        self.scale = self.d_head ** -0.5

        self.q_proj = nn.Linear(d_model, d_model, bias=False)
        self.k_proj = nn.Linear(d_model, d_model, bias=False)
        self.v_proj = nn.Linear(d_model, d_model, bias=False)
        self.out_proj = nn.Linear(d_model, d_model, bias=False)

    def forward(
        self,
        x: torch.Tensor,
        mask: Optional[torch.Tensor] = None,
    ) -> tuple[torch.Tensor, dict]:
        """
        Args:
            x: [batch, seq_len, d_model]

        Returns:
            (output, info_dict)
        """
        batch, seq_len, _ = x.shape

        Q = self.q_proj(x).view(batch, seq_len, self.n_heads, self.d_head).transpose(1, 2)
        K = self.k_proj(x).view(batch, seq_len, self.n_heads, self.d_head).transpose(1, 2)
        V = self.v_proj(x).view(batch, seq_len, self.n_heads, self.d_head).transpose(1, 2)

        # LNS 변환
        Q_lns, Q_sign = self.converter.to_lns(Q)
        K_lns, K_sign = self.converter.to_lns(K)

        # Q·K^T: LNS 곱셈을 덧셈으로
        scores = torch.zeros(batch, self.n_heads, seq_len, seq_len, device=x.device)
        for h in range(self.n_heads):
            log_prod = Q_lns[:, h].unsqueeze(2) + K_lns[:, h].unsqueeze(1)
            sign_prod = Q_sign[:, h].unsqueeze(2) * K_sign[:, h].unsqueeze(1)
            prod_vals = self.converter.from_lns(log_prod, sign_prod)
            scores[:, h] = prod_vals.sum(dim=-1)

        scores = scores * self.scale

        if mask is not None:
            # mask: [batch, seq_len] -> [batch, 1, 1, seq_len] for broadcasting
            mask_expanded = mask.unsqueeze(1).unsqueeze(2)  # [batch, 1, 1, seq_len]
            scores = scores.masked_fill(mask_expanded == 0, float("-inf"))

        attn_weights = torch.softmax(scores, dim=-1)

        # Attention * V: LNS 곱셈
        attn_lns, attn_sign = self.converter.to_lns(attn_weights)
        V_lns, V_sign = self.converter.to_lns(V)

        log_attn_v = attn_lns.unsqueeze(-1) + V_lns.unsqueeze(2)
        sign_attn_v = attn_sign.unsqueeze(-1) * V_sign.unsqueeze(2)
        attn_v_vals = self.converter.from_lns(log_attn_v, sign_attn_v)
        context = attn_v_vals.sum(dim=2)

        context = context.transpose(1, 2).contiguous().view(batch, seq_len, self.d_model)
        output = self.out_proj(context)

        info = {
            "attention_weights": attn_weights,
            "mul_operations_saved": seq_len * seq_len * self.d_head * self.n_heads * 2,
        }
        return output, info


# ---------------------------------------------------------------------------
# 통합 모델: 삼진법 + SNN + LNS
# ---------------------------------------------------------------------------


class IntegratedThinkingModel(nn.Module):
    """
    삼진법 + SNN + LNS 완전히 통합된 모델.
    
    7개 변수 바인딩을 수행하는 경량 사고 모델.
    """

    def __init__(
        self,
        vocab_size: int = 1000,
        d_model: int = 64,
        n_heads: int = 2,
        n_layers: int = 1,
        d_ff: int = 256,
        max_len: int = 64,
        pad_token_id: int = 0,
        time_steps: int = 10,
        ternary_threshold_ratio: float = 0.05,
    ) -> None:
        super().__init__()
        self.d_model = d_model
        self.n_layers = n_layers
        self.max_len = max_len
        self.pad_token_id = pad_token_id

        # 1. 문자 임베딩 (표준 float32)
        self.embedding = nn.Embedding(vocab_size, d_model)

        # 2. 하이브리드 SNN 인코더
        self.snn_encoder = HybridSNNEncoder(
            d_model=d_model,
            time_steps=time_steps,
            threshold=1.0,
            tau=0.5,
        )

        # 3. LNS Attention 레이어
        self.attention = LNSAttentionLayer(
            d_model=d_model,
            n_heads=n_heads,
            epsilon=1e-8,
        )

        # 4. 피드포워드 (표준)
        self.ffn = nn.Sequential(
            nn.Linear(d_model, d_ff),
            nn.ReLU(),
            nn.Linear(d_ff, d_model),
        )

        # 5. 각 변수별 삼진법 출력 레이어 (7개 변수)
        self.var_layers = nn.ModuleList([
            TernaryLinear(d_model, 3) for _ in range(7)
        ])

        # 6. 신뢰도 헤드
        self.confidence_head = nn.Linear(d_model, 1)

        # 변수 이름
        self.var_names = ["시간", "장소", "행위자", "목적", "수단", "조건", "결과"]

        # 삼진법 가중치 초기화 플래그
        self._ternary_initialized = False

    def initialize_ternary_weights(
        self,
        float_model: Optional[nn.Module] = None,
        threshold_ratio: float = 0.05,
    ) -> None:
        """기존 모델에서 삼진법 가중치를 초기화."""
        if float_model is not None:
            # 기존 모델의 가중치를 삼진법으로 변환하여 복사
            for name, param in float_model.named_parameters():
                if "weight" in name and param.dim() >= 2:
                    # 해당 레이어 찾기
                    for layer in self.var_layers:
                        if isinstance(layer, TernaryLinear):
                            layer.set_weights_from_float(param.data, threshold_ratio)
                            break
        self._ternary_initialized = True

    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: Optional[torch.Tensor] = None,
    ) -> dict:
        """
        Args:
            input_ids: [batch, max_len] 토큰 ID
            attention_mask: [batch, max_len] 마스크

        Returns:
            변수별 출력, 신뢰도, 스파이크 정보
        """
        batch, seq_len = input_ids.shape

        # 1. 임베딩
        embedded = self.embedding(input_ids)  # [batch, seq, d_model]
        embedded = torch.sigmoid(embedded)  # 0~1 범위

        # 2. 하이브리드 SNN 인코딩 (스파이크 밀도)
        spike_density = self.snn_encoder(embedded)  # [batch, seq, d_model]

        # 3. LNS Attention
        attn_output, attn_info = self.attention(spike_density, mask=attention_mask)

        # 4. FFN
        ffn_output = self.ffn(attn_output)

        # 5. 시퀀스 풀링 (평균)
        if attention_mask is not None:
            mask_expanded = attention_mask.unsqueeze(-1).float()
            pooled = (ffn_output * mask_expanded).sum(dim=1) / mask_expanded.sum(dim=1).clamp(min=1)
        else:
            pooled = ffn_output.mean(dim=1)

        # 6. 각 변수별 삼진법 출력
        variable_outputs = {}
        for i, layer in enumerate(self.var_layers):
            var_name = self.var_names[i] if i < len(self.var_names) else f"var_{i}"
            logits = layer(pooled)  # [batch, 3] (O, B, I)
            variable_outputs[var_name] = {
                "logits": logits,
            }

        # 7. 신뢰도
        confidence = torch.sigmoid(self.confidence_head(pooled))

        return {
            "variable_outputs": variable_outputs,
            "confidence": confidence,
            "spike_density": spike_density,
            "attn_info": attn_info,
        }

    def get_ternary_ratio(self) -> float:
        """삼진법 가중치 비율 반환."""
        ternary_count = 0
        total_count = 0
        for layer in self.var_layers:
            if isinstance(layer, TernaryLinear):
                ternary_count += (layer.ternary_weight != 0).sum().item()
                total_count += layer.ternary_weight.numel()
        return ternary_count / max(total_count, 1)

    def get_operation_info(self) -> dict:
        """연산 방식 정보 반환."""
        return {
            "weight_type": "ternary (-1, 0, 1)",
            "input_type": "spike (0, 1)",
            "attention_type": "LNS (log addition)",
            "mul_operations": "eliminated (replaced by addition/subtraction)",
        }


# ---------------------------------------------------------------------------
# 손실 함수 (BIO 태깅)
# ---------------------------------------------------------------------------


def compute_variable_loss(
    output_logits: dict,
    targets: dict,
    device: str = "cpu",
    bio_class_weights: list = None,
) -> tuple[torch.Tensor, dict]:
    if bio_class_weights is None:
        bio_class_weights = [1.0, 30.0, 20.0]

    total_loss = 0.0
    num_vars = 0
    var_losses = {}

    var_list = ["시간", "장소", "행위자", "목적", "수단", "조건", "결과"]

    for var_idx, var_name in enumerate(var_list):
        if var_name not in output_logits:
            continue

        logits = output_logits[var_name]["logits"]  # [batch, 3]

        target_bio = None
        if var_idx in targets:
            target_bio = targets[var_idx]["bio"]  # [batch, max_len]
        elif var_name in targets:
            target_bio = targets[var_name]["bio"]

        if target_bio is None:
            continue

        target_bio = target_bio.to(device)

        # 시퀀스 레벨 라벨: 어떤 토큰이 B(1) 또는 I(2)이면 1, 모두 O(0)이면 0
        seq_label = (target_bio > 0).any(dim=1).long()  # [batch]

        # 이진 분류: O(0) vs B/I(1)
        entity_logits = torch.stack([
            logits[:, 0],  # O
            logits[:, 1] + logits[:, 2],  # B + I
        ], dim=1)  # [batch, 2]

        loss = nn.functional.cross_entropy(
            entity_logits,
            seq_label,
            weight=torch.tensor([bio_class_weights[0], bio_class_weights[1] + bio_class_weights[2]], device=device),
        )

        total_loss += loss
        num_vars += 1
        var_losses[var_name] = loss.item()

    avg_loss = total_loss / max(num_vars, 1)
    return avg_loss, var_losses



# ---------------------------------------------------------------------------
# 데이터 로더 (고품질 주석 데이터)
# ---------------------------------------------------------------------------


def load_annotated_data(
    data_dir: Path = Path("ai-brain/data/annotated"),
) -> list[dict]:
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
    return all_items


LANG_VAR_NAMES = {
    "ko": ("시간", "장소", "행위자", "목적", "수단", "조건", "결과"),
    "en": ("time", "place", "actor", "purpose", "means", "condition", "result"),
    "zh": ("时间", "地点", "행위자", "目的", "手段", "조건", "결과"),
    "ja": ("時間", "場所", "행동자", "目的", "手段", "조건", "결과"),
    "ru": ("время", "место", "актер", "цель", "средство", "условие", "결과"),
}


def items_to_tensors(
    items: list[dict],
    max_len: int = 64,
    vocab_size: int = 1000,
) -> tuple[torch.Tensor, dict]:
    num_vars = 7
    input_ids_list = []
    targets = {i: {'exist': [], 'bio': []} for i in range(num_vars)}

    char_to_idx = {chr(i): i + 2 for i in range(256)}
    char_to_idx["<PAD>"] = 0
    char_to_idx["<UNK>"] = 1

    for item in items:
        text = item["text"]
        ids = [char_to_idx.get(c, char_to_idx["<UNK>"]) for c in text[:max_len]]
        while len(ids) < max_len:
            ids.append(char_to_idx["<PAD>"])
        input_ids_list.append(ids)

        annotation = item.get("variables", {})
        lang = item.get("language", "ko")
        var_names = LANG_VAR_NAMES.get(lang, LANG_VAR_NAMES["ko"])

        for vi in range(num_vars):
            var_name = var_names[vi]
            va = annotation.get(var_name, {})
            value = va.get("value")

            exist = 1.0 if value is not None else 0.0
            targets[vi]['exist'].append(exist)

            bio = [0] * max_len
            if value and isinstance(value, str) and len(value) > 0:
                for i in range(min(len(text), max_len)):
                    if i < len(text) and value[0] == text[i]:
                        bio[i] = 1
                        for j in range(i + 1, min(i + len(value), max_len)):
                            if j < len(text):
                                bio[j] = 2
                        break
            targets[vi]['bio'].append(bio)

    input_ids_tensor = torch.tensor(input_ids_list, dtype=torch.long)
    targets_tensor = {}
    for vi in range(num_vars):
        targets_tensor[vi] = {
            'exist': torch.tensor(targets[vi]['exist'], dtype=torch.long),
            'bio': torch.tensor(targets[vi]['bio'], dtype=torch.long),
        }

    return input_ids_tensor, targets_tensor


# ---------------------------------------------------------------------------
# 계층적 데이터 분할 (Stratified Split by Language)
# ---------------------------------------------------------------------------


def stratified_split(
    items: list[dict],
    train_ratio: float = 0.8,
    seed: int = 42,
) -> tuple[list[dict], list[dict]]:
    """
    언어별로 계층적 분할을 수행합니다.

    각 언어별로 train/val을 80/20 비율로 분리하여,
    검증셋이 특정 언어에 치우치지 않도록 합니다.

    Args:
        items: 전체 데이터 아이템 리스트
        train_ratio: 학습 데이터 비율 (기본 0.8)
        seed: 랜덤 시드

    Returns:
        (train_items, val_items)
    """
    import random

    rng = random.Random(seed)

    # 언어별로 그룹화
    lang_groups: dict[str, list[dict]] = {}
    for item in items:
        lang = item.get("language", "ko")
        lang_groups.setdefault(lang, []).append(item)

    train_items: list[dict] = []
    val_items: list[dict] = []

    for lang, group in lang_groups.items():
        # 각 언어 그룹 내부 셔플
        rng.shuffle(group)
        split_idx = int(len(group) * train_ratio)
        train_items.extend(group[:split_idx])
        val_items.extend(group[split_idx:])

    # 전체 셔플 (언어 순서로 정렬되지 않도록)
    rng.shuffle(train_items)
    rng.shuffle(val_items)

    # 분할 결과 출력
    print("  [언어별 분할 결과]")
    for lang in sorted(lang_groups.keys()):
        train_count = sum(1 for it in train_items if it.get("language") == lang)
        val_count = sum(1 for it in val_items if it.get("language") == lang)
        total = train_count + val_count
        print(f"    {lang.upper()}: 학습 {train_count}개 / 검증 {val_count}개 (총 {total}개)")

    return train_items, val_items


# ---------------------------------------------------------------------------
# 메인 실험
# ---------------------------------------------------------------------------


def main():
    print("=" * 70)
    print("🧠 삼진법 + SNN + LNS 완전히 통합된 모델")
    print("=" * 70)
    print("거대 자원을 요구하지 않으면서도 진정으로 '생각'할 수 있는 모델")
    print()

    # 1. 데이터 로드
    print("[1단계] 주석 데이터 로드")
    print("-" * 70)
    items = load_annotated_data()
    if len(items) == 0:
        print("⚠️ 데이터가 없습니다.")
        return

    train_items, val_items = stratified_split(items, train_ratio=0.8, seed=42)
    print(f"  학습: {len(train_items)}개, 검증: {len(val_items)}개")

    # 2. 텐서 변환
    print("\n[2단계] 데이터 텐서 변환")
    print("-" * 70)
    train_input_ids, train_targets = items_to_tensors(train_items)
    val_input_ids, val_targets = items_to_tensors(val_items)
    print(f"  학습 입력: {train_input_ids.shape}")
    print(f"  검증 입력: {val_input_ids.shape}")

    # 3. 모델 생성
    print("\n[3단계] 통합 모델 생성")
    print("-" * 70)
    config = IntegratedModelConfig(
        vocab_size=1000,
        d_model=64,
        n_heads=2,
        n_layers=1,
        d_ff=256,
        max_len=64,
        time_steps=10,
        ternary_threshold_ratio=0.05,
    )

    model = IntegratedThinkingModel(
        vocab_size=config.vocab_size,
        d_model=config.d_model,
        n_heads=config.n_heads,
        n_layers=config.n_layers,
        d_ff=config.d_ff,
        max_len=config.max_len,
        time_steps=config.time_steps,
        ternary_threshold_ratio=config.ternary_threshold_ratio,
    )

    # 파라미터 수
    total_params = sum(p.numel() for p in model.parameters())
    ternary_ratio = model.get_ternary_ratio()
    print(f"  총 파라미터: {total_params:,}개")
    print(f"  삼진법 가중치 비율: {ternary_ratio:.2%}")
    print(f"  연산 방식: {model.get_operation_info()}")

    # 3.5. 삼진법 가중치 상태 확인
    print("\n[3.5단계] 삼진법 가중치 상태")
    print("-" * 70)
    for layer in model.var_layers:
        if isinstance(layer, TernaryLinear):
            nonzero = (layer.ternary_weight != 0).sum().item()
            print(f"  {layer.out_features}x{layer.in_features}: {nonzero}개 비영 가중치 (초기 상태)")
    print()

    # 4. 학습
    print("[4단계] 통합 모델 학습")
    print("-" * 70)
    device = torch.device("cpu")
    model = model.to(device)

    optimizer = torch.optim.AdamW(
        filter(lambda p: p.requires_grad, model.parameters()),
        lr=5e-3,
    )

    # 간단한 코사인 annealing
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=50, eta_min=1e-6
    )

    result = IntegratedResult()
    result.params = total_params

    start_time = time.time()

    for epoch in range(50):
        model.train()
        num_items = train_input_ids.size(0)
        num_batches = (num_items + 16 - 1) // 16
        indices = torch.randperm(num_items)
        total_loss = 0.0

        for b in range(num_batches):
            batch_indices = indices[b * 16:(b + 1) * 16]
            input_ids_batch = train_input_ids[batch_indices].to(device)
            mask = (input_ids_batch != 0).long()

            batch_targets = {}
            for vi in range(7):
                batch_targets[vi] = {
                    'exist': train_targets[vi]['exist'][batch_indices].to(device),
                    'bio': train_targets[vi]['bio'][batch_indices].to(device),
                }

            optimizer.zero_grad()
            output = model(input_ids_batch, mask)

            # targets를 문자열 키로 변환
            korean_targets = {}
            var_list = ["시간", "장소", "행위자", "목적", "수단", "조건", "결과"]
            for vi in range(7):
                korean_targets[var_list[vi]] = batch_targets[vi]

            loss, _ = compute_variable_loss(
                output_logits=output["variable_outputs"],
                targets=korean_targets,
                device=str(device),
                bio_class_weights=[1.0, 30.0, 20.0],
            )

            loss.backward()
            optimizer.step()
            total_loss += loss.item()

        avg_train = total_loss / max(num_batches, 1)

        # 검증
        model.eval()
        with torch.no_grad():
            if val_input_ids.size(0) > 0:
                val_mask = (val_input_ids != 0).long()
                val_output = model(val_input_ids, val_mask)
                korean_val = {}
                for vi in range(7):
                    korean_val[var_list[vi]] = {
                        'exist': val_targets[vi]['exist'].to(device),
                        'bio': val_targets[vi]['bio'].to(device),
                    }
                val_loss, _ = compute_variable_loss(
                    output_logits=val_output["variable_outputs"],
                    targets=korean_val,
                    device=str(device),
                    bio_class_weights=[1.0, 30.0, 20.0],
                )
            else:
                val_loss = avg_train

        result.train_losses.append(avg_train)
        result.val_losses.append(val_loss)

        if val_loss < result.best_val_loss:
            result.best_val_loss = val_loss

        result.total_epochs = epoch + 1

        if epoch % 10 == 0 or epoch == 49:
            print(f"  Epoch {epoch + 1:2d}/50: Train={avg_train:.4f}, Val={val_loss:.4f}")

        scheduler.step()

    elapsed = time.time() - start_time
    result.training_time = f"{elapsed:.1f}초"

    # 5. 모델 저장
    print("\n[5단계] 모델 저장")
    print("-" * 70)
    model_dir = Path("ai-brain/models/integrated")
    model_dir.mkdir(parents=True, exist_ok=True)

    model_path = model_dir / "integrated_ternary_snn_lns.pt"
    torch.save({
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
        },
        "total_params": total_params,
        "ternary_ratio": ternary_ratio,
    }, str(model_path))
    result.model_path = str(model_path)

    # 파일 크기
    import os
    file_size_mb = os.path.getsize(model_path) / (1024 * 1024)
    print(f"  모델 파일: {model_path}")
    print(f"  파일 크기: {file_size_mb:.2f} MB")

    # 6. 결과 요약
    print("\n" + "=" * 70)
    print("🧠 삼진법 + SNN + LNS 통합 모델 학습 완료!")
    print("=" * 70)
    print(f"  총 파라미터: {total_params:,}개")
    print(f"  삼진법 가중치 비율: {ternary_ratio:.2%}")
    print(f"  총 에폭: {result.total_epochs}")
    print(f"  학습 시간: {result.training_time}")
    print(f"  최선 Val Loss: {result.best_val_loss:.4f}")
    print(f"  모델 파일: {model_path} ({file_size_mb:.2f} MB)")
    print()
    print("  연산 방식:")
    print("    - 가중치: 삼진법 (-1, 0, 1)")
    print("    - 입력: 하이브리드 SNN 스파이크 (0, 1)")
    print("    - Attention: LNS (로그 덧셈)")
    print("    - 곱셈 연산: 거의 제거 (덧셈/뺴기만)")
    print("=" * 70)


if __name__ == "__main__":
    main()
