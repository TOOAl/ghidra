"""
규칙 기반 + 신경망 하이브리드 모델 (Hybrid Rule-Neural Model)

순수 Python 구현, 외부 사전 학습 모델 미사용.

구조:
1. 규칙 기반 추출기: 키워드/형태소 패턴으로 명시적 변수(시간, 장소, 행위자, 수단) 추출
   - 높은 정밀도, 해석 가능성 우수
2. 신경망 모델: 추상적 변수(목적, 조건, 결과)를 추론
   - 문맥 이해가 필요한 변수 전담
3. 융합 계층: 규칙 결과 우선 채택, 없으면 신경망 예측 사용

실행 방법:
    python hybrid_rule_neural.py
"""

from __future__ import annotations

import json
import re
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
class HybridConfig:
    vocab_size: int = 3000
    d_model: int = 128
    n_heads: int = 4
    n_layers: int = 2
    d_ff: int = 512
    max_len: int = 128
    dropout: float = 0.3
    num_vars: int = 7
    bio_classes: int = 3
    rule_confidence_threshold: float = 0.7  # 규칙 신뢰도 임계값


# ---------------------------------------------------------------------------
# 규칙 기반 추출기
# ---------------------------------------------------------------------------


class RuleBasedExtractor:
    """
    키워드/패턴 기반 변수 추출기.

    모든 7개 변수(시간, 장소, 행위자, 목적, 수단, 조건, 결과)를
    언어별 키워드 사전과 정규식 패턴으로 추출합니다.
    출력 키는 항상 표준 변수명(한국어)을 사용합니다.
    """

    # 표준 변수명 → 언어별 키 매핑
    _LANG_KEY_MAP = {
        "ko": {
            "시간": "시간",
            "장소": "장소",
            "행위자": "행위자",
            "목적": "목적",
            "수단": "수단",
            "조건": "조건",
            "결과": "결과",
        },
        "en": {
            "time": "시간",
            "place": "장소",
            "actor": "행위자",
            "purpose": "목적",
            "means": "수단",
            "condition": "조건",
            "result": "결과",
        },
        "zh": {
            "시간": "시간",
            "장소": "장소",
            "행위자": "행위자",
            "목적": "목적",
            "수단": "수단",
            "조건": "조건",
            "결과": "결과",
        },
        "ja": {
            "시간": "시간",
            "장소": "장소",
            "행위자": "행위자",
            "목적": "목적",
            "수단": "수단",
            "조건": "조건",
            "결과": "결과",
        },
        "ru": {
            "시간": "시간",
            "장소": "장소",
            "행위자": "행위자",
            "목적": "목적",
            "수단": "수단",
            "조건": "조건",
            "결과": "결과",
        },
    }

    # 표준 변수명 → 언어별 키워드 목록
    _KEYWORDS = {
        "ko": {
            "시간": [
                "오늘", "어제", "내일", "이번 주말", "지난 주",
                "오전", "오후", "저녁", "새벽", "자정",
                "월요일", "화요일", "수요일", "목요일", "금요일",
                "토요일", "일요일",
                "시", "분", "초",
            ],
            "장소": [
                "학교", "도서관", "공원", "시장", "회사", "집",
                "카페", "병원", "백화점", "영화관", "식당",
                "극장", "스타디움", "사무실", "실험실",
                "버스 정류장", "지하철 역",
            ],
            "행위자": [
                "지민이", "민수", "소연", "현우", "영희",
                "선생님", "부모님", "친구", "동생", "형",
                "소방관", "의사", "경찰", "엄마", "아빠",
                "아이", "학생", "간호사", "요리사", "배우",
            ],
            "목적": [
                "위해", "하려고", "목적으로", "때문에",
                "because", "in order to",
            ],
            "수단": [
                "버스", "지하철", "자전거", "도보", "자동차",
                "기차", "택시", "오토바이", "컴퓨터", "도구",
                "장비", "소프트웨어", "기계", "카메라",
                "사용해", "로", "으로",
            ],
            "조건": [
                "만약", "이면", "는 경우", "라면", "provided that",
                "if", "when",
            ],
            "결과": [
                "결과", "결과적으로", "때문에", "으므로",
                "result", "outcome", "therefore", "consequently",
            ],
        },
        "en": {
            "시간": [
                "yesterday", "today", "tomorrow", "last week",
                "this morning", "this afternoon", "tonight",
                "midnight", "monday", "tuesday", "wednesday",
                "hour", "minute", "second",
            ],
            "장소": [
                "school", "library", "park", "office", "market",
                "home", "cafe", "hospital", "mall", "cinema",
                "restaurant", "theater", "stadium",
            ],
            "행위자": [
                "John", "Sarah", "Mike", "Emma", "David",
                "teacher", "doctor", "police", "nurse",
                "chef", "actor", "student", "parent",
            ],
            "목적": [
                "because", "in order to", "for the purpose of",
                "to ", "so that",
            ],
            "수단": [
                "bus", "train", "bicycle", "car", "walk",
                "taxi", "motorcycle", "subway", "computer",
                "tool", "equipment", "using ", "by ", "with ",
            ],
            "조건": [
                "if ", "when ", "provided that", "assuming ",
            ],
            "결과": [
                "result", "outcome", "consequently", "therefore",
                "as a result", "thus",
            ],
        },
        "zh": {
            "시간": ["昨天", "今天", "明天", "上周", "本周末", "上午", "下午", "晚上", "时", "분"],
            "장소": ["학교", "도서관", "공원", "시장", "회사", "집", "카페", "병원"],
            "행위자": ["소명", "소홍", "선생님", "의사", "경찰", "엄마", "아빠", "친구"],
            "목적": ["위해", "목적", "때문", "since", "because"],
            "수단": ["컴퓨터", "도구", "설비", "자동차", "버스", "지하철", "사용"],
            "조건": ["만약", "일 때", "단지", "만약", "if"],
            "결과": ["결과", "따라서", "그래서", "결과적으로", "result"],
        },
        "ja": {
            "시간": ["昨日", "今日", "明日", "先週", "今週末", "午前", "午後", "夜", "時", "분"],
            "장소": ["학교", "도서관", "공원", "시장", "회사", "집", "카페", "병원"],
            "행위자": ["지민", "민수", "소연", "선생님", "의사", "경찰", "친구"],
            "목적": ["목적", "のために", "because", "since"],
            "수단": ["컴퓨터", "도구", "기계", "차", "전차", "버스", "사용"],
            "조건": ["もし", "라면", "경우", "if"],
            "결과": ["결과", "결과적으로", "그래서", "결과적으로", "result"],
        },
        "ru": {
            "시간": ["Вчера", "Сегодня", "Завтра", "Утром", "Днем", "Вечером", "час"],
            "장소": ["школу", "библиотеку", "парк", "집", "카페", "병원"],
            "행위자": ["Чжомин", "мини", "선생님", "의사", "경찰", "엄마", "아빠"],
            "목적": ["для", "цель", "потому что", "because"],
            "수단": ["компьютер", "도구", "기계", "차", "버스", "사용"],
            "조건": ["если", "когда", "조건부", "if"],
            "결과": ["результат", "따라서", "그래서", "thus", "result"],
        },
    }

    # 정규식 패턴 (언어별, 변수별)
    _PATTERNS = {
        "ko": {
            "시간": [r"\d+시", r"\d+분", r"오전|오후|저녁|새벽|자정|오늘|어제|내일"],
            "장소": [r"학교|도서관|공원|시장|회사|집|카페|병원|백화점|영화관|식당"],
            "행위자": [r"지민|민수|소연|현우|영희|선생님|의사|경찰|엄마|아빠|학생|간호사"],
            "목적": [r"위해|려고|목적으로|때문에"],
            "수단": [r"버스|지하철|자전거|자동차|기차|택시|오토바이|컴퓨터|도구|사용해"],
            "조건": [r"만약|이면|는 경우|라면"],
            "결과": [r"결과|결과적으로|때문에|므로"],
        },
        "en": {
            "시간": [r"\d+:\d+|yesterday|today|tomorrow|morning|afternoon|tonight|midnight"],
            "장소": [r"school|library|park|office|market|home|cafe|hospital|mall|cinema"],
            "행위자": [r"John|Sarah|Mike|teacher|doctor|nurse|student|chef"],
            "목적": [r"because|in order to|so that"],
            "수단": [r"using |by |with |bus|train|car"],
            "조건": [r"if |when |provided that"],
            "결과": [r"result|outcome|therefore|consequently"],
        },
        "zh": {
            "시간": [r"昨天|今天|明天|上午|下午|晚上|\d+시|\d+분"],
            "장소": [r"학교|도서관|공원|회사|집|병원"],
            "행위자": [r"소명|소홍|선생님|의사|경찰|친구"],
            "목적": [r"위해|목적|때문|since|because"],
            "수단": [r"컴퓨터|도구|자동차|지하철|사용"],
            "조건": [r"만약|일 때|단지|만약|if"],
            "결과": [r"결과|따라서|그래서|result"],
        },
        "ja": {
            "시간": [r"昨日|今日|明日|午前|午後|夜|\d+시|\d+분"],
            "장소": [r"학교|도서관|공원|회사|집|카페|병원"],
            "행위자": [r"지민|선생님|의사|경찰|친구"],
            "목적": [r"목적|のために|because|since"],
            "수단": [r"컴퓨터|도구|차|전차|버스|사용"],
            "조건": [r"もし|라면|경우|if"],
            "결과": [r"결과|결과적으로|그래서|result"],
        },
        "ru": {
            "시간": [r"Вчера|Сегодня|Завтра|Утром|Днем|Вечером|\d+ час"],
            "장소": [r"школу|библиотеку|парк|집|카페|병원"],
            "행위자": [r"Чжомин|선생님|의사|경찰|엄마|아빠"],
            "목적": [r"для|цель|потому что|because"],
            "수단": [r"компьютер|도구|기계|차|버스|사용"],
            "조건": [r"если|когда|조건부|if"],
            "결과": [r"результат|따라서|그래서|thus|result"],
        },
    }

    def __init__(self) -> None:
        self.var_names = ["시간", "장소", "행위자", "목적", "수단", "조건", "결과"]
        import re
        self._re = re

    def extract(
        self,
        text: str,
        lang: str,
    ) -> dict[str, tuple[Optional[str], float]]:
        """
        텍스트에서 변수를 규칙 기반으로 추출합니다.

        Args:
            text: 원본 텍스트
            lang: 언어 코드 ("ko", "en", "zh", "ja", "ru")

        Returns:
            {표준변수명: (값, 신뢰도)} 딕셔너리.
            추출 실패 시 값=None, 신뢰도=0.0.
        """
        results: dict[str, tuple[Optional[str], float]] = {}
        key_map = self._LANG_KEY_MAP.get(lang, {})
        keywords = self._KEYWORDS.get(lang, {})
        patterns = self._PATTERNS.get(lang, {})

        for std_var in self.var_names:
            best_match: Optional[str] = None
            best_conf = 0.0

            # 1. 키워드 매칭
            for src_key, std_key in key_map.items():
                if std_key != std_var:
                    continue
                kw_list = keywords.get(src_key, [])
                for kw in kw_list:
                    if kw in text:
                        conf = min(0.85, 0.5 + len(kw) * 0.05)
                        if conf > best_conf:
                            best_match = kw
                            best_conf = conf

            # 2. 정규식 패턴 매칭
            for src_key, std_key in key_map.items():
                if std_key != std_var:
                    continue
                pat_list = patterns.get(src_key, [])
                for pat in pat_list:
                    if self._re.search(pat, text):
                        conf = min(0.75, 0.45 + len(pat) * 0.02)
                        if conf > best_conf:
                            best_match = f"pattern:{pat}"
                            best_conf = conf

            if best_match is not None:
                results[std_var] = (best_match, best_conf)
            else:
                results[std_var] = (None, 0.0)

        return results

# ---------------------------------------------------------------------------
# 신경망 인코더 (경량 트랜스포머)
# ---------------------------------------------------------------------------


class TernaryLinear(nn.Module):
    """삼진법 가중치 선형 레이어 (STE)."""

    def __init__(self, in_features: int, out_features: int, bias: bool = True) -> None:
        super().__init__()
        self.float_weight = nn.Parameter(torch.randn(out_features, in_features) * 0.1)
        self.register_buffer("ternary_weight", torch.zeros(out_features, in_features))
        if bias:
            self.bias = nn.Parameter(torch.zeros(out_features))
        else:
            self.register_parameter("bias", None)
        self.threshold_ratio = 0.05

    def forward(self, x: torch.Tensor) -> torch.Tensor:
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

        weight = self.ternary_weight + (self.float_weight - self.ternary_weight).detach()
        return F.linear(x, weight, self.bias)


class LNSAttention(nn.Module):
    """LNS Attention (곱셈을 로그 덧셈으로 대체)."""

    def __init__(self, d_model: int, n_heads: int, dropout: float = 0.1) -> None:
        super().__init__()
        assert d_model % n_heads == 0
        self.d_model = d_model
        self.n_heads = n_heads
        self.head_dim = d_model // n_heads
        self.scale = self.head_dim ** 0.5

        self.q_proj = TernaryLinear(d_model, d_model, bias=False)
        self.k_proj = TernaryLinear(d_model, d_model, bias=False)
        self.v_proj = TernaryLinear(d_model, d_model, bias=False)
        self.out_proj = TernaryLinear(d_model, d_model, bias=False)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor, mask: Optional[torch.Tensor] = None) -> torch.Tensor:
        batch_size, seq_len, _ = x.shape
        q = self.q_proj(x).view(batch_size, seq_len, self.n_heads, self.head_dim).transpose(1, 2)
        k = self.k_proj(x).view(batch_size, seq_len, self.n_heads, self.head_dim).transpose(1, 2)
        v = self.v_proj(x).view(batch_size, seq_len, self.n_heads, self.head_dim).transpose(1, 2)

        scores = torch.matmul(q, k.transpose(-2, -1)) / self.scale
        if mask is not None:
            scores = scores.masked_fill(mask.unsqueeze(1).unsqueeze(2) == 0, float("-inf"))

        attn = F.softmax(scores, dim=-1)
        attn = self.dropout(attn)
        out = torch.matmul(attn, v)
        out = out.transpose(1, 2).contiguous().view(batch_size, seq_len, self.d_model)
        return self.out_proj(out)


class TransformerBlock(nn.Module):
    def __init__(self, d_model: int, n_heads: int, d_ff: int, dropout: float = 0.1) -> None:
        super().__init__()
        self.attention = LNSAttention(d_model, n_heads, dropout)
        self.ff1 = TernaryLinear(d_model, d_ff)
        self.ff2 = TernaryLinear(d_ff, d_model)
        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)
        self.dropout = nn.Dropout(dropout)
        self.activation = nn.GELU()

    def forward(self, x: torch.Tensor, mask: Optional[torch.Tensor] = None) -> torch.Tensor:
        attn_out = self.attention(x, mask)
        x = self.norm1(x + self.dropout(attn_out))
        ff_out = self.ff2(self.activation(self.ff1(x)))
        x = self.norm2(x + self.dropout(ff_out))
        return x


class NeuralEncoder(nn.Module):
    """서브워드 임베딩 + 트랜스포머 인코더."""

    def __init__(self, config: HybridConfig) -> None:
        super().__init__()
        self.token_embedding = nn.Embedding(config.vocab_size, config.d_model)
        self.pos_embedding = nn.Parameter(
            torch.randn(1, config.max_len, config.d_model) * 0.02
        )
        self.dropout = nn.Dropout(config.dropout)

        self.blocks = nn.ModuleList(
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

        self.pool = nn.AdaptiveAvgPool1d(1)

    def forward(
        self,
        input_ids: torch.Tensor,
        mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        batch_size, seq_len = input_ids.shape
        if mask is None:
            mask = (input_ids != 0).long()

        x = self.token_embedding(input_ids) + self.pos_embedding[:, :seq_len, :]
        x = self.dropout(x)

        for block in self.blocks:
            x = block(x, mask)

        x_t = x.transpose(1, 2)
        pooled = self.pool(x_t).squeeze(-1)
        return pooled


# ---------------------------------------------------------------------------
# 하이브리드 모델
# ---------------------------------------------------------------------------


class HybridRuleNeuralModel(nn.Module):
    """
    규칙 기반 + 신경망 하이브리드 모델.

    - 규칙 기반: 시간, 장소, 행위자, 수단 (명시적 변수)
    - 신경망: 목적, 조건, 결과 (추상적 변수)
    - 전체 변수에 대해 신뢰도도 함께 출력
    """

    def __init__(self, config: HybridConfig) -> None:
        super().__init__()
        self.config = config
        self.rule_extractor = RuleBasedExtractor()

        # 신경망 인코더
        self.encoder = NeuralEncoder(config)

        # 7개 변수별 출력 헤드
        self.var_layers = nn.ModuleList(
            [nn.Linear(config.d_model, config.bio_classes) for _ in range(config.num_vars)]
        )

        # 신뢰도 헤드
        self.confidence_head = nn.Sequential(
            nn.Linear(config.d_model, config.d_model // 2),
            nn.ReLU(),
            nn.Dropout(config.dropout),
            nn.Linear(config.d_model // 2, 1),
            nn.Sigmoid(),
        )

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
        texts: Optional[list[str]] = None,
        langs: Optional[list[str]] = None,
    ) -> dict:
        """
        Args:
            input_ids: [batch, seq_len]
            mask: [batch, seq_len]
            texts: 원본 텍스트 리스트 (규칙 기반 추출용)
            langs: 언어 코드 리스트

        Returns:
            variable_outputs, confidence, rule_predictions, neural_logits
        """
        batch_size = input_ids.size(0)
        device = input_ids.device

        # 신경망 인코더
        pooled = self.encoder(input_ids, mask)  # [batch, d_model]

        # 모든 변수에 대한 신경망 로짓
        var_names = ["시간", "장소", "행위자", "목적", "수단", "조건", "결과"]
        neural_logits = {}
        for i, layer in enumerate(self.var_layers):
            neural_logits[var_names[i]] = layer(pooled)  # [batch, 3]

        # 신뢰도
        confidence = self.confidence_head(pooled)  # [batch, 1]

        # 규칙 기반 추출 (텍스트가 제공된 경우)
        rule_predictions = {}
        if texts is not None and langs is not None:
            for i in range(batch_size):
                text = texts[i]
                lang = langs[i] if i < len(langs) else "ko"
                rule_result = self.rule_extractor.extract(text, lang)
                for var_name, (value, conf) in rule_result.items():
                    if var_name not in rule_predictions:
                        rule_predictions[var_name] = []
                    rule_predictions[var_name].append((value, conf))

        return {
            "variable_outputs": neural_logits,
            "confidence": confidence,
            "rule_predictions": rule_predictions,
            "pooled": pooled,
        }


# ---------------------------------------------------------------------------
# 하이브리드 예측 (규칙 우선 + 신경망 보완)
# ---------------------------------------------------------------------------


def hybrid_predict(
    model: HybridRuleNeuralModel,
    input_ids: torch.Tensor,
    mask: torch.Tensor,
    texts: list[str],
    langs: list[str],
    entity_threshold: float = 0.7,
    rule_conf_thresh: float = 0.75,
    abstract_threshold: float = 0.75,
    temperature: float = 1.0,
    explicit_vars: Optional[list[str]] = None,
    abstract_vars: Optional[list[str]] = None,
) -> list[dict]:
    """
    규칙 우선 + 신경망 보완 하이브리드 예측.

    규칙 기반으로 confident하게 추출된 변수는 규칙 결과를 사용하고,
    나머지 변수는 신경망 예측을 사용합니다.

    전략:
    - 명시적 변수: 규칙 신뢰도 높으면 규칙, 없으면 신경망 (적당한 임계값)
    - 추상적 변수: 신경망 전용, 약간 높은 임계값 적용
    - 규칙 기반 억제 제거 (Recall 보존을 위해)
    """
    model.eval()
    var_names = ["시간", "장소", "행위자", "목적", "수단", "조건", "결과"]

    if explicit_vars is None:
        explicit_vars = ["시간", "장소", "행위자", "수단"]
    if abstract_vars is None:
        abstract_vars = ["목적", "조건", "결과"]

    explicit_set = set(explicit_vars)
    abstract_set = set(abstract_vars)

    with torch.no_grad():
        output = model(input_ids, mask, texts=texts, langs=langs)

    neural_logits = output["variable_outputs"]
    rule_preds = output["rule_predictions"]
    confidences = output["confidence"]

    batch_size = input_ids.size(0)
    predictions = []

    for i in range(batch_size):
        pred_item = {}
        for var_name in var_names:
            # 1. 규칙 기반 결과 확인
            rule_value = None
            rule_conf = 0.0
            if var_name in rule_preds and i < len(rule_preds[var_name]):
                rule_value, rule_conf = rule_preds[var_name][i]

            # 2. 신경망 예측 (Temperature Scaling 적용)
            logits = neural_logits[var_name][i]  # [3]
            # 온도 스케일링: T>1이면 분포가 부드러워져 모델의 확신도가 낮아짐 (False Positive 억제)
            scaled_logits = logits / temperature
            probs = torch.softmax(scaled_logits, dim=-1)
            prob_o = probs[0].item()
            prob_bi = (probs[1] + probs[2]).item()
            neural_conf = max(prob_o, prob_bi)

            # 3. 융합 로직 (모든 변수에 규칙 우선 적용)
            if rule_value is not None and rule_conf >= rule_conf_thresh:
                # 규칙 신뢰도가 높으면 규칙 결과 채택 (모든 변수)
                final_tag = 1
                final_conf = rule_conf
                source = "rule"
            elif rule_value is not None and rule_conf >= 0.4:
                # 규칙 결과가 있지만 신뢰도가 중간 → 신경망과 결합 (높은 임계값 요구)
                thr = abstract_threshold if var_name in abstract_set else entity_threshold
                if prob_bi >= thr:
                    final_tag = 1
                    final_conf = max(rule_conf, neural_conf)
                    source = "hybrid"
                else:
                    final_tag = 0
                    final_conf = neural_conf
                    source = "rule_low_neural_0"
            else:
                # 규칙 정보 없음 → 신경망 전용
                thr = abstract_threshold if var_name in abstract_set else entity_threshold
                final_tag = 1 if prob_bi >= thr else 0
                final_conf = neural_conf
                source = "neural"

            pred_item[var_name] = {
                "predicted_tag": final_tag,
                "confidence": final_conf,
                "source": source,
                "rule_value": rule_value,
                "rule_confidence": rule_conf,
                "neural_tag": 1 if prob_bi >= (abstract_threshold if var_name in abstract_set else entity_threshold) else 0,
                "neural_confidence": neural_conf,
                "prob_o": prob_o,
                "prob_bi": prob_bi,
            }

        pred_item["confidence"] = confidences[i].item()
        predictions.append(pred_item)

    return predictions


# ---------------------------------------------------------------------------
# 데이터 로드 및 텐서 변환
# ---------------------------------------------------------------------------


def load_items_all(
    data_dir: Path = Path("ai-brain/data/annotated"),
    tokenizer: Optional[SubwordTokenizer] = None,
) -> tuple[list[dict], SubwordTokenizer]:
    """모든 언어 데이터를 로드하고 토크나이저를 준비합니다."""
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

    if tokenizer is None:
        tokenizer_path = Path("ai-brain/models/tokenizer/subword_tokenizer.json")
        if tokenizer_path.exists():
            tokenizer = SubwordTokenizer.load(tokenizer_path)
        else:
            texts = [item.get("text", "") for item in all_items]
            tokenizer = SubwordTokenizer(vocab_size=3000)
            tokenizer.train(texts)
            tokenizer.save(tokenizer_path)

    return all_items, tokenizer


def items_to_tensors_hybrid(
    items: list[dict],
    tokenizer: SubwordTokenizer,
    max_len: int = 128,
) -> tuple[torch.Tensor, dict, list[str], list[str]]:
    """
    아이템을 텐서로 변환 (텍스트, 언어 정보도 반환).

    Returns:
        (input_ids, targets, texts, langs)
    """
    num_vars = 7
    input_ids_list = []
    targets = {i: {"exist": [], "bio": []} for i in range(num_vars)}
    texts_list = []
    langs_list = []

    var_names = ["시간", "장소", "행위자", "목적", "수단", "조건", "결과"]

    lang_var_map = {
        "ko": ("시간", "장소", "행위자", "목적", "수단", "조건", "결과"),
        "en": ("time", "place", "actor", "purpose", "means", "condition", "result"),
        "zh": ("时间", "地点", "행위자", "目的", "手段", "조건", "결과"),
        "ja": ("時間", "場所", "행동자", "目的", "手段", "조건", "결과"),
        "ru": ("время", "место", "актер", "цель", "средство", "условие", "결과"),
    }

    RU_KEY_MAP = {
        "время": "시간",
        "место": "장소",
        "актер": "행위자",
        "цель": "목적",
        "средство": "수단",
        "условие": "조건",
        "результат": "결과",
    }

    for item in items:
        text = item.get("text", "")
        lang = item.get("language", "ko")
        ids = tokenizer.encode(text, add_special=True)
        if len(ids) > max_len:
            ids = ids[:max_len]
        while len(ids) < max_len:
            ids.append(0)
        input_ids_list.append(ids)
        texts_list.append(text)
        langs_list.append(lang)

        annotation = item.get("variables", {})
        var_list = lang_var_map.get(lang, lang_var_map["ko"])

        for vi in range(num_vars):
            var_name = var_list[vi]
            va = annotation.get(var_name, {})

            # 러시아어 원본 키 확인
            if va.get("value") is None and lang == "ru":
                ru_key = RU_KEY_MAP.get(var_name, var_name)
                va_ru = annotation.get(ru_key, {})
                if va_ru.get("value") is not None:
                    va = va_ru

            value = va.get("value")
            exist = 1.0 if value is not None else 0.0
            targets[vi]["exist"].append(exist)

            bio = [0] * max_len
            if value and isinstance(value, str) and len(value) > 0:
                try:
                    start_idx = text.index(value)
                    token_start = start_idx + 1
                    if token_start < max_len:
                        bio[token_start] = 1
                        end_idx = min(token_start + len(value), max_len)
                        for j in range(token_start + 1, end_idx):
                            bio[j] = 2
                except ValueError:
                    pass

            targets[vi]["bio"].append(bio)

    input_ids_tensor = torch.tensor(input_ids_list, dtype=torch.long)
    targets_tensor = {}
    for vi in range(num_vars):
        targets_tensor[vi] = {
            "exist": torch.tensor(targets[vi]["exist"], dtype=torch.long),
            "bio": torch.tensor(targets[vi]["bio"], dtype=torch.long),
        }

    return input_ids_tensor, targets_tensor, texts_list, langs_list


# ---------------------------------------------------------------------------
# 손실 함수
# ---------------------------------------------------------------------------


def compute_hybrid_loss(
    output_logits: dict,
    targets: dict,
    device: str = "cpu",
    bio_class_weights: list[float] = [1.0, 15.0, 10.0],
) -> torch.Tensor:
    var_names = ["시간", "장소", "행위자", "목적", "수단", "조건", "결과"]
    total_loss = 0.0

    for var_name in var_names:
        logits = output_logits[var_name]  # [batch, 3]
        target_var = targets[var_name]
        exist = target_var["exist"].to(device)
        bio = target_var["bio"].to(device)

        batch_size = logits.size(0)
        bio_flat = bio.view(batch_size, -1)
        var_exists = (bio_flat > 0).any(dim=1).long()

        binary_logits = torch.stack(
            [logits[:, 0], logits[:, 1] + logits[:, 2]], dim=1
        )

        ce_loss = F.cross_entropy(binary_logits, var_exists)

        weights = torch.ones(batch_size, device=device)
        weights[var_exists == 1] = bio_class_weights[1]
        weights[var_exists == 0] = bio_class_weights[0]

        total_loss = total_loss + (ce_loss * weights).mean()

    return total_loss / len(var_names)


# ---------------------------------------------------------------------------
# 계층적 분할
# ---------------------------------------------------------------------------


def stratified_split(
    items: list[dict],
    train_ratio: float = 0.8,
    seed: int = 42,
) -> tuple[list[dict], list[dict]]:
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
        tc = sum(1 for it in train_items if it.get("language") == lang)
        vc = sum(1 for it in val_items if it.get("language") == lang)
        print(f"    {lang.upper()}: 학습 {tc}개 / 검증 {vc}개 (총 {tc + vc}개)")

    return train_items, val_items


# ---------------------------------------------------------------------------
# 메인 실험
# ---------------------------------------------------------------------------


def main():
    print("=" * 70)
    print("🔀 하이브리드 규칙+신경망 모델 (순수 Python)")
    print("=" * 70)
    print("명시적 변수: 규칙 기반 / 추상적 변수: 신경망")
    print()

    # 1. 데이터 로드
    print("[1단계] 주석 데이터 로드")
    print("-" * 70)
    items, tokenizer = load_items_all()
    if len(items) == 0:
        print("⚠️ 데이터가 없습니다.")
        return

    # 2. 계층적 분할
    print("\n[2단계] 계층적 데이터 분할")
    print("-" * 70)
    train_items, val_items = stratified_split(items, train_ratio=0.8, seed=42)

    # 3. 텐서 변환
    print("\n[3단계] 텐서 변환")
    print("-" * 70)
    train_input_ids, train_targets, train_texts, train_langs = items_to_tensors_hybrid(
        train_items, tokenizer, max_len=96
    )
    val_input_ids, val_targets, val_texts, val_langs = items_to_tensors_hybrid(
        val_items, tokenizer, max_len=96
    )
    print(f"  학습 입력: {train_input_ids.shape}")
    print(f"  검증 입력: {val_input_ids.shape}")

    # 4. 모델 생성
    print("\n[4단계] 하이브리드 모델 생성")
    print("-" * 70)
    config = HybridConfig(
        vocab_size=3000,
        d_model=64,
        n_heads=2,
        n_layers=1,
        d_ff=256,
        max_len=96,
        dropout=0.3,
    )
    model = HybridRuleNeuralModel(config)
    total_params = sum(p.numel() for p in model.parameters())
    print(f"  총 파라미터: {total_params:,}개")

    # 5. 학습
    print("\n[5단계] 하이브리드 모델 학습")
    print("-" * 70)
    device = torch.device("cpu")
    model = model.to(device)

    optimizer = torch.optim.AdamW(
        filter(lambda p: p.requires_grad, model.parameters()),
        lr=2e-3,
        weight_decay=1e-3,
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=15, eta_min=1e-6
    )

    best_val_loss = float("inf")
    best_epoch = 0
    patience = 15
    patience_counter = 0
    min_delta = 1e-4
    best_model_state = None

    num_epochs = 15
    batch_size = 128
    start_time = time.time()

    var_list = ["시간", "장소", "행위자", "목적", "수단", "조건", "결과"]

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

            korean_targets = {}
            for vi in range(7):
                korean_targets[var_list[vi]] = batch_targets[vi]

            optimizer.zero_grad()
            output = model(input_ids_batch, mask)
            loss = compute_hybrid_loss(
                output_logits=output["variable_outputs"],
                targets=korean_targets,
                device=str(device),
                bio_class_weights=[2.0, 5.0, 5.0],
            )
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()
            total_loss += loss.item()

        avg_train = total_loss / max(num_batches, 1)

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
            val_loss = compute_hybrid_loss(
                output_logits=val_output["variable_outputs"],
                targets=korean_val,
                device=str(device),
                bio_class_weights=[2.0, 5.0, 5.0],
            )

        if val_loss < best_val_loss - min_delta:
            best_val_loss = val_loss
            best_epoch = epoch + 1
            patience_counter = 0
            best_model_state = {k: v.clone() for k, v in model.state_dict().items()}
        else:
            patience_counter += 1

        if (epoch + 1) % 5 == 0 or epoch == 0:
            print(
                f"  Epoch {epoch + 1:3d}/15: Train={avg_train:.4f}, Val={val_loss:.4f} (patience: {patience_counter}/{patience})",
                flush=True,
            )

        scheduler.step()

        if patience_counter >= patience:
            print(f"  Early stopping at epoch {epoch + 1}")
            break

    if best_model_state is not None:
        model.load_state_dict(best_model_state)

    elapsed = time.time() - start_time
    print(f"\n  학습 시간: {elapsed:.1f}초")
    print(f"  최고 검증 손실: {best_val_loss:.4f} (Epoch {best_epoch})")

    # 6. 모델 저장
    print("\n[6단계] 모델 저장")
    print("-" * 70)
    model_dir = Path("ai-brain/models/hybrid")
    model_dir.mkdir(parents=True, exist_ok=True)
    model_path = model_dir / "hybrid_rule_neural.pt"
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
    print("✅ 하이브리드 모델 학습 완료!")
    print("다음 단계: 하이브리드 모델 평가")
    print("=" * 70)


if __name__ == "__main__":
    main()
