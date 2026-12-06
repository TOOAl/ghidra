#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
하이브리드 규칙-신경망 추론 전략 모듈.

HybridStrategy는 태스크별로 규칙 기반과 신경망 모델을 우선순위에 따라
조합하여 예측한다.

정책 (사용자 요구사항 반영):
  - 모순 탐지 / 추론 (NLI contradiction 등): 규칙 우선
    (LogicalReasoner.detect_contradictions가 먼저 판정)
  - 문장 유사도 / 대량 처리: 신경망 우선
    (인코더 임베딩 코사인 유사도, 높은 처리량)
  - 기계 독해 QA: 규칙 추출기 우선, 미탐지 시 신경망 span 헤드 보조

순수 Python/PyTorch 구현. 외부 의존 최소화.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional

import torch
import torch.nn.functional as F

from brain_engine.logical_reasoner import LogicalReasoner


@dataclass
class HybridPrediction:
    """하이브리드 예측 결과."""

    label: str
    confidence: float  # 최종 신뢰도 (규칙 conf 또는 보정된 신경망 conf)
    source: str  # "rule" | "neural" | "abstain"
    raw_confidence: float = 0.0  # 보정 전 신경망 신뢰도
    calibrated_confidence: float = 0.0  # 플랫 스케일링 보정 후 신뢰도
    details: dict = field(default_factory=dict)


class HybridStrategy:
    """
    태스크별 규칙 우선 / 신경망 우선 하이브리드 예측 전략.

    Args:
        model: HybridRuleNeuralModel 인스턴스 (nli_head, qa_span_head, encoder,
               rule_extractor, nli_calibrator 보유)
        reasoner: LogicalReasoner 인스턴스 (모순 탐지용)
        nli_conf_threshold: 신경망 NLI 예측을 채택할 최소 보정 신뢰도
        contradiction_conf_threshold: 규칙 모순 탐지 채택 최소 신뢰도
        max_len: 인코더 최대 시퀀스 길이
    """

    def __init__(
        self,
        model,
        reasoner: LogicalReasoner,
        nli_conf_threshold: float = 0.6,
        contradiction_conf_threshold: float = 0.6,
        max_len: int = 128,
    ) -> None:
        self.model = model
        self.reasoner = reasoner
        self.nli_conf_threshold = nli_conf_threshold
        self.contradiction_conf_threshold = contradiction_conf_threshold
        self.max_len = max_len
        self.model.eval()
        self.vocab_size = getattr(model.config, "vocab_size", 3000)

    # ------------------------------------------------------------------
    # 토크나이저 (모델 벤치마크와 동일 문자 기반)
    # ------------------------------------------------------------------

    def _tokenize(self, text: str) -> list[int]:
        ids = []
        for ch in text:
            code = ord(ch)
            if 0xAC00 <= code <= 0xD7AF:  # 한글
                token_id = (code - 0xAC00) % self.vocab_size
            elif 0x4E00 <= code <= 0x9FFF:  # 한자
                token_id = (code - 0x4E00 + 10000) % self.vocab_size
            elif 0x3040 <= code <= 0x30FF:  # 히라가나/카타카나
                token_id = (code - 0x3040 + 20000) % self.vocab_size
            elif code < 128:  # ASCII
                token_id = code % self.vocab_size
            else:
                token_id = 0
            ids.append(token_id)
        return ids or [0]

    def _encode_pair(self, premise: str, hypothesis: str) -> tuple[torch.Tensor, torch.Tensor]:
        """전제+가설 쌍을 인코더 입력 텐서로 변환한다 (토큰 연결)."""
        p_ids = self._tokenize(premise)[: self.max_len // 2]
        h_ids = self._tokenize(hypothesis)[: self.max_len // 2]
        ids = p_ids + h_ids
        if len(ids) > self.max_len:
            ids = ids[: self.max_len]
        mask = [1] * len(ids)
        input_tensor = torch.tensor([ids], dtype=torch.long)
        mask_tensor = torch.tensor([mask], dtype=torch.long)
        return input_tensor, mask_tensor

    def _encode_text(self, text: str) -> tuple[torch.Tensor, torch.Tensor]:
        ids = self._tokenize(text)[: self.max_len]
        mask = [1] * len(ids)
        input_tensor = torch.tensor([ids], dtype=torch.long)
        mask_tensor = torch.tensor([mask], dtype=torch.long)
        return input_tensor, mask_tensor

    # ------------------------------------------------------------------
    # NLI: 문장 함의/추론 (모순 탐지 규칙 우선, 나머지는 신경망)
    # ------------------------------------------------------------------

    def predict_nli(
        self, premise: str, hypothesis: str
    ) -> HybridPrediction:
        """
        NLI 라벨을 예측한다.

        순서:
          1. 규칙 기반 모순 탐지: 모잡이가 confident 하면 "contradiction" (규칙 우선)
          2. 신경망 NLI 헤드 + Platt 보정: calibrated confidence >= 임계치면 해당 라벨
          3. 그 외: "neutral" (기권/낮은 신뢰도)
        """
        # 1단계: 규칙 우선 모순 탐지
        contradictions = self.reasoner.detect_contradictions(
            [premise, hypothesis]
        )
        confident_contradictions = [
            c
            for c in contradictions
            if c.confidence >= self.contradiction_conf_threshold
        ]
        if confident_contradictions:
            rule_conf = max(c.confidence for c in confident_contradictions)
            return HybridPrediction(
                label="contradiction",
                confidence=rule_conf,
                source="rule",
                raw_confidence=rule_conf,
                calibrated_confidence=rule_conf,
                details={
                    "rule_contradictions": len(confident_contradictions),
                    "reason": "규칙 기반 모순 탐지 우선",
                },
            )

        # 2단계: 신경망 NLI 헤드
        input_ids, mask = self._encode_pair(premise, hypothesis)
        with torch.no_grad():
            output = self.model(input_ids, mask)
            logits = output["nli_logits"][0]  # (nli_classes,)
            probs = F.softmax(logits, dim=-1)
            max_prob, pred_idx = torch.max(probs, dim=-1)
            raw_confidence = float(max_prob)
            label = self.model.nli_labels[int(pred_idx)]

        calibrated = self.model.calibrate_nli_confidence(raw_confidence)

        if calibrated >= self.nli_conf_threshold:
            return HybridPrediction(
                label=label,
                confidence=calibrated,
                source="neural",
                raw_confidence=raw_confidence,
                calibrated_confidence=calibrated,
                details={
                    "logits": [float(v) for v in logits],
                    "probs": [float(v) for v in probs],
                },
            )

        # 3단계: 신뢰도 부족 → 중립 기권
        return HybridPrediction(
            label="neutral",
            confidence=calibrated,
            source="abstain",
            raw_confidence=raw_confidence,
            calibrated_confidence=calibrated,
            details={
                "neural_label": label,
                "reason": f"보정 신뢰도 {calibrated:.3f} < 임계치 {self.nli_conf_threshold}",
            },
        )

    # ------------------------------------------------------------------
    # 문장 유사도: 신경망 우선 (인코더 코사인 유사도)
    # ------------------------------------------------------------------

    def predict_similarity(self, a: str, b: str) -> HybridPrediction:
        """
        두 문장의 유사도를 0.0 ~ 1.0로 반환한다.

        신경망 인코더 임베딩 코사인 유사도를 우선 사용한다. 인코더가
        사용 불가능할 때만 규칙 기반 키워드 중첩으로 폴백한다.
        """
        try:
            ids_a = self._tokenize(a)[: self.max_len]
            ids_b = self._tokenize(b)[: self.max_len]
            max_len = max(len(ids_a), len(ids_b))

            def _pad(ids: list[int]) -> tuple[list[int], list[int]]:
                pad = max_len - len(ids)
                return ids + [0] * pad, [1] * len(ids) + [0] * pad

            p_ids, p_mask = _pad(ids_a)
            h_ids, h_mask = _pad(ids_b)
            input_ids = torch.tensor([p_ids, h_ids], dtype=torch.long)
            mask = torch.tensor([p_mask, h_mask], dtype=torch.long)
            with torch.no_grad():
                seq_output = self.model.encoder(
                    input_ids, mask, return_sequence=True
                )
                pooled = seq_output.mean(dim=1)  # (2, d_model)
            va, vb = pooled[0], pooled[1]
            dot = torch.dot(va, vb)
            na = torch.norm(va)
            nb = torch.norm(vb)
            if na == 0 or nb == 0:
                cos = 0.0
            else:
                cos = float(dot / (na * nb))
            score = min(1.0, max(0.0, (cos + 1.0) / 2.0))  # -1~1 → 0~1, float32 오차 방지
            return HybridPrediction(
                label=str(round(score, 4)),
                confidence=score,
                source="neural",
                raw_confidence=score,
                calibrated_confidence=score,
                details={"cosine": cos},
            )
        except Exception:  # 인코더 실패 시 규칙 폴백
            score = self._rule_similarity(a, b)
            return HybridPrediction(
                label=str(round(score, 4)),
                confidence=score * 0.8,  # 규칙 폴백은 신뢰도 할인
                source="rule",
                raw_confidence=score,
                calibrated_confidence=score * 0.8,
                details={"reason": "인코더 사용 불가, 규칙 기반 폴백"},
            )

    @staticmethod
    def _rule_similarity(a: str, b: str) -> float:
        """문자 2그램 자카드 유사도 (규칙 폴백용)."""

        def bigrams(s: str) -> set[str]:
            return {s[i : i + 2] for i in range(len(s) - 1)}

        sa, sb = bigrams(a), bigrams(b)
        if not sa or not sb:
            return 0.0
        return len(sa & sb) / len(sa | sb)

    # ------------------------------------------------------------------
    # QA 기계 독해: 규칙 추출기 우선 → 신경망 span 헤드 보조
    # ------------------------------------------------------------------

    def predict_qa(self, context: str, question: str) -> HybridPrediction:
        """
        답변 스팬을 예측한다.

        순서:
          1. 규칙 기반 추출기: 질문 키워드와 일치하는 변수 값을 답변으로 채택
          2. 신경망 QA span 헤드: start/end 로짓으로 스팬 추정,
             규칙 추출된 값과 겹치면 규칙 값을 우선 채택
          3. 실패 시 빈 문자열 (기권)
        """
        # 1단계: 규칙 우선
        extraction = self.model.rule_extractor.extract(context, lang="ko")
        question_lower = question.lower()
        var_keywords = {
            "시간": ["언제", "시간", "날짜", "일", "때"],
            "장소": ["어디", "장소", "곳", "위치"],
            "행위자": ["누가", "누구", "사람", "직원"],
            "목적": ["무엇을", "왜", "목적", "무슨"],
            "수단": ["어떻게", "수단", "방법"],
            "조건": ["만약", "조건", "만일"],
            "결과": ["결과", "결과적으로", "따라서"],
        }
        best_value = ""
        best_score = 0.0
        best_var = ""
        for var_name, kws in var_keywords.items():
            if var_name not in extraction:
                continue
            value, conf = extraction[var_name]
            if value is None:
                continue
            score = conf
            for kw in kws:
                if kw in question_lower:
                    score += 0.1
            if score > best_score:
                best_score = score
                best_value = value or ""
                best_var = var_name

        if best_value and best_score >= 0.3:
            return HybridPrediction(
                label=best_value,
                confidence=min(best_score, 1.0),
                source="rule",
                raw_confidence=min(best_score, 1.0),
                calibrated_confidence=min(best_score, 1.0),
                details={"var": best_var, "extraction": extraction},
            )

        # 2단계: 신경망 span 헤드
        input_ids, mask = self._encode_text(context)
        with torch.no_grad():
            output = self.model(input_ids, mask)
            span_logits = output["qa_span_logits"][0]  # (seq_len, 2)
            start_logits, end_logits = span_logits[:, 0], span_logits[:, 1]
            start = int(torch.argmax(start_logits))
            end = int(torch.argmax(end_logits))
            if end < start:
                end = start
            # 토큰 인덱스 == 문자 인덱스 (문자 기반 토크나이저)
            neural_answer = context[start : end + 1] if context else ""

        # 규칙 후보 중 신경망 스팬과 겹치는 값을 우선
        token_positions: list[tuple[int, int]] = []
        pos = 0
        for var_name, (value, conf) in extraction.items():
            if not value:
                continue
            idx = context.find(value, pos)
            if idx != -1:
                token_positions.append((idx, idx + len(value) - 1, value, conf))
                pos = idx + 1

        if token_positions and neural_answer:
            for start_i, end_i, value, conf in token_positions:
                if not (end_i < start or start_i > end):
                    return HybridPrediction(
                        label=value,
                        confidence=conf,
                        source="hybrid",
                        raw_confidence=conf,
                        calibrated_confidence=conf,
                        details={
                            "neural_span": neural_answer,
                            "neural_span_range": [start, end],
                            "matched_var_position": [start_i, end_i],
                        },
                    )

        if neural_answer:
            return HybridPrediction(
                label=neural_answer,
                confidence=0.5,
                source="neural",
                raw_confidence=0.5,
                calibrated_confidence=0.5,
                details={"neural_span_range": [start, end]},
            )

        # 3단계: 기권
        return HybridPrediction(
            label="",
            confidence=0.0,
            source="abstain",
            raw_confidence=0.0,
            calibrated_confidence=0.0,
            details={"reason": "답변을 찾을 수 없음"},
        )
