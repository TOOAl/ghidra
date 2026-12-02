"""하이브리드 상황 변수 바인더.

인간-컴퓨터 협업의 핵심 구조:
- 신경망 (LightweightBindingModel 또는 TransformerBindingModel): 7개 변수 span 후보를 빠르게 제시
- 룰 기반 전문가 (ExpertOrchestrator): 동일 문장에 대해 규칙 기반 예측
- 교차 검증: 두 결과가 일치하면 높은 신뢰도로 확정, 불일치하면 신뢰도 낮은 것으로 판단
- 신뢰도 임계값: 낮으면 "판단 유보"로 인간 검토 대기

이 구조는 NFR(NeuroFlow Reasoner) 설계의 "이중 경로 인퍼런스" 개념을 적용:
  - 경로 A: 신경망 (빠른 직관, System 1)
  - 경로 B: 룰 기반 전문가 (느린 분석, System 2)
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Optional

import torch

from brain_engine.binding_base import load_patterns
from brain_engine.neural_binding import VARIABLE_TYPES
from brain_engine.tokenizer_utils import SentencePieceTokenizer
from brain_engine.unsupervised_evaluation_infrastructure import SituationBinding


@dataclass
class HybridBindingResult:
    """하이브리드 바인딩 결과."""

    binding: SituationBinding
    neural_spans: dict[str, list[dict]] = field(default_factory=dict)
    rule_spans: dict[str, list[str]] = field(default_factory=dict)
    cross_validated: dict[str, list[str]] = field(default_factory=dict)
    needs_review: dict[str, list[str]] = field(default_factory=dict)
    confidence_summary: dict[str, float] = field(default_factory=dict)


class HybridBinder:
    """
    신경망 + 룰 기반 전문가 하이브리드 바인더.

    두 경로의 결과를 교차 검증하여 신뢰도를 높이고,
    불확실한 경우는 인간 검토 대기열로 보낸다.

    신경망 모델로는 LightweightBindingModel 또는 TransformerBindingModel을 사용할 수 있다.
    """

    def __init__(
        self,
        language: str = "en",
        neural_model: Optional[Any] = None,
        tokenizer: Optional[SentencePieceTokenizer] = None,
        confidence_threshold: float = 0.75,
        cross_validation_threshold: float = 0.5,
    ) -> None:
        self.language = language
        self.patterns = load_patterns(language)
        self.confidence_threshold = confidence_threshold
        self.cross_validation_threshold = cross_validation_threshold

        # 룰 기반 전문가 오케스트레이터
        stopwords = set(self.patterns.get("stopwords", []))
        from brain_engine.orchestrator import ExpertOrchestrator

        self.orchestrator = ExpertOrchestrator(language, self.patterns, stopwords)

        # 신경망 모델 (선택 사항) - LightweightBindingModel 또는 TransformerBindingModel
        self.neural_model = neural_model
        self.tokenizer = tokenizer

    def bind(self, text: str) -> HybridBindingResult:
        """
        텍스트로부터 하이브리드 상황 변수 바인딩을 수행한다.

        1. 룰 기반 전문가 실행
        2. 신경망 실행 (모델이 있는 경우)
        3. 교차 검증 및 신뢰도 판정
        """
        binding = SituationBinding()

        # --- 경로 B: 룰 기반 전문가 ---
        rule_binding = self.orchestrator.bind(text)
        rule_spans: dict[str, list[str]] = {}
        for var_type in VARIABLE_TYPES:
            values = getattr(rule_binding, var_type, [])
            rule_spans[var_type] = list(values)
            # binding에 복사
            target = getattr(binding, var_type, None)
            if target is not None:
                target.extend(values)

        # --- 경로 A: 신경망 ---
        neural_spans: dict[str, list[dict]] = {}
        if self.neural_model is not None and self.tokenizer is not None:
            from brain_engine.neural_binding import encode_text

            input_ids, tokens, mask = encode_text(text, self.tokenizer)
            all_spans = self.neural_model.predict_spans(
                input_ids,
                self.tokenizer,
                attention_mask=mask,
                confidence_threshold=self.confidence_threshold,
            )
            # 변수 타입별로 그룹화
            for span in all_spans:
                neural_spans.setdefault(span["variable_type"], []).append(span)

        # --- 교차 검증 ---
        cross_validated: dict[str, list[str]] = {}
        needs_review: dict[str, list[str]] = {}

        for var_type in VARIABLE_TYPES:
            rule_values = set(rule_spans.get(var_type, []))
            neural_values = {
                s["value"] for s in neural_spans.get(var_type, [])
            }

            # 두 경로 모두에서 잡힌 값: 높은 신뢰도
            agreed = rule_values & neural_values
            # 한쪽만 잡힌 값: 불확실
            rule_only = rule_values - neural_values
            neural_only = neural_values - rule_values

            cross_validated[var_type] = sorted(agreed)

            # 신경망만 잡았고 신뢰도가 낮으면 검토 대상
            for span in neural_spans.get(var_type, []):
                if span["value"] in neural_only and span["confidence"] < self.cross_validation_threshold:
                    needs_review.setdefault(var_type, []).append(
                        f'{span["value"]} (neural conf={span["confidence"]:.2f})'
                    )

            # 룰만 잡은 값도 검토 대상 (신경망이 놓침)
            for val in rule_only:
                needs_review.setdefault(var_type, []).append(
                    f"{val} (rule only)"
                )

        # 신뢰도 요약
        confidence_summary: dict[str, float] = {}
        for var_type in VARIABLE_TYPES:
            n_cv = len(cross_validated.get(var_type, []))
            n_nr = len(needs_review.get(var_type, []))
            total = n_cv + n_nr
            confidence_summary[var_type] = n_cv / total if total > 0 else 0.0

        return HybridBindingResult(
            binding=binding,
            neural_spans=neural_spans,
            rule_spans=rule_spans,
            cross_validated=cross_validated,
            needs_review=needs_review,
            confidence_summary=confidence_summary,
        )

    def get_review_queue(self) -> list[str]:
        """인간 검토가 필요한 항목들을 텍스트 리스트로 반환."""
        items = []
        for var_type, vals in self.needs_review.items():
            for v in vals:
                items.append(f"[{var_type}] {v}")
        return items
