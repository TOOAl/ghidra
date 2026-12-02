"""비감독 평가 인프라 (Unsupervised Evaluation Infrastructure).

정답 라벨(ground truth) 없이도 시스템 품질을 객관적으로 평가한다.

세 가지 평가 축:
1. 자기 일관성 (Self-Consistency): 동일한 문장에 대해 서로 다른 경로(룰 기반 vs 신경망)
   로 추출한 결과 간 일치도 측정
2. 의미적 클러스터링 (Cluster Consistency): 추출된 변수 값들이 서로 의미적으로
   일관된 그룹을 형성하는지 측정 (편집 거리 기반 유사도)
3. 제약 위반 검사 (Constraint Violation): 결과-목적 상호 배타성 등 시스템 규칙
   위반 정도 측정

이 모듈은 multilingual_corpus_evaluation.py의 MULTILINGUAL_CORPUS를 입력으로 받아
비감독 품질 점수를 산출한다.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional

import difflib

from brain_engine.multilingual_corpus_evaluation import MULTILINGUAL_CORPUS
from brain_engine.binding_base import load_patterns
from brain_engine.neural_binding import (
    LightweightBindingModel,
    VARIABLE_TYPES,
    encode_text,
)
from brain_engine.tokenizer_utils import SentencePieceTokenizer
from brain_engine.orchestrator import ExpertOrchestrator


# ---------------------------------------------------------------------------
# 데이터 클래스
# ---------------------------------------------------------------------------


@dataclass
class ConsistencyReport:
    """단일 문서에 대한 비감독 일관성 보고서."""

    text: str
    language: str
    rule_spans: dict[str, list[str]] = field(default_factory=dict)
    neural_spans: dict[str, list[str]] = field(default_factory=dict)
    overlap_ratio: dict[str, float] = field(default_factory=dict)  # 변수별 겹침 비율
    avg_overlap: float = 0.0  # 전체 평균 겹침 비율
    neural_available: bool = False  # 신경망 모델 사용 여부
    constraint_violations: list[str] = field(default_factory=list)
    cluster_consistency: dict[str, float] = field(default_factory=dict)


@dataclass
class UnsupervisedEvaluationResult:
    """전체 코퍼스에 대한 비감독 평가 결과."""

    total_documents: int = 0
    avg_self_consistency: float = 0.0  # 룰-신경망 평균 겹침 비율
    avg_cluster_consistency: float = 0.0  # 변수 내 의미적 일관성
    avg_constraint_violation_rate: float = 0.0  # 제약 위반 비율
    unsupervised_quality_score: float = 0.0  # 종합 비감독 품질 점수 (0~1)
    per_language: dict[str, ConsistencyReport] = field(default_factory=dict)
    per_variable: dict[str, float] = field(default_factory=dict)  # 변수별 평균 일관성


# ---------------------------------------------------------------------------
# 유틸리티 함수
# ---------------------------------------------------------------------------


def _token_overlap(a: list[str], b: list[str]) -> float:
    """두 문자열 리스트의 토큰 수준 겹침 비율 (Jaccard 유사도)."""
    set_a = set(a)
    set_b = set(b)
    if not set_a and not set_b:
        return 1.0  # 둘 다 비었으면 일치 (무의미하지만 충돌 없음)
    if not set_a or not set_b:
        return 0.0  # 한쪽만 비었으면 불일치
    intersection = len(set_a & set_b)
    union = len(set_a | set_b)
    return intersection / union if union > 0 else 0.0


def _string_similarity(s1: str, s2: str) -> float:
    """두 문자열의 유사도 (SequenceMatcher 비율)."""
    return difflib.SequenceMatcher(None, s1, s2).ratio()


def _cluster_consistency(values: list[str]) -> float:
    """
    동일한 변수에 추출된 값들이 서로 의미적으로 유사한지 측정.

    모든 값 쌍의 평균 유사도를 계산한다. 값이 1개 이하이면 1.0 (일관됨).
    """
    if len(values) <= 1:
        return 1.0
    total = 0.0
    count = 0
    for i in range(len(values)):
        for j in range(i + 1, len(values)):
            total += _string_similarity(values[i], values[j])
            count += 1
    return total / count if count > 0 else 1.0


# ---------------------------------------------------------------------------
# 체커 클래스들
# ---------------------------------------------------------------------------


class SelfConsistencyChecker:
    """
    자기 일관성 검사기.

    동일한 문장에 대해 룰 기반 전문가와 신경망 모델로 각각 추출한 결과를
    비교하여 겹침 비율을 계산한다. 둘이 잘 일치할수록 시스템이 안정적임.
    """

    def __init__(
        self,
        language: str,
        neural_model: Optional[LightweightBindingModel] = None,
        tokenizer: Optional[SentencePieceTokenizer] = None,
    ) -> None:
        self.language = language
        self.patterns = load_patterns(language)
        stopwords = set(self.patterns.get("stopwords", []))
        self.orchestrator = ExpertOrchestrator(language, self.patterns, stopwords)
        self.neural_model = neural_model
        self.tokenizer = tokenizer

    def check(self, text: str) -> ConsistencyReport:
        """단일 문서에 대한 자기 일관성 검사."""
        # 룰 기반 추출
        rule_binding = self.orchestrator.bind(text)
        rule_spans: dict[str, list[str]] = {}
        for var_type in VARIABLE_TYPES:
            values = getattr(rule_binding, var_type, [])
            rule_spans[var_type] = list(values)

        # 신경망 추출
        neural_spans: dict[str, list[str]] = {}
        neural_available = False
        if self.neural_model is not None and self.tokenizer is not None:
            input_ids, tokens, mask = encode_text(text, self.tokenizer)
            all_spans = self.neural_model.predict_spans(
                input_ids,
                self.tokenizer,
                attention_mask=mask,
                confidence_threshold=0.6,
            )
            for span in all_spans:
                neural_spans.setdefault(span["variable_type"], []).append(span["value"])
            neural_available = True

        # 변수별 겹침 비율
        overlap_ratio: dict[str, float] = {}
        for var_type in VARIABLE_TYPES:
            overlap_ratio[var_type] = _token_overlap(
                rule_spans.get(var_type, []),
                neural_spans.get(var_type, []),
            )

        avg_overlap = sum(overlap_ratio.values()) / len(overlap_ratio) if overlap_ratio else 0.0

        return ConsistencyReport(
            text=text,
            language=self.language,
            rule_spans=rule_spans,
            neural_spans=neural_spans,
            overlap_ratio=overlap_ratio,
            avg_overlap=avg_overlap,
            neural_available=neural_available,
        )


class ClusterConsistencyChecker:
    """
    의미적 클러스터링 검사기.

    동일한 변수에 추출된 값들이 서로 의미적으로 유사한지 측정한다.
    값들이 너무 다양하게 흩어지면 (낮은 유사도), 시스템이 불안정함을 의미.
    """

    def check(self, rule_spans: dict[str, list[str]]) -> dict[str, float]:
        """변수별 클러스터 일관성 점수를 반환한다."""
        consistency: dict[str, float] = {}
        for var_type in VARIABLE_TYPES:
            values = rule_spans.get(var_type, [])
            consistency[var_type] = _cluster_consistency(values)
        return consistency


class ConstraintViolationChecker:
    """
    제약 위반 검사기.

    시스템의 핵심 규칙 위반 정도를 측정한다.
    - 결과-목적 상호 배타성: 같은 값이 결과와 목적에 동시에 있으면 위반
    - 시간-장소 중복: 같은 값이 시간과 장소에 동시에 있으면 위반
    """

    def check(self, rule_spans: dict[str, list[str]]) -> list[str]:
        """위반된 제약 조건들의 설명 리스트를 반환한다."""
        violations: list[str] = []

        # 결과-목적 상호 배타성
        results = set(rule_spans.get("결과", []))
        purposes = set(rule_spans.get("목적", []))
        result_purpose_overlap = results & purposes
        for val in result_purpose_overlap:
            violations.append(f"결과-목적 중복: '{val}'")

        # 시간-장소 중복
        times = set(rule_spans.get("시간", []))
        places = set(rule_spans.get("장소", []))
        time_place_overlap = times & places
        for val in time_place_overlap:
            violations.append(f"시간-장소 중복: '{val}'")

        # 행위자-장소 중복 (사람 이름이 장소로 잘못 추출된 경우 의심)
        agents = set(rule_spans.get("행위자", []))
        agent_place_overlap = agents & places
        for val in agent_place_overlap:
            violations.append(f"행위자-장소 중복: '{val}'")

        return violations


# ---------------------------------------------------------------------------
# 통합 평가기
# ---------------------------------------------------------------------------


class UnsupervisedEvaluator:
    """
    비감독 평가 통합기.

    MULTILINGUAL_CORPUS의 모든 문서에 대해 자기 일관성, 클러스터 일관성,
    제약 위반을 측정하여 전체 품질 점수를 산출한다.
    """

    def __init__(
        self,
        neural_model: Optional[LightweightBindingModel] = None,
        tokenizer: Optional[SentencePieceTokenizer] = None,
    ) -> None:
        self.neural_model = neural_model
        self.tokenizer = tokenizer

    def evaluate(self, max_docs_per_lang: Optional[int] = None) -> UnsupervisedEvaluationResult:
        """
        MULTILINGUAL_CORPUS의 모든 언어에 대해 비감독 평가를 수행한다.

        Args:
            max_docs_per_lang: 언어당 최대 평가 문서 수 (None이면 전체)

        Returns:
            UnsupervisedEvaluationResult
        """
        result = UnsupervisedEvaluationResult()

        all_overlaps: list[float] = []
        all_cluster_scores: list[float] = []
        all_violation_rates: list[float] = []
        per_variable_overlaps: dict[str, list[float]] = {
            vt: [] for vt in VARIABLE_TYPES
        }

        for lang, lang_data in MULTILINGUAL_CORPUS.items():
            docs = lang_data[:max_docs_per_lang] if max_docs_per_lang else lang_data
            checker = SelfConsistencyChecker(
                lang, self.neural_model, self.tokenizer
            )
            cluster_checker = ClusterConsistencyChecker()
            constraint_checker = ConstraintViolationChecker()

            lang_reports: list[ConsistencyReport] = []
            lang_overlaps: list[float] = []
            lang_violations: int = 0

            for tc in docs:
                report = checker.check(tc.text)
                lang_reports.append(report)

                # 자기 일관성
                lang_overlaps.append(report.avg_overlap)
                all_overlaps.append(report.avg_overlap)

                # 변수별 겹침
                for var_type in VARIABLE_TYPES:
                    per_variable_overlaps[var_type].append(report.overlap_ratio.get(var_type, 0.0))

                # 클러스터 일관성
                cluster_scores = cluster_checker.check(report.rule_spans)
                for var_type, score in cluster_scores.items():
                    all_cluster_scores.append(score)

                # 제약 위반
                violations = constraint_checker.check(report.rule_spans)
                report.constraint_violations = violations
                lang_violations += len(violations)

            # 언어별 평균
            if lang_reports:
                lang_avg_overlap = sum(r.avg_overlap for r in lang_reports) / len(lang_reports)
                lang_violation_rate = lang_violations / len(lang_reports) if lang_reports else 0.0
                result.per_language[lang] = ConsistencyReport(
                    text=f"{lang} ({len(lang_reports)} docs)",
                    language=lang,
                    avg_overlap=lang_avg_overlap,
                    neural_available=any(r.neural_available for r in lang_reports),
                )

            all_violation_rates.append(
                lang_violations / len(docs) if docs else 0.0
            )

        # 전체 평균
        result.total_documents = sum(
            len(docs[:max_docs_per_lang]) if max_docs_per_lang else len(docs)
            for docs in MULTILINGUAL_CORPUS.values()
        )
        result.avg_self_consistency = sum(all_overlaps) / len(all_overlaps) if all_overlaps else 0.0
        result.avg_cluster_consistency = sum(all_cluster_scores) / len(all_cluster_scores) if all_cluster_scores else 0.0
        result.avg_constraint_violation_rate = (
            sum(all_violation_rates) / len(all_violation_rates) if all_violation_rates else 0.0
        )

        # 변수별 평균 일관성
        for var_type in VARIABLE_TYPES:
            scores = per_variable_overlaps[var_type]
            result.per_variable[var_type] = sum(scores) / len(scores) if scores else 0.0

        # 종합 비감독 품질 점수 (0~1, 높을수록 좋음)
        # 자기 일관성 + 클러스터 일관성 - 제약 위반 비율, 가중 평균
        consistency_score = (
            result.avg_self_consistency * 0.4
            + result.avg_cluster_consistency * 0.4
            + (1.0 - result.avg_constraint_violation_rate) * 0.2
        )
        result.unsupervised_quality_score = max(0.0, min(1.0, consistency_score))

        return result

    def print_report(self, result: UnsupervisedEvaluationResult) -> None:
        """평가 결과를 사람이 읽기 쉬운 형태로 출력한다."""
        print("=" * 60)
        print("비감독 평가 보고서 (Unsupervised Evaluation Report)")
        print("=" * 60)
        print(f"총 평가 문서 수: {result.total_documents}")
        print(f"\n1. 자기 일관성 (룰-신경망 겹침 비율): {result.avg_self_consistency:.4f}")
        print(f"2. 클러스터 일관성 (변수 내 의미 유사도): {result.avg_cluster_consistency:.4f}")
        print(f"3. 제약 위반 비율: {result.avg_constraint_violation_rate:.4f}")
        print(f"\n4. 종합 비감독 품질 점수: {result.unsupervised_quality_score:.4f} (0~1, 높을수록 좋음)")
        print(f"\n--- 언어별 자기 일관성 ---")
        for lang, report in result.per_language.items():
            neural_tag = "[신경망 사용]" if report.neural_available else "[룰 전용]"
            print(f"  {lang} {neural_tag}: {report.avg_overlap:.4f}")
        print(f"\n--- 변수별 자기 일관성 ---")
        for var_type, score in result.per_variable.items():
            print(f"  {var_type}: {score:.4f}")
        print("=" * 60)


# ---------------------------------------------------------------------------
# 편의 함수
# ---------------------------------------------------------------------------


def run_unsupervised_evaluation(
    max_docs_per_lang: Optional[int] = None,
    neural_model: Optional[LightweightBindingModel] = None,
    tokenizer: Optional[SentencePieceTokenizer] = None,
) -> UnsupervisedEvaluationResult:
    """비감독 평가를 실행하고 결과를 반환한다."""
    evaluator = UnsupervisedEvaluator(neural_model, tokenizer)
    result = evaluator.evaluate(max_docs_per_lang=max_docs_per_lang)
    evaluator.print_report(result)
    return result


if __name__ == "__main__":
    run_unsupervised_evaluation()
