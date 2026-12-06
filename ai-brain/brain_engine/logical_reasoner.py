"""
논리 추론 엔진 (Logical Reasoner)

인과 관계, 모순 탐지, 가설 검증을 수행하는 논리 추론 모듈이다.
외부 라이브러리 없이 순수 Python 표준 라이브러리만 사용한다.

주요 기능:
  - 인과 관계 추출 (전제 → 결론)
  - 모순 탐지 (두 진술의 반대 관계 확인)
  - 가설 검증 (전제에서 결론 유도 가능성 확인)
  - 추론 체인 구성 (다단계 논리 연결)
  - 스레드 안전성 (RLock 사용)

순수 Python 구현, 외부 의존 없음.
"""

from __future__ import annotations

import threading
from dataclasses import dataclass, field
from typing import Optional


@dataclass
class CausalRelation:
    """인과 관계."""

    cause: str  # 원인 (전제)
    effect: str  # 결과 (결론)
    confidence: float  # 0.0 ~ 1.0
    connector: str  # "따라서", "because", etc.

    def to_dict(self) -> dict:
        return {
            "cause": self.cause,
            "effect": self.effect,
            "confidence": self.confidence,
            "connector": self.connector,
        }

    @staticmethod
    def from_dict(d: dict) -> "CausalRelation":
        return CausalRelation(
            cause=d["cause"],
            effect=d["effect"],
            confidence=d.get("confidence", 0.5),
            connector=d.get("connector", ""),
        )


@dataclass
class Contradiction:
    """모순 관계."""

    statement_a: str
    statement_b: str
    confidence: float  # 0.0 ~ 1.0
    reason: str  # 모순 사유

    def to_dict(self) -> dict:
        return {
            "statement_a": self.statement_a,
            "statement_b": self.statement_b,
            "confidence": self.confidence,
            "reason": self.reason,
        }

    @staticmethod
    def from_dict(d: dict) -> "Contradiction":
        return Contradiction(
            statement_a=d["statement_a"],
            statement_b=d["statement_b"],
            confidence=d.get("confidence", 0.5),
            reason=d.get("reason", ""),
        )


@dataclass
class HypothesisVerification:
    """가설 검증 결과."""

    hypothesis: str
    is_valid: bool
    confidence: float  # 0.0 ~ 1.0
    supporting_premises: list[str] = field(default_factory=list)
    conflicting_premises: list[str] = field(default_factory=list)
    reason: str = ""

    def to_dict(self) -> dict:
        return {
            "hypothesis": self.hypothesis,
            "is_valid": self.is_valid,
            "confidence": self.confidence,
            "supporting_premises": self.supporting_premises,
            "conflicting_premises": self.conflicting_premises,
            "reason": self.reason,
        }

    @staticmethod
    def from_dict(d: dict) -> "HypothesisVerification":
        return HypothesisVerification(
            hypothesis=d["hypothesis"],
            is_valid=d.get("is_valid", False),
            confidence=d.get("confidence", 0.0),
            supporting_premises=d.get("supporting_premises", []),
            conflicting_premises=d.get("conflicting_premises", []),
            reason=d.get("reason", ""),
        )


@dataclass
class ReasoningChain:
    """추론 체인."""

    chain_id: str
    steps: list[dict] = field(default_factory=list)
    final_conclusion: Optional[str] = None
    overall_confidence: float = 0.0
    is_valid: bool = True

    def to_dict(self) -> dict:
        return {
            "chain_id": self.chain_id,
            "steps": self.steps,
            "final_conclusion": self.final_conclusion,
            "overall_confidence": self.overall_confidence,
            "is_valid": self.is_valid,
        }

    @staticmethod
    def from_dict(d: dict) -> "ReasoningChain":
        return ReasoningChain(
            chain_id=d["chain_id"],
            steps=d.get("steps", []),
            final_conclusion=d.get("final_conclusion"),
            overall_confidence=d.get("overall_confidence", 0.0),
            is_valid=d.get("is_valid", True),
        )


class LogicalReasoner:
    """
    논리 추론 엔진.

    인과 관계, 모순 탐지, 가설 검증을 수행한다.
    모든 추론 규칙은 확정적이며 확률 기반이 아니다.
    스레드 안전성을 위해 RLock을 사용한다.
    """

    # 인과 관계 연결사 (한국어/영어)
    _CAUSAL_CONNECTORS_KO = [
        "따라서", "그러므로", "결과적으로", "그리하여", "Hence", "because",
        "때문에", "덕분에", "인해", "로 인해", "으로 인해", "원인", "므로",
        "lead to", "result in", "cause", "trigger",
    ]
    _CAUSAL_CONNECTORS_EN = [
        "therefore", "thus", "hence", "consequently", "accordingly",
        "because", "since", "as a result", "leads to", "results in",
        "causes", "triggers", "due to", "thanks to",
    ]

    # 연결사 없는 암묵적 인과 패턴 (동사/명사 기반)
    _IMPLICIT_CAUSAL_PATTERNS_KO = [
        ("일으키다", "초래하다"), ("유발하다", "초래하다"), ("초래하다", "발생하다"),
        ("결과로", "나다"), ("결과로", "생기다"), ("탓에", "나다"),
    ]
    _IMPLICIT_CAUSAL_PATTERNS_EN = [
        ("lead to", "cause"), ("result in", "cause"),
        ("trigger", "cause"), ("spark", "cause"),
    ]

    # 부정 패턴 (한국어/영어)
    _NEGATION_PATTERNS_KO = [
        "아니", "안 ", "않", "못 ", "없다", "없는", "아님", "거짓",
        "절대", "결코", "아니라", "아니다", "는 아니다", "가 아니다",
        "을 아니다", "를 아니다",
    ]
    _NEGATION_PATTERNS_EN = [
        "not", "no ", "never", "none", "neither", "nor", "false",
        "without", "isn't", "aren't", "wasn't", "weren't",
        "don't", "doesn't", "didn't", "won't", "wouldn't",
        "couldn't", "shouldn't", "can't", "cannot",
    ]

    # 의미적 반대어 쌍 (간단한 사전)
    _ANTONYM_PAIRS = [
        ("성공", "실패"), ("성공하다", "실패하다"),
        ("참", "거짓"), ("맞다", "틀리다"),
        ("증가", "감소"), ("증가하다", "감소하다"),
        ("상승", "하락"), ("상승하다", "하락하다"),
        ("긍정", "부정"),
        ("가능", "불가능"), ("가능하다", "불가능하다"),
        ("참이다", "거짓이다"),
        ("성공", "파괴"), ("구축", "파괴"),
        ("성공", "좌절"), ("달성", "포기"),
        ("success", "failure"), ("successful", "failed"),
        ("true", "false"), ("correct", "incorrect"),
        ("increase", "decrease"), ("rise", "fall"),
        ("positive", "negative"), ("possible", "impossible"),
        ("build", "destroy"), ("achieve", "abandon"),
    ]

    def __init__(
        self,
        config_loader: Optional[object] = None,
        max_reasoning_steps: int = 10,
    ) -> None:
        """
        LogicalReasoner 초기화.

        Args:
            config_loader: 설정 로더 인스턴스 (선택)
            max_reasoning_steps: 최대 추론 단계 수
        """
        self.config_loader = config_loader
        self.max_reasoning_steps = max_reasoning_steps
        self._lock = threading.RLock()

        # 설정 로더에서 값 읽기 (설정 파일이 있는 경우)
        if config_loader is not None:
            try:
                self.max_reasoning_steps = config_loader.get_int(
                    "logical_reasoner", "max_reasoning_steps", 10
                )
            except Exception:
                pass

        # 인과 관계 저장소
        self._causal_relations: list[CausalRelation] = []
        # 모순 관계 저장소
        self._contradictions: list[Contradiction] = []

    # ------------------------------------------------------------------
    # 인과 관계 추출
    # ------------------------------------------------------------------

    def extract_causal_relations(self, text: str) -> list[CausalRelation]:
        """
        텍스트에서 인과 관계를 추출한다.

        연결사가 명시된 경우뿐만 아니라, 연결사 없는 암묵적 인과 패턴과
        연속된 문장 간의 순차적 인과 관계도 탐지한다.

        Args:
            text: 분석할 텍스트

        Returns:
            list[CausalRelation]: 추출된 인과 관계 목록
        """
        with self._lock:
            relations: list[CausalRelation] = []

            # 문장 분할 (간단한 휴리스틱)
            sentences = self._split_sentences(text)

            # 1단계: 각 문장 내부에서 인과 관계 추출
            sentence_relations: list[Optional[CausalRelation]] = []
            for sentence in sentences:
                relation = self._extract_causal_from_sentence(sentence)
                sentence_relations.append(relation)
                if relation is not None:
                    relations.append(relation)
                    self._causal_relations.append(relation)

            # 2단계: 연속된 문장 간의 순차적 인과 관계 (연결사 없는 경우)
            # 앞 문장의 끝 절과 뒷 문장의 시작 절을 원인-결과로 간주
            for i in range(len(sentences) - 1):
                if sentence_relations[i] is not None:
                    continue  # 이미 추출된 문장은 건너뜀
                curr = sentences[i].strip().rstrip(".,!?…")
                nxt = sentences[i + 1].strip().rstrip(".,!?…")
                if curr and nxt:
                    # 시간적 순서 암묵적 인과 (A 후 B)
                    implicit = self._infer_sequential_causal(curr, nxt)
                    if implicit is not None:
                        relations.append(implicit)
                        self._causal_relations.append(implicit)

            return relations

    def _extract_causal_from_sentence(
        self, sentence: str
    ) -> Optional[CausalRelation]:
        """단일 문장에서 인과 관계를 추출한다."""
        sentence_lower = sentence.lower().strip()
        if not sentence_lower:
            return None

        # 1단계: 명시적 연결사 기반 추출
        connector = None
        connector_pos = -1

        for conn in self._CAUSAL_CONNECTORS_KO + self._CAUSAL_CONNECTORS_EN:
            pos = sentence_lower.find(conn.lower())
            if pos != -1 and (connector is None or pos < connector_pos):
                connector = conn
                connector_pos = pos

        if connector is not None:
            # 연결사 기준으로 원인과 결과 분리
            if connector_pos == 0:
                cause = sentence_lower.strip()
                effect = sentence_lower[len(connector):].strip()
            else:
                cause = sentence_lower[:connector_pos].strip()
                effect = sentence_lower[connector_pos + len(connector):].strip()

            cause = cause.strip(" .,;:!")
            effect = effect.strip(" .,;:!")

            if cause and effect:
                confidence = self._calculate_causal_confidence(connector)
                return CausalRelation(
                    cause=cause,
                    effect=effect,
                    confidence=confidence,
                    connector=connector,
                )

        # 2단계: 연결사 없는 암묵적 인과 패턴 기반 추출
        implicit = self._extract_implicit_causal(sentence_lower)
        if implicit is not None:
            return implicit

        return None

    def _extract_implicit_causal(
        self, sentence_lower: str
    ) -> Optional[CausalRelation]:
        """연결사 없는 암묵적 인과 패턴을 탐지한다."""
        patterns = self._IMPLICIT_CAUSAL_PATTERNS_KO + self._IMPLICIT_CAUSAL_PATTERNS_EN

        for cause_kw, effect_kw in patterns:
            cause_pos = sentence_lower.find(cause_kw)
            effect_pos = sentence_lower.find(effect_kw)
            if cause_pos != -1 and effect_pos != -1 and cause_pos < effect_pos:
                # 원인 키워드 앞부분을 원인으로, 효과 키워드 뒤부분을 결과로
                cause = sentence_lower[:cause_pos + len(cause_kw)].strip(" .,;:!")
                effect = sentence_lower[effect_pos:].strip(" .,;:!")
                if cause and effect:
                    return CausalRelation(
                        cause=cause,
                        effect=effect,
                        confidence=0.50,
                        connector=f"implicit:{cause_kw}→{effect_kw}",
                    )
        return None

    # 시간적·논리적 순서를 나타내는 연결 단어 (순차적 인과 추론 조건)
    _SEQUENTIAL_MARKERS_KO = [
        "그 후", "그리고", "다음에", "그때", "이후", "이어서", "연달아",
        "그런 다음", "그 다음",
    ]
    _SEQUENTIAL_MARKERS_EN = [
        "then", "after", "next", "subsequently", "later", "thereafter",
        "and then", "following",
    ]

    @classmethod
    def _has_sequential_marker(
        cls, text: str, markers: list[str]
    ) -> bool:
        """텍스트에 순서 마커가 포함되어 있는지 확인한다."""
        text_lower = text.lower()
        return any(marker.lower() in text_lower for marker in markers)

    @staticmethod
    def _infer_sequential_causal(
        prev_sentence: str, next_sentence: str
    ) -> Optional[CausalRelation]:
        """연속된 두 문장 간의 순차적 인과 관계를 추론한다.

        시간적·논리적 순서 마커가 있는 경우에만 추론하여 오탐지를 줄인다.
        """
        if not prev_sentence or not next_sentence:
            return None

        combined = (prev_sentence + " " + next_sentence).lower()
        ko_markers = LogicalReasoner._SEQUENTIAL_MARKERS_KO
        en_markers = LogicalReasoner._SEQUENTIAL_MARKERS_EN

        has_marker = any(m.lower() in combined for m in ko_markers + en_markers)
        if not has_marker:
            return None

        # 앞 문장을 원인, 뒷 문장을 결과로 간주 (시간적 순서)
        return CausalRelation(
            cause=prev_sentence,
            effect=next_sentence,
            confidence=0.40,
            connector="sequential",
        )

    @staticmethod
    def _calculate_causal_confidence(connector: str) -> float:
        """연결사 유형에 따른 신뢰도 계산."""
        strong_connectors = [
            "따라서", "therefore", "thus", "hence", "consequently",
            "결과적으로", "as a result",
        ]
        medium_connectors = [
            "because", "since", "때문에", "due to", "lead to",
            "results in", "causes",
        ]

        if connector.lower() in [c.lower() for c in strong_connectors]:
            return 0.85
        elif connector.lower() in [c.lower() for c in medium_connectors]:
            return 0.70
        else:
            return 0.55

    # ------------------------------------------------------------------
    # 모순 탐지
    # ------------------------------------------------------------------

    def detect_contradictions(self, statements: list[str]) -> list[Contradiction]:
        """
        진술 리스트에서 모순 관계를 탐지한다.

        Args:
            statements: 검증할 진술 목록

        Returns:
            list[Contradiction]: 탐지된 모순 관계 목록
        """
        with self._lock:
            contradictions: list[Contradiction] = []

            for i in range(len(statements)):
                for j in range(i + 1, len(statements)):
                    stmt_a = statements[i].strip()
                    stmt_b = statements[j].strip()
                    if not stmt_a or not stmt_b:
                        continue

                    contradiction = self._check_contradiction(stmt_a, stmt_b)
                    if contradiction is not None:
                        contradictions.append(contradiction)
                        self._contradictions.append(contradiction)

            return contradictions

    def _check_contradiction(
        self, stmt_a: str, stmt_b: str
    ) -> Optional[Contradiction]:
        """두 진술이 모순인지 확인한다."""
        a_lower = stmt_a.lower()
        b_lower = stmt_b.lower()

        # 1. 직접 반대어 패턴 확인
        for word_a, word_b in self._ANTONYM_PAIRS:
            if word_a in a_lower and word_b in b_lower:
                # 반대어가 둘 다 있으면 모순 가능성
                confidence = 0.75
                return Contradiction(
                    statement_a=stmt_a,
                    statement_b=stmt_b,
                    confidence=confidence,
                    reason=f"반대어 쌍 감지: '{word_a}' vs '{word_b}'",
                )
            if word_b in a_lower and word_a in b_lower:
                confidence = 0.75
                return Contradiction(
                    statement_a=stmt_a,
                    statement_b=stmt_b,
                    confidence=confidence,
                    reason=f"반대어 쌍 감지: '{word_b}' vs '{word_a}'",
                )

        # 2. 부정 패턴 기반 모순 (한 진술에 부정, 다른 진술에 긍정)
        a_has_negation = self._has_negation(a_lower)
        b_has_negation = self._has_negation(b_lower)

        if a_has_negation != b_has_negation:
            # 한쪽만 부정이면 핵심 단어가 겹치는지 확인
            common_words = self._find_common_content_words(a_lower, b_lower)
            if common_words:
                confidence = 0.65
                return Contradiction(
                    statement_a=stmt_a,
                    statement_b=stmt_b,
                    confidence=confidence,
                    reason=f"부정 패턴 차이: 공통 키워드 {common_words}",
                )

        # 3. 명시적 반대 진술 ("X이다" vs "X가 아니다")
        if self._is_explicit_contradiction(a_lower, b_lower):
            confidence = 0.85
            return Contradiction(
                statement_a=stmt_a,
                statement_b=stmt_b,
                confidence=confidence,
                reason="명시적 반대 진술",
            )

        return None

    @staticmethod
    def _has_negation(text: str) -> bool:
        """텍스트에 부정 표현이 있는지 확인한다."""
        patterns = LogicalReasoner._NEGATION_PATTERNS_KO + LogicalReasoner._NEGATION_PATTERNS_EN
        for p in patterns:
            if p in text:
                return True
        return False

    @staticmethod
    def _find_common_content_words(text_a: str, text_b: str) -> list[str]:
        """두 텍스트의 공통 내용 단어를 찾는다."""
        words_a = set(text_a.split())
        words_b = set(text_b.split())
        # 불용어 제외
        stopwords = {"은", "는", "이", "가", "을", "를", "the", "a", "an", "is", "are", "was", "were"}
        common = (words_a & words_b) - stopwords
        return sorted(common)

    @staticmethod
    def _is_explicit_contradiction(text_a: str, text_b: str) -> bool:
        """명시적 반대 진술인지 확인한다."""
        # 간단한 휴리스틱: "X가 아니다" 패턴
        negation_markers = ["아니다", "는 아니다", "가 아니다", "not", "is not", "are not"]
        for marker in negation_markers:
            if marker in text_a:
                # text_a의 핵심 명제가 text_b에 긍정으로 있는지 확인
                core_a = text_a.replace(marker, "").strip()
                if core_a and core_a in text_b:
                    return True
            if marker in text_b:
                core_b = text_b.replace(marker, "").strip()
                if core_b and core_b in text_a:
                    return True
        return False

    # ------------------------------------------------------------------
    # 가설 검증
    # ------------------------------------------------------------------

    def verify_hypothesis(
        self,
        hypothesis: str,
        premises: list[str],
    ) -> HypothesisVerification:
        """
        가설을 전제 리스트로 검증한다.

        Args:
            hypothesis: 검증할 가설
            premises: 전제 목록

        Returns:
            HypothesisVerification: 검증 결과
        """
        with self._lock:
            h_lower = hypothesis.lower().strip()
            if not h_lower:
                return HypothesisVerification(
                    hypothesis=hypothesis,
                    is_valid=False,
                    confidence=0.0,
                    reason="빈 가설",
                )

            supporting: list[str] = []
            conflicting: list[str] = []
            confidence = 0.0

            for premise in premises:
                p_lower = premise.lower().strip()
                if not p_lower:
                    continue

                # 전제가 가설을 직접支持하는지 확인
                if self._premise_supports(h_lower, p_lower):
                    supporting.append(premise)
                    confidence += 0.25

                # 전제가 가설과 모순되는지 확인
                contradiction = self._check_contradiction(hypothesis, premise)
                if contradiction is not None:
                    conflicting.append(premise)
                    confidence -= 0.30

            confidence = max(0.0, min(1.0, confidence))
            is_valid = confidence > 0.5 and len(conflicting) == 0

            reason = self._build_verification_reason(
                is_valid, confidence, supporting, conflicting
            )

            return HypothesisVerification(
                hypothesis=hypothesis,
                is_valid=is_valid,
                confidence=round(confidence, 3),
                supporting_premises=supporting,
                conflicting_premises=conflicting,
                reason=reason,
            )

    @staticmethod
    def _premise_supports(hypothesis: str, premise: str) -> bool:
        """전제가 가설을 지원하는지 확인한다."""
        # 불용어 제거
        stopwords = {"은", "는", "이", "가", "을", "를", "the", "a", "an", "is", "are"}

        # 가설의 핵심 어구 추출 (조사 제거 후 공백 분할)
        h_words = set(w for w in hypothesis.split() if w not in stopwords)
        p_words = set(w for w in premise.split() if w not in stopwords)

        # 1. 직접 단어 중첩 확인
        if h_words and p_words:
            overlap = h_words & p_words
            if len(overlap) >= max(1, len(h_words) * 0.5):
                return True

        # 2. 부분 문자열 매칭 (한국어 조사 등으로 인해 단어가 분리되지 않은 경우)
        # 가설의 핵심 어구가 전제에 부분적으로 포함되는지 확인
        for h_word in h_words:
            if len(h_word) >= 2 and h_word in premise:
                return True

        return False

    @staticmethod
    def _build_verification_reason(
        is_valid: bool,
        confidence: float,
        supporting: list[str],
        conflicting: list[str],
    ) -> str:
        """검증 사유를 구성한다."""
        if is_valid:
            return f"가설 검증 통과 (신뢰도: {confidence:.2f}, 지원 전제: {len(supporting)}개)"
        elif conflicting:
            return f"가설 검증 실패 (충돌 전제: {len(conflicting)}개, 신뢰도: {confidence:.2f})"
        else:
            return f"가설 검증 불충분 (신뢰도: {confidence:.2f})"

    # ------------------------------------------------------------------
    # 추론 체인 구성
    # ------------------------------------------------------------------

    def build_reasoning_chain(
        self,
        initial_premise: str,
        intermediate_steps: list[str],
        final_conclusion: str,
    ) -> ReasoningChain:
        """
        다단계 추론 체인을 구성한다.

        Args:
            initial_premise: 초기 전제
            intermediate_steps: 중간 추론 단계
            final_conclusion: 최종 결론

        Returns:
            ReasoningChain: 구성된 추론 체인
        """
        with self._lock:
            chain_id = f"chain_{abs(hash((initial_premise, final_conclusion))) % 100000:05d}"

            steps: list[dict] = []
            current_confidence = 1.0

            # 단계 1: 초기 전제
            steps.append({
                "step": 1,
                "type": "premise",
                "content": initial_premise,
                "confidence": current_confidence,
            })

            # 단계 2~: 중간 추론
            for i, step_content in enumerate(intermediate_steps, start=2):
                if i > self.max_reasoning_steps:
                    break
                current_confidence *= 0.9  # 단계별 신뢰도 감쇠
                steps.append({
                    "step": i,
                    "type": "intermediate",
                    "content": step_content,
                    "confidence": round(current_confidence, 3),
                })

            # 최종 결론
            current_confidence *= 0.9
            steps.append({
                "step": len(steps) + 1,
                "type": "conclusion",
                "content": final_conclusion,
                "confidence": round(current_confidence, 3),
            })

            overall_confidence = steps[-1]["confidence"] if steps else 0.0
            is_valid = overall_confidence > 0.3

            return ReasoningChain(
                chain_id=chain_id,
                steps=steps,
                final_conclusion=final_conclusion,
                overall_confidence=round(overall_confidence, 3),
                is_valid=is_valid,
            )

    # ------------------------------------------------------------------
    # 유틸리티 메서드
    # ------------------------------------------------------------------

    @staticmethod
    def _split_sentences(text: str) -> list[str]:
        """텍스트를 문장으로 분할한다."""
        import re
        sentence_endings = re.compile(r"[.!?…]+[\s\n]+")
        sentences = sentence_endings.split(text)
        return [s.strip() for s in sentences if s.strip()]

    def get_causal_relations(self) -> list[CausalRelation]:
        """저장된 인과 관계 목록을 반환한다."""
        with self._lock:
            return list(self._causal_relations)

    def get_contradictions(self) -> list[Contradiction]:
        """저장된 모순 관계 목록을 반환한다."""
        with self._lock:
            return list(self._contradictions)

    def clear(self) -> None:
        """저장된 모든 관계를 초기화한다."""
        with self._lock:
            self._causal_relations.clear()
            self._contradictions.clear()

    # ------------------------------------------------------------------
    # 상태 직렬화 (모듈 간 연동 및 영속성 지원)
    # ------------------------------------------------------------------

    def to_dict(self) -> dict:
        """엔진 상태를 직렬화 가능한 딕셔너리로 변환한다."""
        with self._lock:
            return {
                "max_reasoning_steps": self.max_reasoning_steps,
                "causal_relations": [r.to_dict() for r in self._causal_relations],
                "contradictions": [c.to_dict() for c in self._contradictions],
            }

    @classmethod
    def from_dict(cls, data: dict) -> "LogicalReasoner":
        """딕셔너리에서 엔진 상태를 복원한다."""
        instance = cls(max_reasoning_steps=data.get("max_reasoning_steps", 10))
        for cr in data.get("causal_relations", []):
            instance._causal_relations.append(CausalRelation.from_dict(cr))
        for cd in data.get("contradictions", []):
            instance._contradictions.append(Contradiction.from_dict(cd))
        return instance

    def get_state(self) -> dict:
        """외부 저장소 연동을 위한 상태 스냅샷을 반환한다."""
        return self.to_dict()

    def set_state(self, state: dict) -> None:
        """외부 저장소에서 복원된 상태를 적용한다."""
        restored = LogicalReasoner.from_dict(state)
        with self._lock:
            self._causal_relations = restored._causal_relations
            self._contradictions = restored._contradictions
            self.max_reasoning_steps = restored.max_reasoning_steps