"""
정적 분석 검증 레이어 (Static Analysis Verification Layer)

OpenCodeReview 하이브리드 아키텍처 패턴을 적용:
  - 최전선: 확정적 정적 분석 (확률 기반 아님, 수학적 검증)
  - 후방: 지능형 신경망 일반화 (확률 기반)

이 레이어는 RuleBasedExtractor의 추출 결과를 수신하여,
신경망 일반화기에 전달되기 전에 확정적 규칙으로 검증한다.
검증에 실패한 항목은 신뢰도를 낮추거나 무효화한다.

순수 Python/PyTorch 구현, 외부 의존 없음.

모든 검증 패턴(형식 패턴, 부정 패턴, 가정 패턴, 상호 배타성 쌍)은
설정 파일(brain_config.json)의 static_verifier 섹션에서 로드된다.
"""

from __future__ import annotations

import re
import threading
from dataclasses import dataclass, field
from typing import Optional

from brain_engine.config_loader import ConfigLoader


@dataclass
class VerificationResult:
    """검증 결과.

    Attributes:
        var_name: 검증 대상 변수명
        value: 추출된 값
        original_confidence: 검증 전 신뢰도
        verified_confidence: 검증 후 신뢰도 (조정됨)
        is_valid: 검증 통과 여부
        reasons: 검증 사유 리스트
    """

    var_name: str
    value: Optional[str]
    original_confidence: float
    verified_confidence: float
    is_valid: bool
    reasons: list[str] = field(default_factory=list)


class StaticVerificationLayer:
    """확정적 정적 분석 검증 레이어.

    RuleBasedExtractor의 추출 결과를 검증하여,
    신경망 일반화기에 전달되기 전에 오탐지를 걸러낸다.

    모든 검증 규칙은 확률 기반이 아닌 확정적 규칙을 따른다.
    검증 패턴(형식, 부정, 가정, 상호 배타성)은 설정 파일에서 로드된다.
    """

    def __init__(
        self,
        enabled: bool = True,
        config_loader: Optional[ConfigLoader] = None,
        min_confidence_threshold: Optional[float] = None,
        negation_penalty: Optional[float] = None,
        hypothesis_penalty: Optional[float] = None,
        format_mismatch_penalty: Optional[float] = None,
        cross_variable_penalty: Optional[float] = None,
    ) -> None:
        if config_loader is None:
            raise ValueError(
                "StaticVerificationLayer requires a config_loader instance. "
                "Pass config_loader=ConfigLoader(...) or inject it from the model."
            )
        self.config_loader = config_loader

        self.enabled = enabled
        self.min_confidence_threshold = (
            min_confidence_threshold
            if min_confidence_threshold is not None
            else self.config_loader.get_float(
                "static_verifier", "min_confidence_threshold", 0.3
            )
        )
        self.negation_penalty = (
            negation_penalty
            if negation_penalty is not None
            else self.config_loader.get_float(
                "static_verifier", "negation_penalty", 0.3
            )
        )
        self.hypothesis_penalty = (
            hypothesis_penalty
            if hypothesis_penalty is not None
            else self.config_loader.get_float(
                "static_verifier", "hypothesis_penalty", 0.5
            )
        )
        self.format_mismatch_penalty = (
            format_mismatch_penalty
            if format_mismatch_penalty is not None
            else self.config_loader.get_float(
                "static_verifier", "format_mismatch_penalty", 0.4
            )
        )
        self.cross_variable_penalty = (
            cross_variable_penalty
            if cross_variable_penalty is not None
            else self.config_loader.get_float(
                "static_verifier", "cross_variable_penalty", 0.5
            )
        )
        self._lock = threading.RLock()

        # 설정 파일에서 검증 패턴 로드 (하드코딩 제거)
        self._var_format_patterns = self.config_loader.get_dict(
            "static_verifier", "var_format_patterns", {}
        )
        self._negation_patterns = self.config_loader.get_dict(
            "static_verifier", "negation_patterns", {}
        )
        self._hypothesis_patterns = self.config_loader.get_dict(
            "static_verifier", "hypothesis_patterns", {}
        )
        self._mutually_exclusive_pairs = self.config_loader.get_list(
            "static_verifier", "mutually_exclusive_pairs", []
        )

        # 통계
        self.stats = {
            "total_verified": 0,
            "passed": 0,
            "failed": 0,
            "confidence_adjusted": 0,
        }

    # ------------------------------------------------------------------
    # 메인 검증 메서드
    # ------------------------------------------------------------------

    def verify(
        self,
        extraction_results: dict[str, tuple[Optional[str], float]],
        text: str,
        lang: str = "ko",
    ) -> dict[str, VerificationResult]:
        """추출 결과를 정적 분석으로 검증한다.

        Args:
            extraction_results: RuleBasedExtractor의 출력 (변수명 -> (값, 신뢰도))
            text: 원본 텍스트
            lang: 언어 코드

        Returns:
            변수명 -> VerificationResult 매핑
        """
        self.stats["total_verified"] += 1

        if not self.enabled:
            return {
                var: VerificationResult(
                    var_name=var,
                    value=val,
                    original_confidence=conf,
                    verified_confidence=conf,
                    is_valid=True,
                    reasons=["검증 레이어 비활성화"],
                )
                for var, (val, conf) in extraction_results.items()
            }

        text_lower = text.lower()
        results: dict[str, VerificationResult] = {}

        # 1단계: 개별 변수 검증
        individual_results: dict[str, VerificationResult] = {}
        for var_name, (value, confidence) in extraction_results.items():
            result = self._verify_single(
                var_name, value, confidence, text_lower, lang
            )
            individual_results[var_name] = result
            results[var_name] = result

        # 2단계: 교차 변수 일관성 검증
        self._verify_cross_variable_consistency(results, text_lower, lang)

        # 통계 업데이트 (락 보호)
        with self._lock:
            for result in results.values():
                if result.is_valid:
                    self.stats["passed"] += 1
                else:
                    self.stats["failed"] += 1
                if result.verified_confidence != result.original_confidence:
                    self.stats["confidence_adjusted"] += 1

        return results

    def _verify_single(
        self,
        var_name: str,
        value: Optional[str],
        confidence: float,
        text_lower: str,
        lang: str,
    ) -> VerificationResult:
        """단일 변수에 대한 정적 검증."""
        reasons: list[str] = []
        verified_confidence = confidence
        is_valid = True

        if value is None:
            return VerificationResult(
                var_name=var_name,
                value=None,
                original_confidence=confidence,
                verified_confidence=0.0,
                is_valid=False,
                reasons=["값 없음 (추출 실패)"],
            )

        # 1) 형식 검증: 변수별 허용 패턴과 일치하는지 확인
        format_ok = self._check_format(value, var_name)
        if not format_ok:
            verified_confidence *= self.format_mismatch_penalty
            reasons.append(f"형식 불일치: '{value}'는 {var_name} 패턴과 미일치")
            is_valid = False

        # 2) 부정 탐지: 텍스트에 부정 패턴이 있으면 신뢰도 대폭 하락
        if self._detect_negation(text_lower, lang, value):
            verified_confidence *= self.negation_penalty
            reasons.append("부정 표현 탐지: 추출 값이 부정 문맥에 있음")
            is_valid = False

        # 3) 가정 탐지: 가설적 표현이면 신뢰도 하락
        if self._detect_hypothesis(text_lower, lang, value):
            verified_confidence *= self.hypothesis_penalty
            reasons.append("가정 표현 탐지: 추출 값이 불확실 문맥에 있음")

        # 4) 임계값 검증: 조정된 신뢰도가 임계값 미만이면 무효화
        if verified_confidence < self.min_confidence_threshold:
            is_valid = False
            reasons.append(f"신뢰도 임계값 미달: {verified_confidence:.2f} < {self.min_confidence_threshold}")

        return VerificationResult(
            var_name=var_name,
            value=value if is_valid else None,
            original_confidence=confidence,
            verified_confidence=verified_confidence,
            is_valid=is_valid,
            reasons=reasons,
        )

    def _verify_cross_variable_consistency(
        self,
        results: dict[str, VerificationResult],
        text_lower: str,
        lang: str,
    ) -> None:
        """교차 변수 일관성 검증: 같은 값이 두 변수에 추출되면 suspicious."""
        for var_a, var_b in self._mutually_exclusive_pairs:
            result_a = results.get(var_a)
            result_b = results.get(var_b)
            if (
                result_a is None
                or result_b is None
                or not result_a.is_valid
                or not result_b.is_valid
                or result_a.value is None
                or result_b.value is None
            ):
                continue
            if result_a.value == result_b.value:
                # 같은 값이 두 변수에 추출됨 → 둘 다 신뢰도 하향
                penalty = self.cross_variable_penalty
                result_a.verified_confidence *= penalty
                result_b.verified_confidence *= penalty
                result_a.reasons.append(
                    f"교차 변수 충돌: '{result_a.value}'가 {var_a}와 {var_b}에 중복 추출"
                )
                result_b.reasons.append(
                    f"교차 변수 충돌: '{result_b.value}'가 {var_b}와 {var_a}에 중복 추출"
                )
                # 임계값 재검사
                if result_a.verified_confidence < self.min_confidence_threshold:
                    result_a.is_valid = False
                    result_a.value = None
                if result_b.verified_confidence < self.min_confidence_threshold:
                    result_b.is_valid = False
                    result_b.value = None

    # ------------------------------------------------------------------
    # 개별 검증 규칙
    # ------------------------------------------------------------------

    def _check_format(self, value: str, var_name: str) -> bool:
        """값이 변수별 허용 형식 패턴과 일치하는지 확인."""
        patterns = self._var_format_patterns.get(var_name, [])
        if not patterns:
            return True  # 패턴이 정의되지 않으면 통과
        value_lower = value.lower()
        return any(re.search(p, value_lower) for p in patterns)

    def _detect_negation(
        self, text_lower: str, lang: str, value: str
    ) -> bool:
        """추출 값 주변에 부정 표현이 있는지 확인."""
        patterns = self._negation_patterns.get(lang, [])
        if not patterns:
            return False
        # 값이 텍스트에 나타나는 위치를 찾고, 주변에 부정 표현이 있는지 확인
        idx = text_lower.find(value.lower())
        if idx == -1:
            return False
        # 값 앞뒤 20자 윈도우에서 부정 탐지
        start = max(0, idx - 20)
        end = min(len(text_lower), idx + len(value) + 20)
        window = text_lower[start:end]
        return any(re.search(p, window) for p in patterns)

    def _detect_hypothesis(
        self, text_lower: str, lang: str, value: str
    ) -> bool:
        """추출 값 주변에 가정 표현이 있는지 확인."""
        patterns = self._hypothesis_patterns.get(lang, [])
        if not patterns:
            return False
        idx = text_lower.find(value.lower())
        if idx == -1:
            return False
        start = max(0, idx - 20)
        end = min(len(text_lower), idx + len(value) + 20)
        window = text_lower[start:end]
        return any(re.search(p, window) for p in patterns)

    # ------------------------------------------------------------------
    # 통계 및 유틸리티
    # ------------------------------------------------------------------

    def get_stats(self) -> dict:
        """검증 레이어 통계를 반환."""
        with self._lock:
            total = max(self.stats["total_verified"], 1)
            return {
                **self.stats,
                "pass_rate": self.stats["passed"] / total,
                "fail_rate": self.stats["failed"] / total,
                "adjustment_rate": self.stats["confidence_adjusted"] / total,
            }

    def reset_stats(self) -> None:
        """통계를 초기화한다."""
        with self._lock:
            self.stats = {
                "total_verified": 0,
                "passed": 0,
                "failed": 0,
                "confidence_adjusted": 0,
            }


# ------------------------------------------------------------------
# 편의 함수: RuleBasedExtractor 출력에 직접 적용
# ------------------------------------------------------------------


def verify_extraction(
    extraction_results: dict[str, tuple[Optional[str], float]],
    text: str,
    lang: str = "ko",
    verifier: Optional[StaticVerificationLayer] = None,
) -> dict[str, tuple[Optional[str], float]]:
    """추출 결과를 정적 분석 검증 레이어를 통과시킨 후,
    (값, 신뢰도) 딕셔너리 형태로 반환한다.

    Args:
        extraction_results: RuleBasedExtractor의 출력
        text: 원본 텍스트
        lang: 언어 코드
        verifier: 정적 검증 레이어 인스턴스 (None이면 새로 생성하지 않음)

    Returns:
        검증된 (값, 신뢰도) 딕셔너리. 무효화된 항목은 (None, 0.0).

    Raises:
        ValueError: verifier가 None인 경우 (설정 파일 의존성 주입 필요)
    """
    if verifier is None:
        raise ValueError(
            "verify_extraction requires a StaticVerificationLayer instance. "
            "Create one with config_loader and pass it."
        )

    results = verifier.verify(extraction_results, text, lang)
    return {
        var: (result.value if result.is_valid else None, result.verified_confidence)
        for var, result in results.items()
    }


def get_verification_report(
    extraction_results: dict[str, tuple[Optional[str], float]],
    text: str,
    lang: str = "ko",
    verifier: Optional[StaticVerificationLayer] = None,
) -> dict[str, VerificationResult]:
    """상세 검증 보고서를 반환한다."""
    if verifier is None:
        raise ValueError(
            "get_verification_report requires a StaticVerificationLayer instance."
        )
    return verifier.verify(extraction_results, text, lang)