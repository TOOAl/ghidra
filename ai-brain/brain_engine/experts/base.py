"""상황 변수 추출 전문가 기본 클래스.

모든 전문가는 이 클래스를 상속받아 구현한다.
NFR 설계의 "기능적 모방" 원칙: 뇌 영역 이름을 복제하기보다,
각 변수 추출이라는 계산 기능을 독립 모듈로 번역한다.
"""

from __future__ import annotations

import re
from abc import ABC, abstractmethod
from typing import Optional


class ExpertContext:
    """전문가 간 공유 컨텍스트 (전역 작업공간의 일부).

    언어 패턴, 이미 캡처된 값(상호 배타성 확인용), 언어 정보 등을 보유한다.
    """

    def __init__(
        self,
        language: str,
        patterns: dict,
        binding,
        stopwords: set[str] | None = None,
    ) -> None:
        self.language = language
        self.patterns = patterns
        self.binding = binding  # SituationBinding 인스턴스
        self.stopwords = stopwords or set()

        # 이미 캡처된 값들 (다른 전문가와의 상호 배타성 확인용)
        self.captured: dict[str, set[str]] = {
            '시간': set(),
            '장소': set(),
            '행위자': set(),
            '목적': set(),
            '수단': set(),
            '조건': set(),
            '결과': set(),
        }

        # 캡처된 값의 어간 (동사 상호 배타성용)
        self.captured_lemmas: dict[str, set[str]] = {
            k: set() for k in self.captured
        }

    def is_captured(self, variable_type: str, value: str) -> bool:
        """해당 변수 타입에 이미 캡처된 값인지 확인한다."""
        return value in self.captured.get(variable_type, set())

    def add_captured(self, variable_type: str, value: str) -> None:
        """캡처된 값 등록."""
        self.captured.setdefault(variable_type, set()).add(value)

    def add_captured_lemma(self, variable_type: str, lemma: str) -> None:
        """캡처된 동사 어간 등록 (결과-목적 상호 배타성용)."""
        self.captured_lemmas.setdefault(variable_type, set()).add(lemma)

    def get_captured_lemmas(self, variable_type: str) -> set[str]:
        """해당 변수 타입의 캡처된 어간들을 반환한다."""
        return self.captured_lemmas.get(variable_type, set())


class VariableExpert(ABC):
    """단일 상황 변수 추출 전문가 기본 클래스.

    서브클래스는 extract()를 구현해야 한다.
    """

    VARIABLE_TYPE: str = ''  # 예: '행위자', '장소', ...

    def __init__(self, context: ExpertContext) -> None:
        self.ctx = context
        self.language = context.language
        self.patterns = context.patterns
        self.binding = context.binding

    @abstractmethod
    def extract(self, text: str) -> None:
        """텍스트에서 해당 변수를 추출해 binding에 추가한다."""
        raise NotImplementedError

    # ------------------------------------------------------------------
    # 공통 헬퍼
    # ------------------------------------------------------------------

    def _clean(self, value: str) -> str:
        """값 정리 (구두점/공백/불용어 제거)."""
        value = value.strip()
        if not value:
            return ''
        value = value.strip('.,!?:;\"[]{}<>').strip()
        if value.lower() in self.ctx.stopwords:
            return ''
        return value

    def _is_meaningful(self, value: str, min_len: int = 2) -> bool:
        """값이 의미 있는지 확인 (최소 길이, 숫자만 배제)."""
        if not value or len(value) < min_len:
            return False
        if value.isdigit():
            return False
        return True

    def _add_unique(self, variable_type: str, value: str) -> bool:
        """중복되지 않으면 binding에 추가하고 True 반환."""
        cleaned = self._clean(value)
        if not cleaned or not self._is_meaningful(cleaned):
            return False
        if self.ctx.is_captured(variable_type, cleaned):
            return False
        # SituationBinding에 추가
        target = getattr(self.binding, variable_type, None)
        if target is None:
            return False
        if cleaned not in target:
            target.append(cleaned)
            self.ctx.add_captured(variable_type, cleaned)
            return True
        return False

    def _compile(self, pattern_str: str, flags: int = 0) -> Optional[re.Pattern]:
        """정규식 컴파일 (에러 시 None 반환)."""
        if not pattern_str:
            return None
        try:
            return re.compile(pattern_str, flags)
        except re.error:
            return None

    def _get_pattern(self, key: str, default: str = '') -> str:
        """patterns에서 정규식 문자열을 안전하게 가져온다."""
        return str(self.patterns.get(key, default))

    def _get_keywords(self, key: str) -> tuple:
        """patterns에서 키워드 튜플을 가져온다."""
        return tuple(self.patterns.get(key, []))

    def _get_stopwords(self, key: str) -> set[str]:
        """patterns에서 불용어 세트를 가져온다."""
        return set(self.patterns.get(key, []))

    def _split_sentences(self, text: str) -> list[str]:
        """문장 단위로 분할 (구두점 보존)."""
        return re.split(r'([.!?]+)', text)
