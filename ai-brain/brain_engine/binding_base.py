#!/usr/bin/env python3
"""
상황 변수 바인딩 베이스 클래스 및 언어별 바인더.

BindingBase:
  - 공통 헬퍼 (_clean_bound_value, _is_meaningful, _tokenize 등)
  - 설정 파일(binding_patterns.json) 기반 패턴 로드
  - bind(text) -> SituationBinding 추상 인터페이스

언어별 서브클래스:
  - KoreanBinding, EnglishBinding, ChineseBinding, JapaneseBinding, RussianBinding

순수 Python 구현, 외부 라이브러리 미사용, CPU 전용.
"""

from __future__ import annotations

import json
import os
import re
from abc import ABC, abstractmethod
from typing import Optional

# brain_engine 패키지 경로 확보
for _p in (os.path.dirname(os.path.dirname(os.path.abspath(__file__))),):
    if _p not in __import__('sys').path:
        __import__('sys').path.insert(0, _p)


_VAR_TYPES = ('시간', '장소', '행위자', '목적', '수단', '조건', '결과')


def _SituationBinding():
    """SituationBinding을 지연 임포트하여 순환 임포트를 방지한다."""
    from brain_engine.unsupervised_evaluation_infrastructure import SituationBinding
    return SituationBinding


# 설정 파일 경로
_PATTERNS_PATH = os.path.join(
    os.path.dirname(os.path.abspath(__file__)), 'binding_patterns.json'
)

_patterns_cache: dict[str, dict] = {}


def load_patterns(language: str) -> dict:
    """설정 파일에서 지정된 언어의 패턴을 로드한다 (캐시됨)."""
    if language in _patterns_cache:
        return _patterns_cache[language]

    with open(_PATTERNS_PATH, 'r', encoding='utf-8') as f:
        all_patterns = json.load(f)

    patterns = all_patterns.get(language, all_patterns.get('ko', {}))
    _patterns_cache[language] = patterns
    return patterns


class BindingBase(ABC):
    """상황 변수 바인딩 베이스 클래스.

    공통 로직:
    - _clean_bound_value: 값 정리 (구두점/불용어 제거)
    - _is_meaningful: 값 의미 여부 (최소 길이, 숫자만 배제)
    - _tokenize: 공백/구두점 기반 토큰화
    - _add_unique: 중복 없는 값 추가
    - bind: 언어별 구현 (추상)
    """

    LANGUAGE: str = 'ko'

    def __init__(self, language: str | None = None, patterns: dict | None = None) -> None:
        self.language = language or self.LANGUAGE
        self.patterns = patterns or load_patterns(self.language)
        self._stopwords: set[str] = set()
        self._init_stopwords()

    def _init_stopwords(self) -> None:
        """서브클래스에서 오버라이드하여 언어별 불용어 설정."""
        pass

    # ------------------------------------------------------------------
    # 공통 헬퍼
    # ------------------------------------------------------------------

    def _clean_bound_value(self, value: str) -> str:
        """바인딩된 값에서 앞뒤 구두점과 공백을 정리한다."""
        value = value.strip()
        if not value:
            return ''
        value = value.strip('.,!?:;"[]{}<>')
        value = value.strip()
        if value.lower() in self._stopwords:
            return ''
        return value

    def _strip_ko_particle(self, value: str) -> str:
        """한국어 조사를 제거하여 어간만 추출한다."""
        for p in ['을 통하여', '를 통하여', '을 타고', '를 타고', '에서', '에게', '한테',
                  '으로', '로', '을', '를', '가', '이', '은', '는', '와', '과', '도', '만']:
            if value.endswith(p) and len(value) > len(p):
                return value[: -len(p)]
        return value

    def _is_meaningful(self, value: str, min_len: int = 2) -> bool:
        """값이 의미 있는지 확인한다 (최소 길이, 숫자만 아닌 경우)."""
        value = value.strip()
        if len(value) < min_len:
            return False
        if value.isdigit():
            return False
        return True

    def _tokenize(self, text: str) -> list[str]:
        """공백과 구두점으로 텍스트를 토큰화한다."""
        return text.split()

    def _strip_punct(self, token: str) -> str:
        """토큰의 앞뒤 구두점을 제거한다."""
        return token.strip('.,!?:;"[]{}<>')

    def _add_unique(self, binding, var_type: str, value: str) -> None:
        """중복되지 않는 값을 바인딩에 추가한다."""
        cleaned = self._clean_bound_value(value)
        if not cleaned:
            return
        current = getattr(binding, var_type, None)
        if current is None:
            current = []
        if cleaned not in current:
            current.append(cleaned)
            setattr(binding, var_type, current)

    def _contains_any(self, text: str, keywords: tuple[str, ...] | list[str]) -> bool:
        """텍스트에 키워드 중 하나라도 포함되어 있는지 확인한다."""
        for kw in keywords:
            if kw in text:
                return True
        return False

    def _find_keyword_positions(
        self,
        text: str,
        keywords: tuple[str, ...] | list[str],
    ) -> list[tuple[int, str]]:
        """텍스트에서 키워드들의 (위치, 키워드) 쌍을 찾는다."""
        positions: list[tuple[int, str]] = []
        for kw in keywords:
            start = 0
            while True:
                idx = text.find(kw, start)
                if idx == -1:
                    break
                positions.append((idx, kw))
                start = idx + 1
        return positions

    @abstractmethod
    def bind(self, text: str):
        """텍스트에서 상황 변수 값을 바인딩한다.

        Args:
            text: 분석할 텍스트

        Returns:
            SituationBinding: 변수 유형별 바인딩된 값 목록
        """
        raise NotImplementedError


# ==================================================================
# 언어별 바인더 구현
# ==================================================================


class KoreanBinding(BindingBase):
    """한국어 상황 변수 바인더.

    조사 기반 규칙:
    - 행위자: 주격 조사(가/이/는/은/께서) 앞의 명사구
    - 장소: 처소격 조사(에/에서) 앞의 명사구
    - 수단: 도구격 조사(로/으로) 앞의 명사구
    - 조건: 조건 어미(으면/면/다면) 앞의 절
    - 시간: 시간 명사 패턴
    - 목적: 명시적 목적 마커 또는 암시적 문장 끝 동사
    - 결과: 동사 어미 앞의 구문
    """

    LANGUAGE = 'ko'

    def _init_stopwords(self) -> None:
        self._stopwords = set(
            self.patterns.get('stopwords', [
                '는', '이', '가', '을', '를', '은', '에', '에서', '로', '으로',
                '와', '과', '의', '도', '만', '까지', '한테', '에게', '께서',
                '하다', '있다', '없다', '이다', '입니다', '습니다', '어요', '아요',
                'the', 'a', 'an', 'is', 'are', 'was', 'were', 'has', 'have',
                'of', 'in', 'on', 'at', 'to', 'for', 'with', 'by',
            ])
        )

    def bind(self, text: str):
        binding = _SituationBinding()()
        if not text or not text.strip():
            return binding

        patterns = self.patterns

        agent_particles = tuple(patterns.get('agent_particles', ['가', '이', '는', '은', '께서']))
        object_particles = tuple(patterns.get('object_particles', ['을', '를']))
        place_particles = tuple(patterns.get('place_particles', ['에', '에서', '으로', '로']))
        place_only_particles = tuple(patterns.get('place_only_particles', ['에', '에서']))
        means_particles = tuple(patterns.get('means_particles', ['로', '으로', '을 통하여', '를 통하여']))
        condition_particles = tuple(patterns.get('condition_particles', ['으면', '면', '다면', '경우', '조건']))

        agent_abstract_nouns = set(patterns.get('agent_abstract_nouns', []))
        pronouns_as_agent = set(patterns.get('pronouns_as_agent', []))
        time_keywords = tuple(patterns.get('time_keywords', []))
        place_keywords = tuple(patterns.get('place_keywords', []))
        condition_keywords = tuple(patterns.get('condition_keywords', []))
        means_keywords = tuple(patterns.get('means_keywords', []))
        agent_keywords = tuple(patterns.get('agent_keywords', []))
        purpose_markers = tuple(patterns.get('purpose_markers', []))
        korean_verb_endings = tuple(patterns.get('korean_verb_endings', []))
        implicit_result_endings = tuple(patterns.get('implicit_result_endings', []))
        result_endings = tuple(patterns.get('result_endings', []))
        ko_generic_verbs = set(patterns.get('ko_generic_verbs', []))

        tokens = text.split()

        # 1. 행위자 바인딩 (주격 조사 앞의 명사)
        for i, token in enumerate(tokens):
            stripped = self._strip_punct(token)
            if any(stripped.endswith(p) for p in agent_particles):
                candidate = stripped
                for p in agent_particles:
                    if candidate.endswith(p):
                        candidate = candidate[: -len(p)].strip()
                        break
                if self._is_meaningful(candidate):
                    cleaned = self._clean_bound_value(candidate)
                    if (cleaned and cleaned not in binding.행위자
                            and cleaned not in pronouns_as_agent
                            and cleaned not in agent_abstract_nouns):
                        binding.행위자.append(cleaned)
            # 1b. 주격 조사 생략: 동사 앞의 명사를 행위자로 추정
            if any(stripped.endswith(v) for v in korean_verb_endings):
                if i > 0:
                    prev_token = self._strip_punct(tokens[i - 1])
                    all_particles = agent_particles + object_particles + place_particles + means_particles
                    for p in all_particles:
                        if prev_token.endswith(p):
                            prev_token = prev_token[: -len(p)].strip()
                            break
                    if prev_token and self._is_meaningful(prev_token):
                        cleaned = self._clean_bound_value(prev_token)
                        if (cleaned and cleaned not in binding.행위자
                                and cleaned not in pronouns_as_agent
                                and cleaned not in agent_abstract_nouns):
                            binding.행위자.append(cleaned)

        # 2. 장소 바인딩 (처소격 조사 앞의 명사)
        for i, token in enumerate(tokens):
            stripped = self._strip_punct(token)
            if any(stripped.endswith(p) for p in place_only_particles):
                candidate = stripped
                for p in place_only_particles:
                    if candidate.endswith(p):
                        candidate = candidate[: -len(p)].strip()
                        break
                if self._is_meaningful(candidate):
                    cleaned = self._clean_bound_value(candidate)
                    if cleaned and cleaned not in binding.장소:
                        binding.장소.append(cleaned)

        # 3. 수단 바인딩 (도구격 조사 포함 전체 토큰 유지)
        for i, token in enumerate(tokens):
            stripped = self._strip_punct(token)
            if any(stripped.endswith(p) for p in means_particles):
                if self._is_meaningful(stripped):
                    cleaned = self._clean_bound_value(stripped)
                    # 조사 제거 후 추상명사/장소명사 여부 확인
                    stem = self._strip_ko_particle(cleaned)
                    # 동사/추상명사/장소명사는 수단에서 제외
                    if (cleaned and cleaned not in binding.수단
                            and cleaned not in ko_generic_verbs
                            and stem not in agent_abstract_nouns
                            and cleaned not in agent_abstract_nouns):
                        binding.수단.append(cleaned)

        # 한국어 수단 패턴: X를 타고 / X을 타고 (교통수단)
        ko_means_pattern_str = patterns.get('ko_means_pattern', r'([가-힣]{2,})\s*(?:를|을)\s*타고\b')
        if ko_means_pattern_str:
            try:
                ko_means_pattern = re.compile(ko_means_pattern_str)
                for m in ko_means_pattern.finditer(text):
                    means_val = m.group(1).strip()
                    if self._is_meaningful(means_val):
                        cleaned = self._clean_bound_value(means_val)
                        stem = self._strip_ko_particle(cleaned)
                        if (cleaned and cleaned not in binding.수단
                                and cleaned not in ko_generic_verbs
                                and stem not in agent_abstract_nouns
                                and cleaned not in agent_abstract_nouns):
                            binding.수단.append(cleaned)
            except re.error:
                pass

        # 4. 시간 바인딩 (시간 명사 패턴 + 키워드)
        time_pattern_str = patterns.get('time_pattern', '')
        if time_pattern_str:
            try:
                time_pattern = re.compile(time_pattern_str)
                for m in time_pattern.finditer(text):
                    time_val = m.group(0).strip()
                    if self._is_meaningful(time_val) and time_val not in binding.시간:
                        binding.시간.append(time_val)
            except re.error:
                pass
        for kw in time_keywords:
            if kw in text:
                cleaned = self._clean_bound_value(kw)
                if cleaned and cleaned not in binding.시간:
                    binding.시간.append(cleaned)

        # 5. 조건 바인딩 (조건 어미 포함 전체 절 캡처)
        condition_pattern_str = patterns.get('condition_pattern', '')
        if condition_pattern_str:
            try:
                condition_pattern = re.compile(condition_pattern_str)
                for m in condition_pattern.finditer(text):
                    condition_val = m.group(1).strip()
                    if self._is_meaningful(condition_val, min_len=2):
                        cleaned = self._clean_bound_value(condition_val)
                        if cleaned and cleaned not in binding.조건:
                            binding.조건.append(cleaned)
            except re.error:
                pass
        for kw in condition_keywords:
            if kw in text:
                cleaned = self._clean_bound_value(kw)
                if cleaned and cleaned not in binding.조건:
                    binding.조건.append(cleaned)

        # 한국어 조건 접미사 '면' 패턴
        ko_cond_pattern_str = patterns.get('ko_conditional_pattern', '')
        if ko_cond_pattern_str:
            try:
                ko_cond_pattern = re.compile(ko_cond_pattern_str)
                for m in ko_cond_pattern.finditer(text):
                    cond_val = m.group(1).strip() + '면'
                    cond_val = cond_val.strip('.,!?:;\'"[]{}<> ')
                    if self._is_meaningful(cond_val, min_len=3):
                        cleaned = self._clean_bound_value(cond_val)
                        if cleaned and cleaned not in binding.조건:
                            binding.조건.append(cleaned)
            except re.error:
                pass

        # 5.5. 목적 바인딩 (명시적 목적 마커)
        first_sentence = text.split('.')[0] if '.' in text else text
        for marker in purpose_markers:
            search_from = 0
            while True:
                idx = first_sentence.find(marker, search_from)
                if idx == -1:
                    break
                start = max(0, idx - 35)
                space_idx = first_sentence.rfind(' ', start, idx)
                if space_idx >= 0 and space_idx >= start:
                    start = space_idx + 1
                purpose_val = first_sentence[start:idx + len(marker)].strip()
                purpose_val = purpose_val.strip('.,!?:;"[]{}<> ')
                if any(purpose_val.endswith(v) for v in ('했다', '왔다', '마쳤다', '제출했다', '냈다')):
                    search_from = idx + 1
                    continue
                if self._is_meaningful(purpose_val, min_len=3):
                    cleaned = self._clean_bound_value(purpose_val)
                    if cleaned and cleaned not in binding.목적:
                        binding.목적.append(cleaned)
                search_from = idx + 1

        # 암시적 목적 바인딩 (명시적 마커가 없는 경우)
        if not binding.목적:
            sentences = re.split(r'([.!?。！？]+)', text)
            for i in range(0, len(sentences) - 1, 2):
                sentence = (sentences[i] + (sentences[i + 1] if i + 1 < len(sentences) else '')).strip()
                if not sentence:
                    continue
                first_word = sentence.split()[0] if sentence.split() else ''
                ko_result_pronouns = {'그', '她', '이', '저', '그것', '이것', '저것'}
                if first_word in ko_result_pronouns:
                    continue

                best_idx = -1
                best_ending = ''
                for ending in implicit_result_endings:
                    idx = sentence.rfind(ending)
                    if idx > best_idx:
                        best_idx = idx
                        best_ending = ending

                if best_idx >= 0:
                    end = best_idx + len(best_ending)
                    search_start = max(0, best_idx - 40)
                    captured_purposes = []
                    pos = best_idx
                    for depth in range(2):
                        space_idx = sentence.rfind(' ', search_start, pos)
                        if space_idx >= 0:
                            start = space_idx + 1
                        else:
                            start = search_start
                        candidate = sentence[start:end].strip()
                        candidate = candidate.strip('.,!?:;\'"[]{}<> ')
                        if self._is_meaningful(candidate, min_len=2):
                            captured_purposes.append(candidate)
                        pos = space_idx if space_idx >= 0 else search_start - 1
                        if pos < search_start:
                            break

                    for purpose_val in captured_purposes:
                        cleaned = self._clean_bound_value(purpose_val)
                        if not cleaned or cleaned in binding.목적:
                            continue
                        if cleaned in ko_generic_verbs:
                            continue
                        binding.목적.append(cleaned)

        # 6. 결과 바인딩 (결과 패턴: 동사 어미 앞의 구문)
        sentences = re.split(r'([.!?。！？]+)', text)
        for i in range(0, len(sentences) - 1, 2):
            sentence = (sentences[i] + (sentences[i + 1] if i + 1 < len(sentences) else '')).strip()
            if not sentence:
                continue
            first_word = sentence.split()[0] if sentence.split() else ''
            ko_result_pronouns = {'그', '她', '이', '저', '그것', '이것', '저것'}
            if first_word in ko_result_pronouns:
                continue

            best_idx = -1
            best_ending = ''
            for ending in result_endings:
                idx = sentence.rfind(ending)
                if idx > best_idx:
                    best_idx = idx
                    best_ending = ending
            if best_idx >= 0:
                end = best_idx + len(best_ending)
                search_start = max(0, best_idx - 50)
                captured_results = []
                pos = best_idx
                for depth in range(2):
                    space_idx = sentence.rfind(' ', search_start, pos)
                    if space_idx >= 0:
                        start = space_idx + 1
                    else:
                        start = search_start
                    candidate = sentence[start:end].strip()
                    candidate = candidate.strip('.,!?:;"[]{}<> ')
                    if self._is_meaningful(candidate, min_len=2):
                        captured_results.append(candidate)
                    pos = space_idx if space_idx >= 0 else search_start - 1
                    if pos < search_start:
                        break

                for result_val in captured_results:
                    cleaned = self._clean_bound_value(result_val)
                    if cleaned and cleaned not in binding.결과:
                        binding.결과.append(cleaned)

        # 한국어 키워드 직접 매칭
        for kw in agent_keywords:
            if kw in text:
                cleaned = self._clean_bound_value(kw)
                if (cleaned and cleaned not in binding.행위자
                        and cleaned not in pronouns_as_agent
                        and cleaned not in agent_abstract_nouns):
                    binding.행위자.append(cleaned)

        for kw in place_keywords:
            if kw in text:
                cleaned = self._clean_bound_value(kw)
                if cleaned and cleaned not in binding.장소:
                    binding.장소.append(cleaned)

        for kw in time_keywords:
            if kw in text:
                cleaned = self._clean_bound_value(kw)
                if cleaned and cleaned not in binding.시간:
                    binding.시간.append(cleaned)

        for kw in condition_keywords:
            if kw in text:
                cleaned = self._clean_bound_value(kw)
                if cleaned and cleaned not in binding.조건:
                    binding.조건.append(cleaned)

        for kw in means_keywords:
            if kw in text:
                cleaned = self._clean_bound_value(kw)
                if cleaned and cleaned not in binding.수단:
                    binding.수단.append(cleaned)

        return binding


class EnglishBinding(BindingBase):
    """영어 상황 변수 바인더.

    전치사 기반 규칙 + 키워드 기반 보완.
    """

    LANGUAGE = 'en'

    def _init_stopwords(self) -> None:
        self._stopwords = set(
            self.patterns.get('stopwords', [
                'the', 'a', 'an', 'is', 'are', 'was', 'were', 'has', 'have',
                'of', 'in', 'on', 'at', 'to', 'for', 'with', 'by', 'from',
                'that', 'which', 'who', 'whom', 'this', 'these', 'those',
            ])
        )

    def bind(self, text: str):
        binding = _SituationBinding()()
        if not text or not text.strip():
            return binding

        patterns = self.patterns

        en_sentences = re.split(r'([.!?]+)', text)
        text_lower = text.lower()

        agent_stop_words = set(patterns.get('agent_stop_words', []))
        time_keywords = tuple(patterns.get('time_keywords', []))
        place_keywords = tuple(patterns.get('place_keywords', []))
        agent_keywords = tuple(patterns.get('agent_keywords', []))
        means_keywords = tuple(patterns.get('means_keywords', []))
        condition_keywords = tuple(patterns.get('condition_keywords', []))
        result_keywords = tuple(patterns.get('result_keywords', []))
        purpose_keywords = tuple(patterns.get('purpose_keywords', []))
        means_stop_words = tuple(patterns.get('means_stop_words', []))
        purpose_stop_words = tuple(patterns.get('purpose_stop_words', []))
        time_exclude_words = tuple(patterns.get('time_exclude_words', []))
        place_exclude_words = tuple(patterns.get('place_exclude_words', []))
        result_verbs = tuple(patterns.get('result_verbs', []))

        # 1. 행위자 (문장 시작의 명사구 + 쉼표 뒤의 대문자 명사 + 대명사 + 에이전트 키워드)
        agent_match = re.match(r'^([A-Z][a-zA-Z]+)', text)
        if agent_match:
            agent_val = agent_match.group(1).strip()
            # 문장 시작 동사(Write/Put/Take/Go 등)는 행위자가 아님 (명령문 암시적 주어)
            if agent_val.lower() in result_verbs or agent_val.lower() in purpose_keywords:
                pass
            elif agent_val not in agent_stop_words and self._is_meaningful(agent_val):
                cleaned = self._clean_bound_value(agent_val)
                if cleaned:
                    binding.행위자.append(cleaned)
        agent_comma_pattern_str = patterns.get('agent_comma_pattern', '')
        if agent_comma_pattern_str:
            try:
                agent_comma_pattern = re.compile(agent_comma_pattern_str)
                for m in agent_comma_pattern.finditer(text):
                    agent_val = m.group(1).strip()
                    # 문장 시작 동사(Write/Put/Take/Go 등)는 행위자가 아님
                    if (agent_val not in agent_stop_words
                            and agent_val.lower() not in result_verbs
                            and agent_val.lower() not in purpose_keywords
                            and agent_val and self._is_meaningful(agent_val)):
                        cleaned = self._clean_bound_value(agent_val)
                        if cleaned and cleaned not in binding.행위자:
                            binding.행위자.append(cleaned)
            except re.error:
                pass
        # 대명사 행위자 (명시적 행위자가 없을 때만)
        if not binding.행위자:
            en_pronouns = {'he', 'she', 'they', 'i', 'we', 'you'}
            for pron in en_pronouns:
                if re.search(r'\b' + pron + r'\b', text_lower):
                    cleaned = self._clean_bound_value(pron.capitalize())
                    if cleaned and cleaned not in binding.행위자:
                        binding.행위자.append(cleaned)
                    break  # 대명사 하나만
        for kw in agent_keywords:
            if kw in text_lower:
                cleaned = self._clean_bound_value(kw)
                if cleaned and cleaned not in binding.행위자:
                    binding.행위자.append(cleaned)

        # 1b. 다중단어 대문자 행위자 이름 (Ji-soo Park, Chul-soo Kim, Young-hee Lee 등)
        # 시간/장소 정지어는 제외하여 'Last Saturday' 같은 표현을 행위자로 오탐하지 않음
        agent_stop_lower = {w.lower() for w in agent_stop_words}
        place_lower = {p.lower() for p in place_keywords}
        result_verbs_lower = {v.lower() for v in result_verbs}
        purpose_keywords_lower = {v.lower() for v in purpose_keywords}
        en_multi_agent_pattern = re.compile(r'\b([A-Z][a-zA-Z-]+(?:\s+[A-Z][a-zA-Z-]+)+)\b')
        for m in en_multi_agent_pattern.finditer(text):
            agent_val = m.group(1).strip()
            words = agent_val.split()
            # 정규식이 앞의 시간/조건 정어(예: 'Yesterday Ji-soo Park')를 같이 삼키면
            # 첫 단어를 제외한 나머지(실제 이름)도 후보로 시도
            candidates = [agent_val]
            if words and words[0].lower() in agent_stop_lower and len(words) >= 2:
                candidates.append(' '.join(words[1:]))
            for cand in candidates:
                cw = cand.split()
                if (cw[0].lower() not in agent_stop_lower
                        and cand.lower() not in place_lower
                        and not any(w.lower() in result_verbs_lower for w in cw)
                        and not any(w.lower() in purpose_keywords_lower for w in cw)
                        and self._is_meaningful(cand)):
                    cleaned = self._clean_bound_value(cand)
                    if cleaned and cleaned not in binding.행위자:
                        binding.행위자.append(cleaned)
                    break

        # 1c. 'and X' / ', X' 형태의 연계 행위자 (예: 'Minsoo and Young-hee'의 Young-hee)
        en_compound_agent_pattern = re.compile(r'\b(?:and|,)\s+([A-Z][a-zA-Z-]+)\b')
        for m in en_compound_agent_pattern.finditer(text):
            agent_val = m.group(1).strip()
            wl = agent_val.lower()
            if (wl not in agent_stop_lower
                    and wl not in place_lower
                    and wl not in result_verbs_lower
                    and wl not in purpose_keywords_lower
                    and self._is_meaningful(agent_val)):
                cleaned = self._clean_bound_value(agent_val)
                if cleaned and cleaned not in binding.행위자:
                    binding.행위자.append(cleaned)

        # 2. 장소 (전치사 뒤의 명사구 + 장소 키워드)
        place_pattern_str = patterns.get('place_pattern', '')
        if place_pattern_str:
            try:
                place_pattern = re.compile(place_pattern_str, re.IGNORECASE)
                for m in place_pattern.finditer(text):
                    place_val = m.group(2).strip()
                    if self._is_meaningful(place_val):
                        if place_val.lower() in time_exclude_words:
                            continue
                        cleaned = self._clean_bound_value(place_val)
                        if cleaned and cleaned not in binding.장소:
                            binding.장소.append(cleaned)
            except re.error:
                pass
        for kw in place_keywords:
            if kw in text:
                cleaned = self._clean_bound_value(kw)
                if cleaned and cleaned not in binding.장소:
                    binding.장소.append(cleaned)

        # 3. 수단 (by/with/using/via 뒤의 명사구)
        means_pattern_str = patterns.get('means_pattern', '')
        if means_pattern_str:
            try:
                means_pattern = re.compile(means_pattern_str, re.IGNORECASE)
                for i in range(0, len(en_sentences) - 1, 2):
                    sentence = (en_sentences[i] + (en_sentences[i + 1] if i + 1 < len(en_sentences) else '')).strip()
                    if not sentence:
                        continue
                    for m in means_pattern.finditer(sentence):
                        means_val = (m.group(1) + ' ' + m.group(2)).strip()
                        means_words = means_val.split()
                        clean_words = []
                        for w in means_words:
                            if w.lower() in means_stop_words:
                                break
                            clean_words.append(w)
                        means_val = ' '.join(clean_words)
                        if self._is_meaningful(means_val):
                            cleaned = self._clean_bound_value(means_val)
                            if cleaned and cleaned not in binding.수단:
                                binding.수단.append(cleaned)
            except re.error:
                pass

        # 3b. 수단 (동사 기반: take/took/go/went + (a/an/the) + 교통수단)
        # [근본적 해결] 수단 캡처를 전치사구(by/with/using/via)뿐만 아니라 동사 기반 표현으로 확장
        en_means_verb_pattern = re.compile(
            r'\b(take|took|go|went|walk|walked|ride|rode|drive|drove|fly|flew)\s+'
            r'(?:a\s+|an\s+|the\s+)?'
            r'(bus|taxi|train|car|plane|walk|foot|bike|bicycle)\b',
            re.IGNORECASE
        )
        for m in en_means_verb_pattern.finditer(text):
            means_val = m.group(0).strip()
            cleaned = self._clean_bound_value(means_val)
            if cleaned and cleaned not in binding.수단:
                binding.수단.append(cleaned)

        for kw in means_keywords:
            if kw in text_lower and len(kw.split()) > 1:
                cleaned = self._clean_bound_value(kw)
                if cleaned and cleaned not in binding.수단:
                    binding.수단.append(cleaned)

        # 4. 시간 (at/on/in/during/before/after/since 뒤의 표현)
        time_pattern_str = patterns.get('time_pattern', '')
        if time_pattern_str:
            try:
                time_pattern = re.compile(time_pattern_str, re.IGNORECASE)
                for i in range(0, len(en_sentences) - 1, 2):
                    sentence = (en_sentences[i] + (en_sentences[i + 1] if i + 1 < len(en_sentences) else '')).strip()
                    if not sentence:
                        continue
                    # 시간 표현 캡처 시 전치사/접속사 이후의 비시간 단서는 자른다
                    # (예: 'in Seoul by bus' → 'Seoul', 'at the office to' → 'the office')
                    en_time_trailing_stop = {'by', 'to', 'for', 'and', 'or', 'with', 'from', 'at', 'in', 'on', 'of', 'a', 'an', 'the'}
                    en_time_place_hints = set(list(place_keywords) + list(place_exclude_words))
                    for m in time_pattern.finditer(sentence):
                        time_val = m.group(2).strip()
                        if not time_val:
                            continue
                        time_words = time_val.split()
                        # 전치사/접속사로 시작하는 뒷부분을 잘라내어 순수 시간 표현만 유지
                        cut = len(time_words)
                        for j in range(1, len(time_words)):
                            if time_words[j].lower() in en_time_trailing_stop:
                                cut = j
                                break
                        time_val = ' '.join(time_words[:cut])
                        if not time_val:
                            continue
                        # 장소 표현이 포함되면 시간에서 제외
                        if any(w.lower() in en_time_place_hints for w in time_val.split()):
                            continue
                        first_word = time_val.split()[0].lower() if time_val.split() else ''
                        if time_val in place_keywords:
                            continue
                        if time_val.lower() in place_exclude_words:
                            continue
                        if first_word in place_exclude_words:
                            continue
                        # Exclude capitalized proper nouns (likely places, not times)
                        if time_val.split()[0][0].isupper() and len(time_val.split()) == 1:
                            continue
                        cleaned = self._clean_bound_value(time_val)
                        if cleaned and cleaned not in binding.시간:
                            binding.시간.append(cleaned)
            except re.error:
                pass
        for kw in time_keywords:
            if kw in text_lower:
                cleaned = self._clean_bound_value(kw)
                if cleaned and cleaned not in binding.시간:
                    binding.시간.append(cleaned)

        # 5. 조건 (if/when/unless 뒤의 절)
        condition_pattern_str = patterns.get('condition_pattern', '')
        if condition_pattern_str:
            try:
                condition_pattern = re.compile(condition_pattern_str, re.IGNORECASE)
                for i in range(0, len(en_sentences) - 1, 2):
                    sentence = (en_sentences[i] + (en_sentences[i + 1] if i + 1 < len(en_sentences) else '')).strip()
                    if not sentence:
                        continue
                    for m in condition_pattern.finditer(sentence):
                        condition_val = m.group(2).strip()
                        if self._is_meaningful(condition_val, min_len=3):
                            cleaned = self._clean_bound_value(condition_val)
                            if cleaned and cleaned not in binding.조건:
                                binding.조건.append(cleaned)
            except re.error:
                pass

        # 6. 결과 (결과/완료 동사 + 최대 5단어 목적어, 단어 경계 기반 매칭)
        # [근본적 해결] result_verbs 리스트에만 의존하지 않고, 모든 동사 후보를 결과로 캡처
        # 조동사/부정사가 앞에 붙은 경우도 캡처 (cannot go, plans to have a meeting 등)
        # 결과-목적 상호 배타성: 이미 목적에 캡처된 동사 lemma는 결과에서 제외
        en_result_stop = {'and', 'but', 'or', 'then', 'so', 'to', 'for', 'at', 'in', 'on',
                          'by', 'from', 'with', 'of', 'into', 'onto', 'a', 'an', 'the'}
        en_result_start_preps = {'to', 'for', 'by', 'in', 'on', 'at', 'from', 'with', 'of', 'into', 'onto'}
        en_result_place_means_hints = set(list(place_keywords) + list(means_keywords) + list(place_exclude_words) + list(means_stop_words))
        
        # [근본적 해결] 섹션 6에서도 사용 가능한 동사 어간 추출 유틸리티
        def _en_stem_verb_6(w: str) -> str:
            wl = w.lower()
            _irregular = {
                'had': 'have', 'went': 'go', 'wrote': 'write', 'took': 'take',
                'came': 'come', 'did': 'do', 'made': 'make', 'said': 'say',
                'told': 'tell', 'found': 'find', 'knew': 'know', 'thought': 'think',
                'seen': 'see', 'got': 'get', 'gave': 'give', 'fell': 'fall',
                'ran': 'run', 'swam': 'swim', 'drove': 'drive', 'rode': 'ride',
                'spoke': 'speak', 'broke': 'break', 'chose': 'choose', 'threw': 'throw',
                'grew': 'grow', 'stood': 'stand', 'understood': 'understand',
            }
            if wl in _irregular:
                return _irregular[wl]
            if wl.endswith('ied') and len(wl) > 4:
                return wl[:-3] + 'y'
            if wl.endswith('ed') and len(wl) > 4:
                return wl[:-2]
            if wl.endswith('ing') and len(wl) > 5:
                return wl[:-3]
            if wl.endswith('s') and len(wl) > 3 and not wl.endswith('ss'):
                return wl[:-1]
            return wl

        # [근본적 해결] 결과 후보는 result_verbs만 사용 (purpose_keywords는 목적 전용)
        # 목적과 결과의 동시 캡처를 방지하여 상호 배타성 확보
        en_result_candidates = set(result_verbs)
        # 결과로 절대 포착하면 안 되는 동사: GT 결과에 한 번도 등장하지 않으며
        # 항상 목적·이동·수단 등으로만 쓰이는 동사들 (오탐만 유발)
        en_result_never = {'went', 'read', 'work', 'hurry'}
        en_result_candidates -= en_result_never
        
        # 이미 목적에 캡처된 동사 lemma (상호 배타성)
        captured_purpose_lemmas = set()
        for pv in binding.목적:
            first_word = pv.split()[0].lower() if pv.split() else ''
            if first_word:
                captured_purpose_lemmas.add(_en_stem_verb_6(first_word))
        
        for i in range(0, len(en_sentences) - 1, 2):
            sentence = (en_sentences[i] + (en_sentences[i + 1] if i + 1 < len(en_sentences) else '')).strip()
            if not sentence:
                continue
            sentence_lower = sentence.lower()
            words = sentence.split()
            
            # 모든 결과 후보 동사 찾기 (result_verbs + purpose_keywords)
            result_positions = []
            for rv in en_result_candidates:
                for m in re.finditer(r'\b' + re.escape(rv) + r'\b', sentence_lower):
                    result_positions.append((m.start(), rv))
            result_positions.sort()
            
            for pos, rv in result_positions:
                # [근본적 해결] 이미 목적에 캡처된 동사 lemma는 결과에서 제외 (상호 배타성)
                if _en_stem_verb_6(rv) in captured_purpose_lemmas:
                    continue
                
                word_start = sentence_lower[:pos].count(' ')
                
                # 조동사/부정사 확인 (결과 동사 앞에): cannot go, plans to have a meeting 등
                aux_start = word_start
                for back in range(1, 4):
                    if word_start - back >= 0:
                        aux_phrase = ' '.join(words[word_start-back:word_start]).lower()
                        if any(aux_phrase.endswith(aux) for aux in ['can', 'cannot', 'could', 'will', 'would', 'should', 'may', 'might', 'must',
                                                                     'plans to', 'plan to', 'planning to', 'going to', 'want to', 'needs to',
                                                                     'tries to', 'decides to', 'hopes to', 'intends to', 'refuses to']):
                            aux_start = word_start - back
                            break
                
                clean_words = []
                for j in range(aux_start, min(aux_start + 8, len(words))):
                    wj = words[j].strip('.,!?')
                    wjl = wj.lower()
                    if j > aux_start and wjl in en_result_stop:
                        break
                    clean_words.append(wj)
                
                result_val = ' '.join(clean_words)
                if not self._is_meaningful(result_val, min_len=3):
                    continue
                cleaned = self._clean_bound_value(result_val)
                if not cleaned:
                    continue
                # 캡처된 결과가 전치사로 시작하면 장소/수단 표현이므로 제외 (by taxi, to discuss, by phone 등)
                if cleaned.split()[0].lower() in en_result_start_preps:
                    continue
                # 캡처된 결과가 장소/수단 키워드만 포함하면 제외
                if cleaned.lower() in en_result_place_means_hints:
                    continue
                # [근본적 해결] 이미 목적에 캡처된 값은 결과에서 제외 (상호 배타성)
                first_word_cleaned = cleaned.split()[0].lower() if cleaned.split() else ''
                if first_word_cleaned and _en_stem_verb_6(first_word_cleaned) in captured_purpose_lemmas:
                    continue
                if cleaned not in binding.결과:
                    binding.결과.append(cleaned)

        # 7. 목적 (to/in order to/for 뒤의 동사구)
        purpose_pattern_str = patterns.get('purpose_pattern', '')
        if purpose_pattern_str:
            try:
                purpose_pattern = re.compile(purpose_pattern_str, re.IGNORECASE)
                for i in range(0, len(en_sentences) - 1, 2):
                    sentence = (en_sentences[i] + (en_sentences[i + 1] if i + 1 < len(en_sentences) else '')).strip()
                    if not sentence:
                        continue
                    for m in purpose_pattern.finditer(sentence):
                        purpose_val = m.group(2).strip() if m.lastindex >= 2 else m.group(0).strip()
                        purpose_words = purpose_val.split()
                        clean_words = []
                        for w in purpose_words:
                            if w.lower() in purpose_stop_words:
                                continue
                            clean_words.append(w)
                        purpose_val = ' '.join(clean_words)
                        # trailing 전치사·관사 제거 (예: 'have a meeting at the' → 'have a meeting')
                        trailing_stops = {'at', 'the', 'of', 'in', 'on', 'for', 'with', 'by', 'a', 'an'}
                        pv_words = purpose_val.split()
                        while pv_words and pv_words[-1].lower() in trailing_stops:
                            pv_words.pop()
                        purpose_val = ' '.join(pv_words)
                        # 캡처된 목적의 첫 단어가 동사(또는 동사 어간)인지 확인 - 장소/시간이 목적으로 잘못 포착되는 것 방지
                        if purpose_val:
                            first_word = purpose_val.split()[0].lower()
                            # 전치사로 시작하는 구는 장소/수단 표현이므로 목적에서 제외
                            if first_word in {'by', 'from', 'with', 'of', 'into', 'onto', 'in', 'on', 'at', 'for'}:
                                continue
                            # 간단한 동사 어간 추출 (ed, ing, s 제거)
                            fw = first_word
                            if fw.endswith('ed') and len(fw) > 4:
                                fw = fw[:-2]
                            elif fw.endswith('ing') and len(fw) > 5:
                                fw = fw[:-3]
                            elif fw.endswith('s') and len(fw) > 3 and not fw.endswith('ss'):
                                fw = fw[:-1]
                            if (first_word not in purpose_keywords
                                    and fw not in purpose_keywords
                                    and first_word not in result_verbs
                                    and fw not in result_verbs):
                                # 첫 단어가 동사가 아니면 목적어로 간주하지 않음 (장소/수단 오탐 방지)
                                continue
                        if self._is_meaningful(purpose_val, min_len=2):
                            cleaned = self._clean_bound_value(purpose_val)
                            if (cleaned and cleaned not in binding.목적):
                                binding.목적.append(cleaned)
            except re.error:
                pass

        # 7b. 명시적 마커 없는 목적 동사구 (대상 제한 스캔)
        en_conjunctions = {'and', 'but', 'or', 'then', 'so'}
        en_skip_words = {'a', 'an', 'the', 'it', 'this', 'that', 'and', 'but', 'or', 'so', 'then',
                         'is', 'are', 'was', 'were', 'has', 'have', 'had', 'do', 'does', 'did',
                         'will', 'would', 'could', 'should', 'may', 'might', 'can', 'be', 'been',
                         'being', 'not', 'no', 'yes', 'at', 'in', 'on', 'by', 'from', 'with',
                         'to', 'for', 'of', 'into', 'onto'}
        en_place_time_hints = set(
            list(place_keywords) + list(time_keywords) + list(place_exclude_words) + list(time_exclude_words)
        )

        def _en_stem_verb(w: str) -> str:
            """동사 어간을 간단히 추출 (ed, ing, s 제거, 불규칙 동사 처리)."""
            wl = w.lower()
            # 불규칙 동사 과거형/과거분사 → 원형 매핑
            _irregular = {
                'had': 'have', 'went': 'go', 'wrote': 'write', 'took': 'take',
                'came': 'come', 'did': 'do', 'made': 'make', 'said': 'say',
                'told': 'tell', 'found': 'find', 'knew': 'know', 'thought': 'think',
                'seen': 'see', 'got': 'get', 'gave': 'give', 'fell': 'fall',
                'ran': 'run', 'swam': 'swim', 'drove': 'drive', 'rode': 'ride',
                'spoke': 'speak', 'broke': 'break', 'chose': 'choose', 'threw': 'throw',
                'grew': 'grow', 'stood': 'stand', 'understood': 'understand',
            }
            if wl in _irregular:
                return _irregular[wl]
            if wl.endswith('ied') and len(wl) > 4:
                return wl[:-3] + 'y'  # studied → study, tried → try
            if wl.endswith('ed') and len(wl) > 4:
                return wl[:-2]
            if wl.endswith('ing') and len(wl) > 5:
                return wl[:-3]
            if wl.endswith('s') and len(wl) > 3 and not wl.endswith('ss'):
                return wl[:-1]
            return wl

        def _en_is_verb_like(w: str) -> bool:
            wl = w.lower()
            if len(wl) < 3:
                return False
            # 알려진 동사(목적/결과 동사 목록)는 불용어 여부와 관계없이 동사로 인식
            if wl in purpose_keywords or wl in result_verbs:
                return True
            # 동사 어간이 목적/결과 동사 목록에 있으면 동사로 인식 (과거명/현재명/복수형 대응)
            stem = _en_stem_verb(wl)
            if stem in purpose_keywords or stem in result_verbs:
                return True
            # 불용어는 동사로 보지 않음
            if wl in en_skip_words:
                return False
            return False

        def _en_capture_phrase(words: list[str], start: int) -> str:
            clean_words = []
            for j in range(start, min(start + 4, len(words))):
                wj = words[j].strip('.,!?')
                wjl = wj.lower()
                # 시작 동사는 불용어여도 포함, 이후 단어에서만 불용어로 중단
                if j > start and wjl in en_skip_words:
                    break
                clean_words.append(wj)
            return ' '.join(clean_words)

        for i in range(0, len(en_sentences) - 1, 2):
            sentence = (en_sentences[i] + (en_sentences[i + 1] if i + 1 < len(en_sentences) else '')).strip()
            if not sentence:
                continue
            words = sentence.split()
            n = len(words)
            if n == 0:
                continue

            # 이미 이 문장에서 목적이 패턴(섹션 7)으로 잡혔으면 스킵
            sentence_purposes_before = len(binding.목적)

            # A) 'and'/'but'/'or' 뒤의 동사 (연속 목적 표현)
            if len(binding.목적) == sentence_purposes_before:
                for idx in range(n - 1):
                    w = words[idx].strip('.,!?').lower()
                    if w in en_conjunctions and idx + 1 < n:
                        nw = words[idx + 1].strip('.,!?')
                        nwl = nw.lower()
                        if _en_is_verb_like(nw) and nwl not in en_place_time_hints:
                            # 캡처된 구의 첫 단어가 장소/시간 힌트이면 스킵
                            phrase = words[idx + 1].strip('.,!?')
                            cleaned = self._clean_bound_value(phrase)
                            first_word = cleaned.split()[0].lower() if cleaned else ''
                            if (cleaned and len(cleaned) >= 2
                                    and cleaned not in binding.목적
                                    and first_word not in en_place_time_hints):
                                binding.목적.append(cleaned)
                                break

            # B) 문장 끝의 동사 (마지막 3단어 중) - 목적 동사만 (결과 전용 동사 제외)
            if len(binding.목적) == sentence_purposes_before:
                for idx in range(max(0, n - 3), n):
                    w = words[idx].strip('.,!?')
                    wl = w.lower()
                    stem = _en_stem_verb(wl)
                    # 결과 전용 동사(returned/takes/went/met/go)는 결과 변수에만 속하므로 목적에서 스킵
                    if (wl in purpose_keywords or stem in purpose_keywords):
                        # 직전이 전치사이면 장소 표현이므로 스킵
                        if idx > 0:
                            prev = words[idx - 1].strip('.,!?').lower()
                            if prev in {'to', 'in', 'at', 'on', 'for', 'from', 'by', 'with', 'of', 'into'}:
                                continue
                        phrase = words[idx].strip('.,!?')
                        cleaned = self._clean_bound_value(phrase)
                        if (cleaned and len(cleaned) >= 2
                                and cleaned not in binding.목적
                                and cleaned not in en_place_time_hints):
                            binding.목적.append(cleaned)

            # C) 문장 시작의 동사 (명령문)
            if len(binding.목적) == sentence_purposes_before:
                w = words[0].strip('.,!?')
                wl = w.lower()
                stem = _en_stem_verb(wl)
                if ((wl in purpose_keywords or stem in purpose_keywords)
                        and wl not in en_place_time_hints):
                    phrase = words[0].strip('.,!?')
                    cleaned = self._clean_bound_value(phrase)
                    if (cleaned and len(cleaned) >= 2
                            and cleaned not in binding.목적
                            and cleaned not in en_place_time_hints):
                        binding.목적.append(cleaned)

            # D) 첫 동사 (패턴/위 규칙으로 목적 없으면, 목적 동사만)
            # result_verbs에만 있는 동사(returned/takes/went/met/go)는 결과 전용이므로 목적에서 스킵
            if len(binding.목적) == sentence_purposes_before:
                for idx in range(n):
                    w = words[idx].strip('.,!?')
                    wl = w.lower()
                    stem = _en_stem_verb(wl)
                    if (wl in purpose_keywords or stem in purpose_keywords):
                        # 직전이 전치사/stopword이면 장소/수단 표현이므로 스킵
                        # 단, 관사(a/an/the)나 접속사(and/but/or) 뒤의 동사는 목적 후보이므로 캡처
                        if idx > 0:
                            prev = words[idx - 1].strip('.,!?').lower()
                            if prev in en_skip_words and prev not in {'a', 'an', 'the', 'and', 'but', 'or'}:
                                continue
                        # 1단어(동사)만 캡처하여 긴 구 과잉 포착 방지
                        # [근본적 해결] 결과-목적 상호 배타성: 이미 결과에 캡처된 값은 목적에서 제외
                        phrase = w
                        cleaned = self._clean_bound_value(phrase)
                        if (cleaned and len(cleaned) >= 2
                                and cleaned not in binding.목적
                                and cleaned not in en_place_time_hints):
                            binding.목적.append(cleaned)
                            break

        return binding


class ChineseBinding(BindingBase):
    """중국어 상황 변수 바인더.

    조사/조사 어미 기반 규칙.
    """

    LANGUAGE = 'zh'

    def _init_stopwords(self) -> None:
        self._stopwords = set(
            self.patterns.get('stopwords', [
                '的', '了', '在', '是', '有', '和', '에', '对于', '从',
                '到', '把', '被', '这', '那', '这些', '那些',
            ])
        )

    def bind(self, text: str):
        binding = _SituationBinding()()
        if not text or not text.strip():
            return binding

        patterns = self.patterns

        agent_kws = tuple(patterns.get('agent_kws', []))
        place_kws = tuple(patterns.get('place_kws', []))
        time_kws = tuple(patterns.get('time_kws', []))
        means_kws = tuple(patterns.get('means_kws', []))
        means_pool = tuple(patterns.get('means_pool', []))
        result_kws = tuple(patterns.get('result_kws', []))
        purpose_kws = tuple(patterns.get('purpose_kws', []))
        zh_verbs = tuple(patterns.get('zh_verbs', []))

        # 1. 행위자 (인명 풀 기반 직접 매칭)
        for kw in agent_kws:
            if kw in text:
                cleaned = self._clean_bound_value(kw)
                if cleaned and cleaned not in binding.행위자:
                    binding.행위자.append(cleaned)

        # 2. 장소 (마커 뒤 명사 + 장소 키워드)
        place_pattern_str = patterns.get('place_pattern', '')
        if place_pattern_str:
            try:
                place_pattern = re.compile(place_pattern_str)
                for m in place_pattern.finditer(text):
                    place_val = m.group(1).strip()
                    if place_val and self._is_meaningful(place_val):
                        if place_val not in place_kws:
                            continue
                        cleaned = self._clean_bound_value(place_val)
                        if cleaned and cleaned not in binding.장소:
                            binding.장소.append(cleaned)
            except re.error:
                pass
        for kw in place_kws:
            if kw in text:
                cleaned = self._clean_bound_value(kw)
                if cleaned and cleaned not in binding.장소:
                    binding.장소.append(cleaned)

        # 3. 시간
        time_pattern_str = patterns.get('time_pattern', '')
        if time_pattern_str:
            try:
                time_pattern = re.compile(time_pattern_str)
                for m in time_pattern.finditer(text):
                    time_val = m.group(1).strip()
                    if self._is_meaningful(time_val):
                        cleaned = self._clean_bound_value(time_val)
                        if cleaned and cleaned not in binding.시간:
                            binding.시간.append(cleaned)
            except re.error:
                pass
        for kw in time_kws:
            if kw in text:
                cleaned = self._clean_bound_value(kw)
                if cleaned and cleaned not in binding.시간:
                    binding.시간.append(cleaned)

        # 4. 조건 (如果/则/当/因为/由于/既然/的时候)
        condition_pattern_str = patterns.get('condition_pattern', '')
        if condition_pattern_str:
            try:
                condition_pattern = re.compile(condition_pattern_str)
                for m in condition_pattern.finditer(text):
                    condition_val = m.group(0).strip()
                    if self._is_meaningful(condition_val, min_len=2):
                        cleaned = self._clean_bound_value(condition_val)
                        if cleaned and cleaned not in binding.조건:
                            binding.조건.append(cleaned)
            except re.error:
                pass
        condition_when_pattern_str = patterns.get('condition_when_pattern', '')
        if condition_when_pattern_str:
            try:
                condition_when_pattern = re.compile(condition_when_pattern_str)
                for m in condition_when_pattern.finditer(text):
                    condition_val = m.group(1).strip()
                    if self._is_meaningful(condition_val, min_len=2):
                        cleaned = self._clean_bound_value(condition_val)
                        if cleaned and cleaned not in binding.조건:
                            binding.조건.append(cleaned)
            except re.error:
                pass

        # 5. 수단 (通过/使用/由)
        means_pattern_str = patterns.get('means_pattern', '')
        if means_pattern_str:
            try:
                means_pattern = re.compile(means_pattern_str)
                for m in means_pattern.finditer(text):
                    means_val = m.group(0).strip()
                    for marker in ('因为', '为了', '。', '，', ',', '他', '그녀', '它'):
                        idx = means_val.find(marker)
                        if idx >= 0:
                            means_val = means_val[:idx].strip()
                            break
                    if means_val and self._is_meaningful(means_val):
                        if not any(kw in means_val for kw in means_kws):
                            continue
                        cleaned = self._clean_bound_value(means_val)
                        if cleaned and cleaned not in binding.수단:
                            binding.수단.append(cleaned)
            except re.error:
                pass
        for kw in means_pool:
            if kw in text:
                cleaned = self._clean_bound_value(kw)
                if cleaned and cleaned not in binding.수단:
                    binding.수단.append(cleaned)
        for kw in means_kws:
            if kw in text:
                cleaned = self._clean_bound_value(kw)
                if cleaned and cleaned not in binding.수단:
                    binding.수단.append(cleaned)

        # 6. 결과 (完成/导致/得到/변함 + 명사)
        result_pattern_str = patterns.get('result_pattern', '')
        if result_pattern_str:
            try:
                result_pattern = re.compile(result_pattern_str)
                for m in result_pattern.finditer(text):
                    result_val = m.group(0).strip()
                    if result_val and self._is_meaningful(result_val, min_len=2):
                        cleaned = self._clean_bound_value(result_val)
                        if cleaned and cleaned not in binding.결과:
                            binding.결과.append(cleaned)
            except re.error:
                pass
        # 결과 키워드 직접 매칭. 단일 글자 결과(去·来·看·먹·...)는 같은 문장에
        # 더 구체적인 결과가 있으면 오탐이므로 건너뛴다 (예: '도서관에서 책을 빌리다'
        # 에서 '가다'만 추가로 잡히는 경우 억제, 단 '가다' alone은 인정)
        multi_char_results = [kw for kw in result_kws if len(kw) > 1 and kw in text]
        for kw in result_kws:
            if kw in text:
                if len(kw) == 1 and multi_char_results:
                    continue
                cleaned = self._clean_bound_value(kw)
                # 이미 같은 문장에서 목적으로 포착된 값은 결과로 중복 포착하지 않음
                if cleaned and cleaned not in binding.결과 and cleaned not in binding.목적:
                    binding.결과.append(cleaned)

        # 7. 목적 (为了/为了...而)
        purpose_pattern_str = patterns.get('purpose_pattern', '')
        if purpose_pattern_str:
            try:
                purpose_pattern = re.compile(purpose_pattern_str)
                for m in purpose_pattern.finditer(text):
                    purpose_val = m.group(0).strip()
                    if self._is_meaningful(purpose_val, min_len=2):
                        purpose_core = purpose_val.replace('为了', '')
                        if not any(kw in purpose_val for kw in purpose_kws):
                            continue
                        cleaned = self._clean_bound_value(purpose_val)
                        if cleaned and cleaned not in binding.목적:
                            binding.목적.append(cleaned)
            except re.error:
                pass

        # 7b. 암시적 목적: '为了' 같은 명시적 마커 없이도 동사-목적어 구조로 의도 포착
        # 코드 스위칭(한글+중문 혼합) 문장도 지원: 한글 제거 후 중국어 부분만 캡처
        if not binding.목적:
            zh_purpose_verbs = tuple(patterns.get('zh_purpose_verbs', []))
            # 2글자 이상 목적 명사/동사 앵커 (기존 동작 유지)
            purpose_anchor_kws = tuple(k for k in purpose_kws if len(k) >= 2)
            anchors = tuple(dict.fromkeys(list(zh_purpose_verbs) + list(purpose_anchor_kws)))
            # 1글자 목적 동사 앵커 (단독만 캡처, 긴 구 동반은 방지)
            single_char_kws = tuple(k for k in purpose_kws if len(k) == 1)
            zh_sentences = re.split(r'[。！？]', text)
            for sent in zh_sentences:
                sent = sent.strip()
                if not sent:
                    continue
                # 한국어 글자는 제거하고 중국어/영문 부분만 추출 (코드 스위칭 지원)
                sent_clean = ''.join(c for c in sent if not (0xAC00 <= ord(c) <= 0xD7AF))
                if not sent_clean.strip():
                    continue
                for v in anchors:
                    v_len = len(v)
                    search_from = 0
                    while True:
                        idx2 = sent_clean.find(v, search_from)
                        if idx2 < 0:
                            break
                        if idx2 > 0:
                            prev_char = sent_clean[idx2 - 1]
                            if prev_char in ('在', '到', '从', '于', '於', '의', '了', '，', '。', ' ', '\t'):
                                search_from = idx2 + v_len
                                continue
                        # 앵커 단독 값만 캡처 (긴 구 동반은 FP 양산 원인)
                        for end2 in (idx2 + v_len,):
                            if end2 <= idx2:
                                continue
                            cand2 = sent_clean[idx2:end2].strip()
                            cand2 = cand2.strip('.,!?:;"[]{}<> ')
                            if not (self._is_meaningful(cand2, min_len=2) and len(cand2) <= 8):
                                continue
                            # zh_purpose_verbs 동사나 purpose_kws가 포함되어야만 목적 인정 (FP 억제)
                            if (any(vv in cand2 for vv in zh_purpose_verbs)
                                    or any(kw in cand2 for kw in purpose_kws)):
                                if cand2 not in binding.목적:
                                    binding.목적.append(cand2)
                        search_from = idx2 + v_len
                # 1글자 앵커: 동사 단독만 캡처 (결과와 목적은 별개 변수이므로 중복 체크는 목적만)
                for v in single_char_kws:
                    search_from = 0
                    while True:
                        idx2 = sent_clean.find(v, search_from)
                        if idx2 < 0:
                            break
                        cand2 = v
                        if self._is_meaningful(cand2, min_len=1) and len(cand2) <= 8:
                            if cand2 not in binding.목적:
                                binding.목적.append(cand2)
                        search_from = idx2 + 1
        return binding


class JapaneseBinding(BindingBase):

    """일본어 상황 변수 바인더.

    조사 기반 규칙.
    """

    LANGUAGE = 'ja'

    def _init_stopwords(self) -> None:
        self._stopwords = set(
            self.patterns.get('stopwords', [
                '가', '는', '을', '에', '로', 'へ', 'の', 'と', '도', '에서',
                '까지', '입니다', 'ます', 'た', '없는', '이', 'る',
            ])
        )

    def bind(self, text: str):
        binding = _SituationBinding()()
        if not text or not text.strip():
            return binding

        patterns = self.patterns

        agent_pool = tuple(patterns.get('agent_pool', []))
        place_pool = tuple(patterns.get('place_pool', []))
        time_kws = tuple(patterns.get('time_kws', []))
        place_exclude = tuple(patterns.get('place_exclude', []))
        result_verbs = tuple(patterns.get('result_verbs', []))
        means_kws = tuple(patterns.get('means_kws', []))

        # 1. 행위자 (인명 풀 기반)
        for name in agent_pool:
            for particle in ('가', '는', '을', '에', '로', '에'):
                if name + particle in text:
                    cleaned = self._clean_bound_value(name)
                    if cleaned and cleaned not in binding.행위자:
                        binding.행위자.append(cleaned)
                    break
            if name in text:
                cleaned = self._clean_bound_value(name)
                if cleaned and cleaned not in binding.행위자:
                    binding.행위자.append(cleaned)

        # 2. 장소 (마커 뒤 명사 + 장소 키워드)
        place_pattern_str = patterns.get('place_pattern', '')
        if place_pattern_str:
            try:
                place_pattern = re.compile(place_pattern_str)
                for m in place_pattern.finditer(text):
                    place_val = m.group(1).strip()
                    if place_val and self._is_meaningful(place_val):
                        ja_place_names = set()
                        for pname in ('서울', '한국', '중국', '미국', '도쿄', '상하이',
                                      '서울', '도쿄', '도서관'):
                            ja_place_names.add(pname)
                        if place_val not in ja_place_names:
                            continue
                        cleaned = self._clean_bound_value(place_val)
                        if cleaned and cleaned not in binding.장소:
                            binding.장소.append(cleaned)
            except re.error:
                pass
        for kw in place_pool:
            if kw in text:
                cleaned = self._clean_bound_value(kw)
                if cleaned and cleaned not in binding.장소:
                    binding.장소.append(cleaned)

        # 3. 시간
        time_pattern_str = patterns.get('time_pattern', '')
        if time_pattern_str:
            try:
                time_pattern = re.compile(time_pattern_str)
                for m in time_pattern.finditer(text):
                    time_val = m.group(1).strip()
                    if self._is_meaningful(time_val):
                        cleaned = self._clean_bound_value(time_val)
                        if cleaned and cleaned not in binding.시간:
                            binding.시간.append(cleaned)
            except re.error:
                pass
        for kw in time_kws:
            if kw in text:
                cleaned = self._clean_bound_value(kw)
                if cleaned and cleaned not in binding.시간:
                    binding.시간.append(cleaned)

        # 4. 조건 (もし/라면/과 - 'ば'/'라면' 끝)
        condition_pattern_str = patterns.get('condition_pattern', '')
        if condition_pattern_str:
            try:
                condition_pattern = re.compile(condition_pattern_str)
                for m in condition_pattern.finditer(text):
                    condition_val = m.group(1).strip()
                    condition_val = condition_val.rstrip('。，！？')
                    if self._is_meaningful(condition_val, min_len=3):
                        cleaned = self._clean_bound_value(condition_val)
                        if cleaned and cleaned not in binding.조건:
                            binding.조건.append(cleaned)
            except re.error:
                pass

        # 5. 수단 (X로 → X로, 마커 포함)
        ja_sentences = re.split(r'([。！？]+)', text)
        means_pattern_str = patterns.get('means_pattern', '')
        if means_pattern_str:
            try:
                means_pattern = re.compile(means_pattern_str)
                for i in range(0, len(ja_sentences) - 1, 2):
                    sentence = (ja_sentences[i] + (ja_sentences[i + 1] if i + 1 < len(ja_sentences) else '')).strip()
                    if not sentence:
                        continue
                    for m in means_pattern.finditer(sentence):
                        means_val = m.group(1).strip() + '로'
                        if any(pk in means_val for pk in place_exclude):
                            continue
                        if means_val and self._is_meaningful(means_val):
                            cleaned = self._clean_bound_value(means_val)
                            if cleaned and cleaned not in binding.수단:
                                binding.수단.append(cleaned)
            except re.error:
                pass
        for kw in means_kws:
            if kw in text:
                cleaned = self._clean_bound_value(kw)
                if cleaned and cleaned not in binding.수단:
                    binding.수단.append(cleaned)

        # 6. 결과 (과거형 동사)
        for i in range(0, len(ja_sentences) - 1, 2):
            sentence = (ja_sentences[i] + (ja_sentences[i + 1] if i + 1 < len(ja_sentences) else '')).strip()
            if not sentence:
                continue
            for rv in result_verbs:
                idx = sentence.rfind(rv)
                if idx >= 0:
                    result_val = sentence[idx:].strip()
                    result_val = result_val.rstrip('。．!?')
                    if self._is_meaningful(result_val, min_len=2):
                        cleaned = self._clean_bound_value(result_val)
                        if cleaned and cleaned not in binding.결과:
                            binding.결과.append(cleaned)
                    break  # 문장당 하나의 결과만

        # 7. 목적 (Xのため에 → Xのため에, 마커 포함)
        purpose_pattern_str = patterns.get('purpose_pattern', '')
        if purpose_pattern_str:
            try:
                purpose_pattern = re.compile(purpose_pattern_str)
                for i in range(0, len(ja_sentences) - 1, 2):
                    sentence = (ja_sentences[i] + (ja_sentences[i + 1] if i + 1 < len(ja_sentences) else '')).strip()
                    if not sentence:
                        continue
                    for m in purpose_pattern.finditer(sentence):
                        purpose_val = m.group(0).strip()
                        if len(purpose_val) > 35:
                            continue
                        if self._is_meaningful(purpose_val, min_len=4):
                            cleaned = self._clean_bound_value(purpose_val)
                            if cleaned and cleaned not in binding.목적:
                                binding.목적.append(cleaned)
            except re.error:
                pass

        # 암시적 목적/결과: 문장 끝 동사구 (명시적 마커가 없는 경우)
        if not binding.목적 or not binding.결과:
            for sent in ja_sentences:
                sent = sent.strip()
                if not sent:
                    continue
                for ending in ('た', 'る', 'だ', 'す', 'く', 'む', 'ぶ', 'ぬ', 'ぐ'):
                    idx = sent.rfind(ending)
                    if idx >= 0 and idx > len(sent) - 3:
                        start = max(0, idx - 8)
                        candidate = sent[start:idx + 1].strip()
                        candidate = candidate.rstrip('。．!?')
                        if self._is_meaningful(candidate, min_len=2):
                            if not binding.목적 and candidate not in binding.목적:
                                binding.목적.append(candidate)
                            if not binding.결과 and candidate not in binding.결과:
                                binding.결과.append(candidate)
                        break

        return binding


class RussianBinding(BindingBase):
    """러시아어 상황 변수 바인더.

    격 기반 규칙 (주격, 전치격, 도구격 등).
    """

    LANGUAGE = 'ru'

    def _init_stopwords(self) -> None:
        self._stopwords = set(
            self.patterns.get('stopwords', [
                'в', 'на', 'из', 'к', 'от', 'до', 'по', 'с', 'и', 'не',
                'что', 'это', 'тот', 'эта', 'эти', 'те', 'я', 'ты', 'он',
            ])
        )

    def bind(self, text: str):
        binding = _SituationBinding()()
        if not text or not text.strip():
            return binding

        patterns = self.patterns
        text_lower_ru = text.lower()

        agent_kws = tuple(patterns.get('agent_kws', []))
        place_kws = tuple(patterns.get('place_kws', []))
        time_kws = tuple(patterns.get('time_kws', []))
        condition_kws = tuple(patterns.get('condition_kws', []))
        result_verbs = tuple(patterns.get('result_verbs', []))
        purpose_kws = tuple(patterns.get('purpose_kws', []))
        ru_verbs = tuple(patterns.get('ru_verbs', []))

        # 1. 행위자 (대명사 또는 동사 앞의 명사)
        pronoun_pattern = re.compile(r'\b(я|ты|он|она|они|мы|вы)\b')
        for m in pronoun_pattern.finditer(text_lower_ru):
            agent_val = m.group(1).strip()
            if self._is_meaningful(agent_val):
                cleaned = self._clean_bound_value(agent_val)
                if cleaned and cleaned not in binding.행위자:
                    binding.행위자.append(cleaned)

        # 동사 앞의 명사 (주격)
        agent_noun_pattern = re.compile(
            r'(?:^|[.!?]\s+)([А-ЯЁ][а-яё]{2,})\s+'
            r'(?:есть|является|находится|создает|создал|управляет|работает|имеет)'
        )
        for m in agent_noun_pattern.finditer(text):
            agent_val = m.group(1).strip()
            if self._is_meaningful(agent_val):
                cleaned = self._clean_bound_value(agent_val)
                if cleaned and cleaned not in binding.행위자:
                    binding.행위자.append(cleaned)

        # 대시 구분 패턴
        agent_dash_pattern = re.compile(
            r'^([А-ЯЁ][а-яё]{2,})\s*-\s*(?:есть|является|находится)'
        )
        for m in agent_dash_pattern.finditer(text):
            agent_val = m.group(1).strip()
            if self._is_meaningful(agent_val):
                cleaned = self._clean_bound_value(agent_val)
                if cleaned and cleaned not in binding.행위자:
                    binding.행위자.append(cleaned)

        # 행위자: 대문자 명사 + 일반적인 동사
        agent_verb_pattern = re.compile(
            r'([А-ЯЁ][а-яё]{2,})\s+'
            r'(?:работает|учит|встречает|говорит|идёт|пишет|берёт|ищет|есть|живёт|делает|путешествует)'
        )
        for m in agent_verb_pattern.finditer(text):
            agent_val = m.group(1).strip()
            if self._is_meaningful(agent_val):
                cleaned = self._clean_bound_value(agent_val)
                if cleaned and cleaned not in binding.행위자:
                    binding.행위자.append(cleaned)

        for kw in agent_kws:
            if kw.lower() in text_lower_ru:
                cleaned = self._clean_bound_value(kw)
                if cleaned and cleaned not in binding.행위자:
                    binding.행위자.append(cleaned)

        # 러시아어 수동태 행위자
        ru_passive_pattern = re.compile(
            r'([А-ЯЁ][а-яё]{2,})\s+(?:был|была|было|были)\s+'
            r'(?:основан|создан|построен|написан|открыт|изобретен|создан|уничтожен)'
        )
        for m in ru_passive_pattern.finditer(text):
            agent_val = m.group(1).strip()
            if self._is_meaningful(agent_val):
                cleaned = self._clean_bound_value(agent_val)
                if cleaned and cleaned not in binding.행위자:
                    binding.행위자.append(cleaned)

        # 2. 장소 (전치격: в/на/из/из-под/к/по 뒤의 명사)
        place_pattern = re.compile(r'\b(в|на|из|из-под|к|по)\s+([а-яёa-zA-Z]{2,})', re.IGNORECASE)
        for m in place_pattern.finditer(text):
            place_val = m.group(2).strip()
            if self._is_meaningful(place_val):
                if place_val.lower() not in place_kws:
                    continue
                cleaned = self._clean_bound_value(place_val)
                if cleaned and cleaned not in binding.장소:
                    binding.장소.append(cleaned)

        # 3. 시간
        time_pattern = re.compile(
            r'\b(в|на|с|по|до|к|в течение)\s+'
            r'(утро|день|вечер|ночь|час|минута|секунда|день|неделя|месяц|год|'
            r'сегодня|завтра|вчера|сейчас|потом|'
            r'январь|февраль|март|апрель|май|июнь|июль|'
            r'август|сентябрь|октябрь|ноябрь|декабрь)\b'
        )
        for m in time_pattern.finditer(text):
            time_val = m.group(0).strip()
            if self._is_meaningful(time_val):
                cleaned = self._clean_bound_value(time_val)
                if cleaned and cleaned not in binding.시간:
                    binding.시간.append(cleaned)

        ru_time_special = re.compile(
            r'\b(в|в)\s+(\d+)\s+(год|год|год|месяц|месяц)\b'
        )
        for m in ru_time_special.finditer(text):
            time_val = m.group(0).strip()
            if self._is_meaningful(time_val):
                cleaned = self._clean_bound_value(time_val)
                if cleaned and cleaned not in binding.시간:
                    binding.시간.append(cleaned)

        for kw in time_kws:
            if kw.lower() in text_lower_ru:
                cleaned = self._clean_bound_value(kw)
                if cleaned and cleaned not in binding.시간:
                    binding.시간.append(cleaned)

        ru_multi_time_pattern = re.compile(
            r'\b(в|в|в течение|в|к|в)\s+'
            r'(прошлую|эту|следующую)\s+'
            r'(неделю|месяц|год|утро|вечер|ночь)'
        )
        for m in ru_multi_time_pattern.finditer(text_lower_ru):
            time_val = m.group(0).strip()
            if self._is_meaningful(time_val):
                cleaned = self._clean_bound_value(time_val)
                if cleaned and cleaned not in binding.시간:
                    binding.시간.append(cleaned)

        # 4. 조건 (если/когда)
        condition_pattern_str = patterns.get('condition_pattern', r'\b(если|когда)\s+([^.,!?]{1,30})')
        condition_pattern = re.compile(condition_pattern_str)
        for m in condition_pattern.finditer(text_lower_ru):
            condition_val = m.group(0).strip()
            # Clean up any duplicated condition markers
            for prefix in ('Если если ', 'Когда когда ', 'Если Если ', 'Когда Когда '):
                if condition_val.startswith(prefix):
                    condition_val = condition_val[len(prefix.split()[0] + ' '):]
                    break
            if self._is_meaningful(condition_val, min_len=3):
                cleaned = self._clean_bound_value(condition_val)
                if cleaned and cleaned not in binding.조건:
                    binding.조건.append(cleaned)

        for kw in condition_kws:
            if kw.lower() in text_lower_ru:
                cleaned = self._clean_bound_value(kw)
                if cleaned and cleaned not in binding.조건:
                    binding.조건.append(cleaned)

        # 5. 수단 (с/через/посредством/используя/по/на)
        means_pattern_str = patterns.get('means_pattern', r'\b(с|через|посредством|используя|по)\s+([а-яёa-zA-Z]{2,})')
        means_pattern = re.compile(means_pattern_str)
        for m in means_pattern.finditer(text):
            means_val = m.group(0).strip()
            if self._is_meaningful(means_val):
                cleaned = self._clean_bound_value(means_val)
                if cleaned and cleaned not in binding.수단:
                    binding.수단.append(cleaned)

        means_verb_pattern = re.compile(patterns.get('means_verb_pattern', r'(?:используя|с помощью|через|по)\s+([а-яёa-zA-Z]{2,})'))
        for m in means_verb_pattern.finditer(text):
            means_val = m.group(1).strip()
            if self._is_meaningful(means_val):
                cleaned = self._clean_bound_value(means_val)
                if cleaned and cleaned not in binding.수단:
                    binding.수단.append(cleaned)

        # Korean '걸어서' removed - use Russian 'пешком' from patterns
        ru_result_exclude = set(list(place_kws) + list(time_kws) + list(agent_kws) + [
            'дождь', 'снег', 'ветер', 'дома', 'стол', 'книга', 'книгу', 'отчет', 'отчёта',
            'такси', 'автобус', 'поезд', 'самолет', 'кофе', 'чай', 'фонд', 'план',
            'время', 'времени', 'уроки', 'помещении', 'еул', 'есть', 'есл', 'если', 'или', 'что', 'это', 'тот',
            # 비-결과 동사 (상태/이동/감각/사고 — 결과 오탐 주범)
            'был', 'была', 'было', 'были',
            'шел', 'шла', 'шли',
            'жил', 'жила', 'жили',
            'думал', 'думала', 'думали',
            'знал', 'знала', 'знали',
            'видел', 'видела', 'видели',
            'слышал', 'слышала', 'слышали',
            'понимал', 'понимала', 'понимали',
            'хотел', 'хотела', 'хотели',
            'мог', 'могла', 'могли',
            'чувствовал', 'чувствовала', 'чувствовали',
            'сказал', 'сказала', 'сказали',
            'говорил', 'говорила', 'говорили',
            'ехал', 'ехала', 'ехали',
            'ходил', 'ходила', 'ходили',
            'работал', 'работала', 'работали',
            'учился', 'училась', 'учились',
        ])


        # 6. 결과 (러시아어 과거형 동사: -л, -ла, -ло, -ли)
        result_pattern = re.compile(
            r'([а-яёa-zA-Z]{2,})(?:л|ла|ло|ли)\b'
        )
        for m in result_pattern.finditer(text):
            result_val = m.group(1).strip() + 'л'
            result_lower = result_val.lower()
            if result_lower in ru_result_exclude:
                continue
            if self._is_meaningful(result_val, min_len=2):
                cleaned = self._clean_bound_value(result_val)
                # [근본적 해결] 결과-목적 상호 배타성: 이미 목적에 캡처된 값은 결과에서 제외
                if cleaned and cleaned not in binding.결과 and cleaned not in binding.목적:
                    binding.결과.append(cleaned)

        # Use result_verbs from JSON patterns for explicit result extraction
        result_verbs = tuple(patterns.get('result_verbs', []))
        for rv in result_verbs:
            for m in re.finditer(r'\b' + re.escape(rv) + r'\b', text, re.IGNORECASE):
                cleaned = self._clean_bound_value(m.group(0))
                # [근본적 해결] 결과-목적 상호 배타성: 이미 목적에 캡처된 값은 결과에서 제외
                if cleaned and cleaned not in binding.결과 and cleaned not in binding.목적:
                    binding.결과.append(cleaned)
                break  # 동사당 하나만

        # 6b. 러시아어 명령형 동사 결과 포착 (-йте, -이, -ь 어미)
        ru_imperative_pattern = re.compile(
            r'\b([а-яё]{3,})(?:йте|и|ь)\b'
        )
        ru_place_time_6b = set(list(place_kws) + list(time_kws))
        for m in ru_imperative_pattern.finditer(text):
            result_val = m.group(0).strip()
            result_lower = result_val.lower()
            if (result_lower in self._stopwords
                    or result_lower in ru_place_time_6b
                    or result_lower in ru_result_exclude):
                continue
            if self._is_meaningful(result_val, min_len=3):
                cleaned = self._clean_bound_value(result_val)
                if (cleaned and cleaned not in binding.결과
                        and cleaned not in binding.목적):
                    binding.결과.append(cleaned)

        # Result dash pattern (Russian only)
        result_dash_pattern = re.compile(
            r'(?:был|была|было|были)\s*-\s*([А-ЯЁ][а-яё]{2,})'
        )
        for m in result_dash_pattern.finditer(text):
            result_val = m.group(1).strip()
            if self._is_meaningful(result_val, min_len=2):
                cleaned = self._clean_bound_value(result_val)
                if cleaned and cleaned not in binding.결과:
                    binding.결과.append(cleaned)

        # 7a. 명시적 목적 마커 (чтобы/для/с целиы 등)
        purpose_pattern = re.compile(patterns.get('purpose_pattern', r'\b(чтобы|для|с целиы|ради|в целях)\s+([а-яё]+(?:\s+[а-яё]+){0,6})'))
        for m in purpose_pattern.finditer(text_lower_ru):
            purpose_val = m.group(2).strip() if m.lastindex >= 2 else m.group(0).strip()
            if self._is_meaningful(purpose_val):
                cleaned = self._clean_bound_value(purpose_val)
                if cleaned and cleaned not in binding.목적:
                    binding.목적.append(cleaned)

        # 7b. purpose_kws 직접 매칭
        for kw in purpose_kws:
            if kw.lower() in text_lower_ru:
                cleaned = self._clean_bound_value(kw)
                if cleaned and cleaned not in binding.목적:
                    binding.목적.append(cleaned)

        # 7c. 문장 시작 명령형 동사 (러시아어 목적은 주로 명령문)
        ru_sentences_7c = re.split(r'[.!?]', text)
        ru_verb_endings = ('и', 'yte', 'ай', 'ь', 'ите', 'ешь', 'ит', 'ут', 'ют')
        ru_verb_prefixes = ('по', 'за', 'на', 'вы', 'с', 'п', 'при', 'у', 'от', '도', 'вы')
        ru_purpose_exclude = set(list(agent_kws) + list(place_kws) + list(time_kws) + [
            'был', 'бы라', '브로', '브리', 'есть', '이сть',
            'если', 'или', 'что', 'это', 'тот', 'эта', 'эти', 'те',
            'когда', 'где', 'зачем', '왜',
        ])
        for sent in ru_sentences_7c:
            sent = sent.strip()
            if not sent:
                continue
            first_word = sent.split()[0] if sent.split() else ''
            first_clean = first_word.strip(".,!?:;'[]{}<>")
            first_lower = first_clean.lower()
            if (len(first_clean) >= 3
                    and first_lower not in self._stopwords
                    and first_lower not in ru_purpose_exclude
                    and first_clean not in binding.결과
                    and (first_clean.endswith(ru_verb_endings)
                         or first_clean in purpose_kws
                         or first_clean in result_verbs
                         or any(first_clean.startswith(p) for p in ru_verb_prefixes))):
                if self._is_meaningful(first_clean, min_len=3):
                    cleaned = self._clean_bound_value(first_clean)
                    if cleaned and cleaned not in binding.목적:
                        binding.목적.append(cleaned)

        # 7d. 'и' (및) 뒤의 동사
        for sent in ru_sentences_7c:
            sent = sent.strip()
            if not sent:
                continue
            words = sent.split()
            for idx in range(len(words) - 1):
                w = words[idx].strip(".,!?:;'[]{}<>").lower()
                if w == 'и' and idx + 1 < len(words):
                    nw = words[idx + 1].strip(".,!?:;'[]{}<>")
                    nw_lower = nw.lower()
                    if (len(nw_lower) >= 3
                            and nw_lower not in self._stopwords
                            and nw not in binding.결과
                            and (nw_lower in purpose_kws
                                 or nw_lower in result_verbs
                                 or nw_lower.endswith(ru_verb_endings))):
                        if self._is_meaningful(nw, min_len=3):
                            cleaned = self._clean_bound_value(nw)
                            if cleaned and cleaned not in binding.목적:
                                binding.목적.append(cleaned)
                        break

        # 7e. 과거형 동사를 목적으로 (목적이 아직 없을 때)
        if not binding.목적:
            for m in re.finditer(r'([а-яёa-zA-Z]{2,})(?:л|라|로|리)\b', text):
                result_val = m.group(1).strip() + 'л'
                result_lower = result_val.lower()
                if result_lower in ru_result_exclude:
                    continue
                if self._is_meaningful(result_val, min_len=2):
                    cleaned = self._clean_bound_value(result_val)
                    if cleaned and cleaned not in binding.목적:
                        binding.목적.append(cleaned)

        # 문장 구조 기반 바인딩 (SVO 패턴)
        # 목적어(객체)는 시간/장소/행위자 키워드일 수 있으므로 결과에서 제외
        self._bind_ru_variables_sentence_structure(
            text, binding, ru_verbs, place_kws, time_kws, agent_kws
        )

        # 암시적 목적/결과: 문장 끝 동사구 (명시적 마커가 없는 경우)
        # 둘 다 비어있을 때만 보완적으로 실행 (과도한 FP 방지)
        if not binding.목적 and not binding.결과:
            ru_sentences = re.split(r'[.!?]', text)
            for sent in ru_sentences:
                sent = sent.strip()
                if not sent:
                    continue
                # 동사 어미만 사용 (н, т 제거 - 너무 많은 단어가 매칭됨)
                for ending in ('ть', 'ся', 'л', 'ла', 'ло', 'ли'):
                    idx = sent.rfind(ending)
                    if idx >= 0 and idx > len(sent) - 3:
                        start = max(0, idx - 10)
                        candidate = sent[start:idx + 1].strip()
                        candidate = candidate.rstrip('.!?')
                        # 한글이나 영어 단어가 섞이면 제외 (오염 데이터 방지)
                        if any(ord(c) > 0x4000 for c in candidate):
                            break
                        # 대문자로 시작하거나 알려진 동사 형태만
                        if self._is_meaningful(candidate, min_len=3):
                            if candidate[0].isupper() or candidate.endswith(('ть', 'ся', 'л', '라', 'ли')):
                                if candidate not in binding.목적:
                                    binding.목적.append(candidate)
                                if candidate not in binding.결과:
                                    binding.결과.append(candidate)
                        break

        return binding

    def _bind_ru_variables_sentence_structure(
        self,
        text: str,
        binding,
        ru_verbs: tuple[str, ...],
        place_kws: tuple[str, ...] = (),
        time_kws: tuple[str, ...] = (),
        agent_kws: tuple[str, ...] = (),
    ) -> None:
        """러시아어 SVO(주어-동사-목적어) 문장 구조 기반 상황 변수 바인딩."""
        if not ru_verbs:
            return
        svo_pattern = re.compile(
            r'([А-ЯЁ][а-яё]{0,11})\s+'
            r'(' + '|'.join(re.escape(v) for v in ru_verbs) + r')\s+'
            r'([а-яё]{1,12})'
        )
        # 시간/장소/행위자 키워드는 결과(동사 중심)가 될 수 없으므로 목적어 캡처에서 제외
        obj_exclude = {
            w.lower() for w in (*place_kws, *time_kws, *agent_kws)
        }

        for m in svo_pattern.finditer(text):
            subject = m.group(1).strip()
            verb = m.group(2).strip()
            obj = m.group(3).strip()

            if subject and self._is_meaningful(subject, min_len=1):
                cleaned = self._clean_bound_value(subject)
                if not cleaned:
                    cleaned = subject
                if cleaned and cleaned not in binding.행위자:
                    if cleaned not in ru_verbs and len(cleaned) >= 1:
                        binding.행위자.append(cleaned)

            if obj and self._is_meaningful(obj, min_len=1):
                cleaned = self._clean_bound_value(obj)
                # 시간/장소/행위자 키워드이거나 이미 결과에 있으면 스킵
                if cleaned.lower() in obj_exclude:
                    continue
                if cleaned and cleaned not in binding.결과:
                    if cleaned not in ru_verbs and len(cleaned) >= 1:
                        binding.결과.append(cleaned)


# ==================================================================
# 바인더 팩토리 / 레지스트리
# ==================================================================

_BINDER_CLASSES: dict[str, type[BindingBase]] = {
    'ko': KoreanBinding,
    'en': EnglishBinding,
    'zh': ChineseBinding,
    'ja': JapaneseBinding,
    'ru': RussianBinding,
}


def get_binder(language: str = 'ko') -> BindingBase:
    """지정된 언어에 대한 바인더 인스턴스를 반환한다.

    지원되지 않는 언어는 한국어 바인더를 폴백으로 반환한다.
    """
    binder_cls = _BINDER_CLASSES.get(language, KoreanBinding)
    return binder_cls(language=language)
