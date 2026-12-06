#!/usr/bin/env python3
"""
무감독 형태소 분절기 (Unsupervised Morphological Segmenter).

형태소 분석기(Komoran, MeCab, pymorphy2 등) 없이도 순수 Python만으로
중국어(한자), 일본어(한자+가나), 러시아어(키릴)의 단어 경계를 탐지한다.

연구 기반 (논문·학술지 기반 설계 원리):
- Morfessor (Creutz & Lagus, 2002; Smit et al., 2014): MDL(최소 설명 길이) 기반
  무감독 형태소 분절. 언어에 독립적이며 주석 데이터 불필요.
- TreeTok (ACL 2025): MorphOverriding 메커니즘, 문자 수준 트리 유도,
  자기지도 학습으로 형태소 경계 탐지.
- MYTE (arXiv:2403.10691): 바이트 수준 무감독 형태소 분석, 다국어 적용 가능.
- MorphMine (arXiv:1909.12598): 파시모니(간결함) 기준 기반 무감독 형태소 분절.

한계:
- 주석 데이터 없이 완벽한 형태소 분석은 불가능함.
- 합성어·파생어의 경계 모호성은 잔여 오차로 남음.
- 순수 Python 구현으로 대형 코퍼스 처리 시 속도 제한 있음.

순수 Python, 외부 라이브러리 미사용, CPU 전용.
"""

from __future__ import annotations

import math
import re
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from typing import Optional


@dataclass
class MorphemeStats:
    """형태소 통계 정보."""
    morpheme: str
    count: int
    left_contexts: Counter = field(default_factory=Counter)
    right_contexts: Counter = field(default_factory=Counter)
    # 상호 정보량 (Pointwise Mutual Information)
    pmi_left: float = 0.0
    pmi_right: float = 0.0
    # 경계 점수 (높을수록 경계일 가능성 높음)
    boundary_score: float = 0.0


class UnsupervisedMorphSegmenter:
    """
    무감독 형태소 분절기.

    주석 데이터 없이 텍스트 코퍼스에서 형태소 경계를 유도한다.
    주파수 기반 분할과 상호 정보량(PMI) 기반 경계 점수를 결합한다.

    지원 언어: ko, en, zh, ja, ru
    """

    def __init__(self, language: str = 'ko') -> None:
        self.language = language
        # 서브워드/형태소 사전 (형태소 -> 출현 빈도)
        self.morpheme_freq: Counter[str] = Counter()
        # 문맥 사전 (형태소 -> 좌우 문맥 빈도)
        self.morpheme_contexts: dict[str, dict[str, Counter]] = defaultdict(
            lambda: {'left': Counter(), 'right': Counter()}
        )
        # 전체 문자/바이그램 빈도 (PMI 계산용)
        self.char_freq: Counter[str] = Counter()
        self.bigram_freq: Counter[tuple[str, str]] = Counter()
        self.total_chars: int = 0
        # 경계 점수 임계값 (이 이상이면 경계로 간주)
        self.boundary_threshold: float = 0.3
        # 최소 형태소 빈도 (이하 빈도는 소음으로 간주)
        self.min_morpheme_freq: int = 2

        # 언어별 접두사/접미사 패턴 (러시아어 등 굴절어용)
        self.prefixes: set[str] = set()
        self.suffixes: set[str] = set()

        # 이미 학습된 분절 캐시
        self._segment_cache: dict[str, list[str]] = {}

        # 구두점 문자 집합
        self._punct_chars = set('.,!?:;"[]{}<>。，？！：；「」『』()[]')

    # ------------------------------------------------------------------
    # 코퍼스 기반 학습 (무감독)
    # ------------------------------------------------------------------

    def train_from_corpus(self, texts: list[str]) -> None:
        """
        텍스트 코퍼스에서 무감독으로 형태소 통계를 학습한다.

        Morfessor MDL 원리: 자주 반복되는 문자열 패턴을 형태소 후보로
        추출하고, 좌우 문맥의 다양성을 경계 점수로 사용한다.

        Args:
            texts: 학습용 텍스트 리스트
        """
        self.morpheme_freq.clear()
        self.morpheme_contexts.clear()
        self.char_freq.clear()
        self.bigram_freq.clear()
        self.total_chars = 0
        self._segment_cache.clear()

        for text in texts:
            self._process_text_for_stats(text)

        # PMI 계산
        self._compute_pmi()
        # 경계 점수 계산
        self._compute_boundary_scores()

        # 언어별 접두사/접미사 후보 추출 (러시아어 등)
        if self.language == 'ru':
            self._extract_ru_affixes()

    def _is_punct(self, ch: str) -> bool:
        """문자가 구두점인지 확인한다."""
        return ch in self._punct_chars or ch.isspace()

    def _process_text_for_stats(self, text: str) -> None:
        """텍스트에서 문자/바이그램/형태소 후보 통계를 수집한다."""
        # 공백/구두점으로 토큰 분할 (단어 단위)
        # 구두점과 공백을 구분자로 사용 (문자 클래스 내 [] 문제 회피)
        _punct_set = frozenset('.,!?:;\"[]{}<>。，？！：；「」『』()[]')
        tokens = []
        current = []
        for ch in text:
            if ch.isspace() or ch in _punct_set:
                if current:
                    tokens.append(''.join(current))
                    current = []
            else:
                current.append(ch)
        if current:
            tokens.append(''.join(current))

        for token in tokens:
            if not token:
                continue

            chars = list(token)
            self.total_chars += len(chars)

            # 문자 빈도
            for ch in chars:
                self.char_freq[ch] += 1

            # 바이그램 빈도 (인접 문자 쌍)
            for i in range(len(chars) - 1):
                self.bigram_freq[(chars[i], chars[i + 1])] += 1

            # 형태소 후보: 1~4글자 연속 부분 문자열 (단어 내부 분할 후보)
            for start in range(len(chars)):
                for end in range(start + 1, min(start + 5, len(chars)) + 1):
                    morph = ''.join(chars[start:end])
                    self.morpheme_freq[morph] += 1

                    # 좌우 문맥 수집
                    if start > 0:
                        left_ctx = chars[start - 1]
                        self.morpheme_contexts[morph]['left'][left_ctx] += 1
                    if end < len(chars):
                        right_ctx = chars[end]
                        self.morpheme_contexts[morph]['right'][right_ctx] += 1

    def _compute_pmi(self) -> None:
        """형태소의 좌우 문맥에 대한 상호 정보량(PMI)을 계산한다."""
        for morph in list(self.morpheme_freq.keys()):
            contexts = self.morpheme_contexts[morph]
            morph_count = self.morpheme_freq[morph]
            if morph_count < self.min_morpheme_freq:
                continue

            # 왼쪽 PMI
            left_total = sum(contexts['left'].values())
            if left_total > 0:
                p_morph = morph_count / max(1, self.total_chars)
                max_pmi_left = 0.0
                for left_ctx, count in contexts['left'].items():
                    p_left = count / max(1, self.total_chars)
                    p_joint = count / max(1, self.total_chars)
                    if p_left > 0 and p_morph > 0:
                        pmi = math.log2(p_joint / (p_left * p_morph))
                        max_pmi_left = max(max_pmi_left, pmi)
                self.morpheme_contexts[morph]['pmi_left'] = max_pmi_left

            # 오른쪽 PMI
            right_total = sum(contexts['right'].values())
            if right_total > 0:
                p_morph = morph_count / max(1, self.total_chars)
                max_pmi_right = 0.0
                for right_ctx, count in contexts['right'].items():
                    p_right = count / max(1, self.total_chars)
                    p_joint = count / max(1, self.total_chars)
                    if p_right > 0 and p_morph > 0:
                        pmi = math.log2(p_joint / (p_right * p_morph))
                        max_pmi_right = max(max_pmi_right, pmi)
                self.morpheme_contexts[morph]['pmi_right'] = max_pmi_right

    def _compute_boundary_scores(self) -> None:
        """형태소의 경계 점수를 계산한다.

        경계 점수 = (좌우 문맥 다양성) × (PMI) × (형태소 길이 가중치)
        문맥이 다양할수록 (여러 문맥에서 출현) 형태소로 간주.
        """
        for morph in self.morpheme_freq:
            if self.morpheme_freq[morph] < self.min_morpheme_freq:
                continue

            contexts = self.morpheme_contexts[morph]
            left_diversity = len(contexts['left']) / max(1, self.morpheme_freq[morph])
            right_diversity = len(contexts['right']) / max(1, self.morpheme_freq[morph])
            diversity = (left_diversity + right_diversity) / 2.0

            pmi_left = contexts.get('pmi_left', 0.0)
            pmi_right = contexts.get('pmi_right', 0.0)
            pmi = max(pmi_left, pmi_right, 0.0)

            # 형태소 길이 가중치 (짧은 형태소일수록 경계 점수 감쇠)
            length_weight = min(1.0, len(morph) / 3.0)

            score = diversity * (1.0 + pmi) * length_weight
            self.morpheme_contexts[morph]['boundary_score'] = score

    def _extract_ru_affixes(self) -> None:
        """러시아어 접두사/접미사 후보를 빈도 기반으로 추출한다."""
        # 러시아어 빈도 높은 접두사/접미사 후보 (언어학적 지식 기반, 주석 없이)
        ru_prefix_candidates = {
            'в', 'вы', 'до', 'за', 'из', 'на', 'над', 'о', 'от', 'по', 'под',
            'пере', 'пре', 'при', 'про', 'раз', 'с', 'у', 'не',
        }
        ru_suffix_candidates = {
            'а', 'я', 'ы', 'и', 'о', 'е', 'ё', 'у', 'ю', 'ем', 'им', 'ом',
            'ах', 'ях', 'ов', 'ей', 'ин', 'ост', 'ение', 'ания',
            'тель', 'тельн', 'ск', 'ств', 'н', 'т', 'ст',
        }

        for morph in self.morpheme_freq:
            if len(morph) <= 4 and self.morpheme_freq[morph] >= self.min_morpheme_freq:
                self.prefixes.add(morph)
                self.suffixes.add(morph)

        # 알려진 러시아어 접두사/접미사로 보강
        self.prefixes.update(ru_prefix_candidates)
        self.suffixes.update(ru_suffix_candidates)

    # ------------------------------------------------------------------
    # 분절 (Segmentation)
    # ------------------------------------------------------------------

    def segment(self, text: str) -> list[str]:
        """
        텍스트를 형태소 단위로 분절한다.

        학습된 통계를 바탕으로 동적 프로그래밍으로 최적 분할점을 찾는다.
        캐시를 사용하여 반복 호출 시 속도 향상.

        Args:
            text: 분절할 텍스트

        Returns:
            분절된 형태소 리스트 (구두점/공백 포함)
        """
        if text in self._segment_cache:
            return self._segment_cache[text]

        result: list[str] = []

        # 텍스트를 문자 단위로 순회하며 구두점/공백과 단어를 분리
        i = 0
        n = len(text)
        while i < n:
            ch = text[i]
            if ch.isspace() or self._is_punct(ch):
                # 구두점/공백은 개별 토큰으로
                result.append(ch)
                i += 1
            else:
                # 연속된 non-punctuation 문자를 단어 추출
                j = i
                while j < n and not text[j].isspace() and not self._is_punct(text[j]):
                    j += 1
                word = text[i:j]
                result.extend(self._segment_word(word))
                i = j

        self._segment_cache[text] = result
        return result

    def _segment_word(self, word: str) -> list[str]:
        """단어 하나를 형태소로 분절한다 (동적 프로그래밍)."""
        if len(word) <= 1:
            return [word]

        chars = list(word)
        n = len(chars)

        # dp[i] = chars[0:i]까지의 최적 분할 점수
        dp = [float('-inf')] * (n + 1)
        dp[0] = 0.0
        # parent[i] = i 직전의 분할점
        parent = [-1] * (n + 1)

        # 형태소 후보: 1~4글자
        max_morph_len = min(4, n)

        for i in range(1, n + 1):
            best_score = float('-inf')
            best_start = -1
            for morph_len in range(1, min(max_morph_len, i) + 1):
                start = i - morph_len
                morph = ''.join(chars[start:i])

                # 형태소 점수 계산
                morph_score = self._score_morpheme(morph, start, i, chars)

                total = dp[start] + morph_score
                if total > best_score:
                    best_score = total
                    best_start = start

            dp[i] = best_score
            parent[i] = best_start

        # 역추적으로 분절 결과 재구성
        segments: list[str] = []
        i = n
        while i > 0:
            start = parent[i]
            if start < 0:
                # 분할점 못 찾으면 문자 단위로
                segments.append(chars[i - 1])
                i -= 1
            else:
                segments.append(''.join(chars[start:i]))
                i = start

        segments.reverse()
        return segments

    def _score_morpheme(self, morph: str, start: int, end: int, chars: list[str]) -> float:
        """형태소 후보의 점수를 계산한다 (높을수록 분절 단위로 적합)."""
        freq = self.morpheme_freq.get(morph, 0)
        if freq == 0:
            # 학습되지 않은 형태소: 문자 단위 점수 (낮음)
            return -2.0 * len(morph)

        # 기본 빈도 점수 (로그 스케일)
        score = math.log2(freq + 1) * 0.5

        # 경계 점수 추가
        contexts = self.morpheme_contexts.get(morph, {})
        boundary_score = contexts.get('boundary_score', 0.0)
        score += boundary_score * 0.3

        # 길이 패널티 (너무 짧은 형태소는 감쇠)
        if len(morph) == 1:
            score *= 0.5

        return score

    def get_boundary_positions(self, text: str) -> list[int]:
        """
        텍스트 내 형태소 경계 위치를 반환한다.

        Returns:
            경계 위치 인덱스 리스트 (텍스트 내 문자 인덱스)
        """
        segments = self.segment(text)
        positions: list[int] = []
        pos = 0
        for seg in segments:
            if seg.isspace() or all(c in self._punct_chars for c in seg):
                pos += len(seg)
                continue
            positions.append(pos)
            pos += len(seg)
        return positions

    def get_stats(self) -> dict:
        """분절기 통계를 반환한다."""
        return {
            'language': self.language,
            'num_morphemes': len(self.morpheme_freq),
            'total_chars': self.total_chars,
            'min_freq': self.min_morpheme_freq,
            'boundary_threshold': self.boundary_threshold,
            'cache_size': len(self._segment_cache),
        }


# 전역 인스턴스 (싱글톤)
_segmenters: dict[str, UnsupervisedMorphSegmenter] = {}


def get_morph_segmenter(language: str = 'ko') -> UnsupervisedMorphSegmenter:
    """언어별 무감독 형태소 분절기 싱글톤을 반환한다."""
    if language not in _segmenters:
        _segmenters[language] = UnsupervisedMorphSegmenter(language=language)
    return _segmenters[language]
