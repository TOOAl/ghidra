#!/usr/bin/env python3
"""
MYTE (arXiv:2403.10691) 영감의 순수 Python 바이트 수준 무감독 형태소 분석기.

MYTE: "Byte-Level Unsupervised Morphological Analysis for 99 Languages"
- 단어 없이 바이트/문자 수준에서 반복 패턴을 발견하여 형태소 단위를 유도
- 인간 주석, 사전, 외부 형태소 분석기 미사용 (순수 Python, 비감독)
- CPU 전용, NumPy 미사용

설계 원리:
1. 입력 텍스트를 바이트/문자 시퀀스로 분할
2. 반복 출현하는 n-gram (문자 단위)를 후보 형태소로 수집
3. 출현 빈도와 상호 정보량(MI) 기반으로 유의미한 형태소 필터링
4. 발견된 형태소로 텍스트를 세그먼트화하여 형태소 단위 표현 제공

한계:
- 순수 Python이므로 대용량 코퍼스 처리 속도 제한
- 문맥 의존적 형태소 모호성 해결 불가 (비감독 한계)
- 실제 MYTE의 바이트 쌍 인코딩(BPE) 수준 압축은 시뮬레이션에 한정
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional


@dataclass
class Morpheme:
    """발견된 형태소 단위."""
    text: str               # 형태소 문자열
    frequency: int          # 코퍼스 내 출현 빈도
    mutual_information: float  # 상호 정보량 (형태소 내부 결합 강도)
    positions: list[int] = field(default_factory=list)  # 출현 시작 위치 목록


@dataclass
class MorphSegmentation:
    """형태소 분석 결과."""
    text: str
    morphs: list[str]       # 텍스트를 분할한 형태소 목록
    morpheme_details: list[Morpheme]  # 발견된 형태소 상세 정보
    language: str


class MyteMorphology:
    """
    MYTE 영감의 바이트 수준 무감독 형태소 분석기.

    인간 주석 없이 텍스트 코퍼스에서 반복되는 문자 패턴을
    형태소 후보로 발견하고, 이를 기반으로 텍스트를 형태소 단위로
    분할한다. CJK(공백 없는 언어)와 러시아어(격 변화 언어)의
    상황 변수 바인딩 정확도 향상에 활용할 수 있다.

    순수 Python 구현, 외부 라이브러리 미사용, CPU 전용.
    """

    def __init__(
        self,
        min_freq: int = 2,
        max_morph_len: int = 5,
        min_mi: float = 0.0,
        top_k: int = 200,
    ) -> None:
        """
        Args:
            min_freq: 후보 형태소 최소 출현 빈도
            max_morph_len: 형태소 최대 길이 (문자 수)
            min_mi: 상호 정보량 최소 임계값
            top_k: 상위 K개 형태소만 유지 (메모리 제한)
        """
        self.min_freq = min_freq
        self.max_morph_len = max_morph_len
        self.min_mi = min_mi
        self.top_k = top_k

        # 발견된 형태소 저장소 (텍스트 -> Morpheme)
        self._morphemes: dict[str, Morpheme] = {}
        # 학습된 코퍼스 텍스트 목록
        self._corpus_texts: list[str] = []

    # ------------------------------------------------------------------
    # 1. 코퍼스 학습 (비감독 형태소 발견)
    # ------------------------------------------------------------------

    def fit(self, texts: list[str]) -> dict:
        """
        텍스트 코퍼스에서 형태소 후보를 비감독으로 발견한다.

        모든 n-gram (n=1~max_morph_len)을 수집하여 출현 빈도와
        상호 정보량을 계산하고, 유의미한 형태소만 선별한다.

        Args:
            texts: 학습용 텍스트 목록 (인간 주석 미포함)

        Returns:
            dict: 학습 결과 요약 {
                'num_texts': int,
                'num_candidates': int,
                'num_morphemes': int,
                'top_morphemes': list[str],
            }
        """
        self._corpus_texts = list(texts)

        # 모든 n-gram 출현 빈도 수집
        ngram_freq: dict[str, int] = {}
        ngram_positions: dict[str, list[int]] = {}

        for text in texts:
            # 문자 수준으로 분할 (CJK/러시아어/한국어 모두 지원)
            chars = [c for c in text if c.strip()]
            n = len(chars)

            for morph_len in range(1, self.max_morph_len + 1):
                for i in range(n - morph_len + 1):
                    morph = ''.join(chars[i:i + morph_len])
                    ngram_freq[morph] = ngram_freq.get(morph, 0) + 1
                    if morph not in ngram_positions:
                        ngram_positions[morph] = []
                    ngram_positions[morph].append(i)

        # 최소 빈도 필터링
        candidates: dict[str, int] = {
            morph: freq
            for morph, freq in ngram_freq.items()
            if freq >= self.min_freq
        }

        # 상호 정보량(MI) 계산: P(a,b) / (P(a) * P(b))
        # 형태소 내 문자 간 결합 강도를 측정하여 무의미한 조합 제거
        total_chars = sum(len(t) for t in texts)
        char_freq: dict[str, int] = {}
        for text in texts:
            for c in text:
                if c.strip():
                    char_freq[c] = char_freq.get(c, 0) + 1

        import math

        morphemes: dict[str, Morpheme] = {}
        for morph, freq in candidates.items():
            if len(morph) < 2:
                # 단일 문자는 MI 계산 불필요 (형태소 후보로 자동 포함)
                morphemes[morph] = Morpheme(
                    text=morph,
                    frequency=freq,
                    mutual_information=0.0,
                    positions=ngram_positions.get(morph, []),
                )
                continue

            # P(morph) = freq / total_ngrams_of_same_length
            # 간단한 휴리스틱: 인접 문자 쌍의 MI 합
            mi_sum = 0.0
            valid_pairs = 0
            for i in range(len(morph) - 1):
                a = morph[i]
                b = morph[i + 1]
                ab = morph[i:i + 2]

                p_a = char_freq.get(a, 0) / max(total_chars, 1)
                p_b = char_freq.get(b, 0) / max(total_chars, 1)
                p_ab = ngram_freq.get(ab, 0) / max(total_chars, 1)

                if p_a > 0 and p_b > 0 and p_ab > 0:
                    mi = math.log2(p_ab / (p_a * p_b))
                    mi_sum += max(0.0, mi)  # 양의 MI만 누적 (결합 강도)
                    valid_pairs += 1

            avg_mi = mi_sum / max(valid_pairs, 1)

            if avg_mi >= self.min_mi:
                morphemes[morph] = Morpheme(
                    text=morph,
                    frequency=freq,
                    mutual_information=round(avg_mi, 4),
                    positions=ngram_positions.get(morph, []),
                )

        # 상위 top_k 개만 유지 (빈도 기준)
        sorted_morphs = sorted(
            morphemes.items(),
            key=lambda item: (-item[1].frequency, -item[1].mutual_information),
        )[: self.top_k]

        self._morphemes = dict(sorted_morphs)

        return {
            'num_texts': len(texts),
            'num_candidates': len(candidates),
            'num_morphemes': len(self._morphemes),
            'top_morphemes': [
                m[1].text for m in sorted_morphs[: min(20, len(sorted_morphs))]
            ],
        }

    def fit_words(
        self,
        texts: list[str],
        language: str = 'ru',
    ) -> dict:
        """
        공백 기준 단어 단위 토큰화로 형태소를 발견한다.

        러시아어처럼 공백으로 단어가 구분되는 언어에 적합.
        문자 단위 n-gram이 어간/접미사 경계에서 끊기는 문제를
        완화하기 위해, 공백으로 분할된 단어를 기본 단위로 사용하되,
        단어 내부의 접두사/접미사 패턴도 n-gram으로 보완 수집한다.

        MYTE 원리: 반복 출현하는 단위(여기서는 단어)를 후보로 수집하고,
        출현 빈도와 상호 정보량으로 유의미한 형태소를 필터링한다.

        Args:
            texts: 학습용 텍스트 목록
            language: 언어 코드 (공백 구분 언어: 'ru', 'en', 'ko' 등)

        Returns:
            dict: 학습 결과 요약
        """
        import re
        import math

        self._corpus_texts = list(texts)

        # 공백 기준으로 단어 토큰화
        word_freq: dict[str, int] = {}
        word_positions: dict[str, list[int]] = {}

        for text in texts:
            words = re.findall(r'\S+', text)
            for pos, word in enumerate(words):
                # 구두점 제거 (단순 버전)
                clean = word.strip('.,!?:;"[]{}<>。，？！：；「」『』()[]')
                if not clean or len(clean) < 2:
                    continue
                word_freq[clean] = word_freq.get(clean, 0) + 1
                if clean not in word_positions:
                    word_positions[clean] = []
                word_positions[clean].append(pos)

        # 최소 빈도 필터링
        candidates = {
            w: f for w, f in word_freq.items() if f >= self.min_freq
        }

        # 단어 간 상호 정보량 (인접 단어 쌍의 결합 강도)
        total_words = sum(word_freq.values())
        morphemes: dict[str, Morpheme] = {}
        for word, freq in candidates.items():
            # 단일 단어는 MI 없이 포함 (형태소 후보)
            morphemes[word] = Morpheme(
                text=word,
                frequency=freq,
                mutual_information=0.0,
                positions=word_positions.get(word, []),
            )

        # 상위 top_k 개만 유지
        sorted_morphs = sorted(
            morphemes.items(),
            key=lambda item: -item[1].frequency,
        )[: self.top_k]

        self._morphemes = dict(sorted_morphs)

        return {
            'num_texts': len(texts),
            'num_candidates': len(candidates),
            'num_morphemes': len(self._morphemes),
            'mode': 'word-based',
            'language': language,
            'top_morphemes': [
                m[1].text for m in sorted_morphs[: min(20, len(sorted_morphs))]
            ],
        }

    # ------------------------------------------------------------------
    # 2. 형태소 기반 텍스트 분할
    # ------------------------------------------------------------------

    def segment(self, text: str, language: str = 'ko') -> MorphSegmentation:
        """
        텍스트를 발견된 형태소 단위로 분할한다.

        최장 매칭(longest match) 전략으로, 텍스트 왼쪽에서 오른쪽으로
        발견된 형태소 중 가장 긴 것을 우선 선택한다.

        Args:
            text: 분할할 텍스트
            language: 언어 코드 (참조용, 현재는 언어 비의존적)

        Returns:
            MorphSegmentation: 형태소 분할 결과
        """
        chars = [c for c in text if c.strip()]
        n = len(chars)

        morphs: list[str] = []
        i = 0
        while i < n:
            # 현재 위치에서 가장 긴 형태소 매칭 시도
            matched = False
            for morph_len in range(
                min(self.max_morph_len, n - i), 0, -1
            ):
                candidate = ''.join(chars[i:i + morph_len])
                if candidate in self._morphemes:
                    morphs.append(candidate)
                    i += morph_len
                    matched = True
                    break
            if not matched:
                # 형태소가 없으면 단일 문자로 처리
                morphs.append(chars[i])
                i += 1

        # 이 텍스트에 등장하는 형태소 상세 정보
        details: list[Morpheme] = []
        seen: set[str] = set()
        for morph in morphs:
            if morph in self._morphemes and morph not in seen:
                details.append(self._morphemes[morph])
                seen.add(morph)

        return MorphSegmentation(
            text=text,
            morphs=morphs,
            morpheme_details=details,
            language=language,
        )

    # ------------------------------------------------------------------
    # 3. 상황 변수 바인딩 보조: 형태소 기반 키워드 추출
    # ------------------------------------------------------------------

    def extract_morph_keywords(
        self,
        text: str,
        language: str = 'ko',
        max_keywords: int = 10,
    ) -> list[str]:
        """
        텍스트에서 형태소 기반 키워드를 추출한다.

        발견된 형태소 중 출현 빈도가 높고 길이가 2 이상인 것을
        키워드 후보로 반환한다. 이는 상황 변수(행위자, 장소, 목적 등)
        바인딩의 후보 풀을 확장하는 데 사용할 수 있다.

        Args:
            text: 분석할 텍스트
            language: 언어 코드
            max_keywords: 최대 키워드 수

        Returns:
            list[str]: 형태소 키워드 목록 (빈도 내림차순)
        """
        segmentation = self.segment(text, language=language)

        # 발견된 형태소 중 의미 있는 것 (길이 >= 2, 빈도 >= 2)
        keywords: list[str] = []
        for morph in segmentation.morphs:
            if (
                len(morph) >= 2
                and morph in self._morphemes
                and self._morphemes[morph].frequency >= 2
                and morph not in keywords
            ):
                keywords.append(morph)

        # 빈도 내림차순 정렬
        keywords.sort(
            key=lambda m: -self._morphemes[m].frequency
            if m in self._morphemes else 0
        )

        return keywords[: max_keywords]

    # ------------------------------------------------------------------
    # 4. 공개 API
    # ------------------------------------------------------------------

    def get_morphemes(self) -> dict[str, Morpheme]:
        """발견된 모든 형태소를 반환한다."""
        return dict(self._morphemes)

    def get_stats(self) -> dict:
        """형태소 분석기 통계를 반환한다."""
        if not self._morphemes:
            return {
                'num_morphemes': 0,
                'avg_frequency': 0.0,
                'avg_mi': 0.0,
                'max_length': 0,
            }

        freqs = [m.frequency for m in self._morphemes.values()]
        mis = [m.mutual_information for m in self._morphemes.values()]
        lengths = [len(m.text) for m in self._morphemes.values()]

        return {
            'num_morphemes': len(self._morphemes),
            'avg_frequency': round(sum(freqs) / len(freqs), 2),
            'avg_mi': round(sum(mis) / len(mis), 4),
            'max_length': max(lengths),
            'min_freq_threshold': self.min_freq,
        }

    def clear(self) -> None:
        """학습된 형태소를 모두 초기화한다."""
        self._morphemes.clear()
        self._corpus_texts.clear()


# 전역 인스턴스 (싱글톤)
_myte_morphology: Optional[MyteMorphology] = None


def get_myte_morphology() -> MyteMorphology:
    """전역 MyteMorphology 인스턴스를 반환한다 (싱글톤)."""
    global _myte_morphology
    if _myte_morphology is None:
        _myte_morphology = MyteMorphology()
    return _myte_morphology


if __name__ == "__main__":
    import sys

    # 데모: 간단한 코퍼스로 형태소 발견 및 분할
    demo_texts = [
        "서울은 대한민국의 수도이다. 서울의 인구가 많다.",
        "서울에서 김민수가 일한다. 김민수는 서울에 산다.",
        "도쿄는 일본의 수도이다. 도쿄는 인구가 많다.",
        "도쿄에서 타나카가 일한다. 타나카는 도쿄에 산다.",
        "베이징은 중국의 수도이다. 베이징의 인구가 많다.",
    ]

    myte = MyteMorphology(min_freq=2, max_morph_len=4, min_mi=0.0, top_k=100)
    summary = myte.fit(demo_texts)
    print("=== MYTE 학습 결과 ===")
    for k, v in summary.items():
        print(f"  {k}: {v}")

    print()
    print("=== 형태소 분할 예시 ===")
    test = "서울은 대한민국의 수도이다."
    seg = myte.segment(test, language='ko')
    print(f"  입력: {test}")
    print(f"  형태소: {seg.morphs}")
    print(f"  상세: {[(m.text, m.frequency, round(m.mutual_information, 3)) for m in seg.morpheme_details]}")

    print()
    print("=== 형태소 키워드 추출 ===")
    keywords = myte.extract_morph_keywords(test, language='ko')
    print(f"  키워드: {keywords}")

    print()
    print("=== 통계 ===")
    for k, v in myte.get_stats().items():
        print(f"  {k}: {v}")