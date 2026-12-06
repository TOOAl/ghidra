#!/usr/bin/env python3
"""순수 Python 기반 한국어 형태소 분석기.

외부 형태소 분석기 (Kkma, Komoran, Mecab 등) 없이,
규칙 기반으로 한국어 문장을 형태소 단위로 분해한다.

순수 Python 구현, 외부 라이브러리 미사용, CPU 전용.

지원하는 형태소:
- 명사 (Noun): 일반 명사, 고유 명사
- 조사 (Particle): 주격, 객격, 장소, 도구, 동반, 소유, 주제
- 어미 (Ending): 종결 어미, 연결 어미
- 어간 (Stem): 동사/형용사 어간

주의: 이는 단순 규칙 기반 분석기로, 완벽한 형태소 분석을 보장하지 않는다.
대용량 형태소 사전이 필요하면 외부 사전 연동이 필요하다.
"""

from __future__ import annotations

import re
from typing import Optional


class KoreanMorphologicalAnalyzer:
    """순수 Python 기반 한국어 형태소 분석기.

    규칙 기반으로 한국어 문장을 형태소 단위로 분해한다.
    형태소 사전은 내장된 패턴 목록을 사용하며, 외부 사전 없이 동작한다.

    사용 예:
        analyzer = KoreanMorphologicalAnalyzer()
        morphs = analyzer.analyze("광합성은 식물이 빛 에너지를 화학 에너지로 변환하는 과정이다.")
        # ['광합성', '는', '식물', '이', '빛', '에너지', '를', '화학', '에너지', '로', '변환', '하는', '과정', '이다', '.']
    """

    # ------------------------------------------------------------------
    # 조사 목록 (길이 순 정렬: 긴 조사부터 매칭)
    # ------------------------------------------------------------------
    _PARTICLES: tuple[str, ...] = (
        # 3글자 조사
        '한테서', '에게서', '으로로', '이랑', '랑', '와', '과', '도', '만', '까지', '에서', '에서', '까지도',
        # 2글자 조사
        '이', '가', '은', '는', '을', '를', '에', '에서', '로', '으로', '와', '과', '의', '도', '만', '까지',
        '한테', '에게', '부터', '까지', '마저', '조차', '도', '만', '까지',
        # 1글자 조사
        '이', '가', '을', '를', '에', '의', '도', '만',
    )

    # 중복 제거 및 길이 내림차순 정렬 (긴 조사 우선 매칭)
    _PARTICLES_SORTED: tuple[str, ...] = tuple(
        sorted(set(_PARTICLES), key=len, reverse=True)
    )

    # ------------------------------------------------------------------
    # 종결 어미 목록 (길이 순 정렬)
    # ------------------------------------------------------------------
    _ENDINGS: tuple[str, ...] = (
        # 3글어 어미
        '습니다', '습니다', '았습니다', '었습니다', '였습니다', '였어요', '았어요', '었어요',
        '습니다', '입니다', '입니다', '었습니다', '았습니다', '였습니다',
        # 2글자 어미
        '니다', '습니다', '입니다', '예요', '이에요', '아요', '어요', '았다', '었다',
        '였다', '합니다', '합니다', '됩니다', '됩니다',
        # 1글자 어미
        '다', '나', '지', '요',
    )

    _ENDINGS_SORTED: tuple[str, ...] = tuple(
        sorted(set(_ENDINGS), key=len, reverse=True)
    )

    # ------------------------------------------------------------------
    # 접미사/파생 접미사 (명사형 어미 등)
    # ------------------------------------------------------------------
    _SUFFIXES: tuple[str, ...] = (
        '성', '성', '력', '력', '법', '법', '제', '제', '화', '화', '경', '경',
        '실', '실', '지', '지', '처', '처', '중', '중', '회', '회', '소', '소',
        '원', '원', '소', '소', '과', '과', '부', '부', '실', '실', '관', '관',
    )

    _SUFFIXES_SORTED: tuple[str, ...] = tuple(
        sorted(set(_SUFFIXES), key=len, reverse=True)
    )

    # ------------------------------------------------------------------
    # 불용어/기호
    # ------------------------------------------------------------------
    _PUNCTUATION: tuple[str, ...] = (
        '.', ',', '?', '!', ':', ';', '(', ')', '[', ']', '{', '}',
        '“', '”', '‘', '’', '„', '…', '‑', '–', '—', '~', '~', '@', '#', '$',
        '%', '^', '&', '*', '+', '=', '<', '>', '|', '\\', '/', '`', '"',
    )

    def __init__(self) -> None:
        """형태소 분석기를 초기화한다."""
        # 사용자 정의 사전 (동적 추가 가능)
        self._user_nouns: set[str] = set()
        self._user_verbs: set[str] = set()
        self._user_adjectives: set[str] = set()
        # 분석 결과 캐시: text -> list[str] (동일 텍스트 반복 분석 방지)
        self._analysis_cache: dict[str, list[str]] = {}
        # 도메인별 전문 용어 사전
        self._domain_nouns: dict[str, set[str]] = {
            '과학': {
                '광합성', '세포', '호흡', '포도당', 'ATP', '미토콘드리아',
                'DNA', '유전', '물', 'H2O', '지구', '태양', '공전',
                '에너지', '화학', '변환', '과학', '실험', '이론',
            },
            '역사': {
                '세종대왕', '한글', '창제', '조선', '실학', '실용', '학문',
                '임진왜란', '1592년', '역사', '유적', '문화', '전통',
            },
            '기술': {
                '인공지능', '컴퓨터', '과학', '기계', '학습', '패턴', '딥',
                '러닝', '신경망', '층', '자연어', '처리', '기술', '알고리즘',
                '데이터', '모델', '훈련', '예측', '분류', '클러스터',
            },
            '문학': {
                '문학', '언어', '예술', '표현', '소설', '소설가', '산문', '서사', '문학',
                '시', '시인', '수필', '평론', '작가', '독자', '텍스트', '해석',
            },
            '일반': {
                '서울', '대한민국', '수도', '사람', '인간', '회사', '기업',
                '정부', '조직', '단체', '일반', '사회', '문화', '경제',
            },
        }
        # 현재 적용 도메인
        self._current_domain: str = '일반'

    def set_domain(self, domain: str) -> None:
        """도메인을 설정하여 해당 도메인의 전문 용어를 사용한다.

        Args:
            domain: 도메인 이름 ('과학', '역사', '기술', '문학', '일반')
        """
        self._current_domain = domain
        self._analysis_cache.clear()

    def add_domain_noun(self, domain: str, noun: str) -> None:
        """도메인별 전문 명사를 사전에 추가한다.

        Args:
            domain: 도메인 이름
            noun: 추가할 명사
        """
        if domain not in self._domain_nouns:
            self._domain_nouns[domain] = set()
        self._domain_nouns[domain].add(noun)
        self._analysis_cache.clear()

    def _get_all_nouns(self) -> set[str]:
        """사용자 사전과 도메인 사전의 모든 명사를 반환한다."""
        all_nouns = set(self._user_nouns)
        all_nouns.update(self._domain_nouns.get(self._current_domain, set()))
        return all_nouns

    # ------------------------------------------------------------------
    # 사용자 사전 관리
    # ------------------------------------------------------------------
    def add_user_noun(self, noun: str) -> None:
        """사용자 정의 명사를 사전에 추가한다.

        Args:
            noun: 추가할 명사
        """
        self._user_nouns.add(noun)
        # 사전 변경으로 캐시 무효화
        self._analysis_cache.clear()

    def add_user_verb(self, verb: str) -> None:
        """사용자 정의 동사를 사전에 추가한다.

        Args:
            verb: 추가할 동사
        """
        self._user_verbs.add(verb)
        # 사전 변경으로 캐시 무효화
        self._analysis_cache.clear()

    def add_user_adjective(self, adj: str) -> None:
        """사용자 정의 형용사를 사전에 추가한다.

        Args:
            adj: 추가할 형용사
        """
        self._user_adjectives.add(adj)
        # 사전 변경으로 캐시 무효화
        self._analysis_cache.clear()

    # ------------------------------------------------------------------
    # 형태소 분석
    # ------------------------------------------------------------------
    def analyze(self, text: str) -> list[str]:
        """텍스트를 형태소 단위로 분해한다.

        Args:
            text: 분석할 한국어 텍스트

        Returns:
            list[str]: 형태소 목록 (조사, 어미 포함)
        """
        if not text:
            return []

        # 순수 Python 속도 최적화: 분석 결과 캐시 확인
        cached = self._analysis_cache.get(text)
        if cached is not None:
            return list(cached)  # 복사본 반환 (외부 수정 방지)

        # 1. 공백과 구두점으로 1차 분할
        raw_tokens = self._split_by_whitespace_and_punct(text)

        # 2. 각 토큰을 형태소로 2차 분해
        morphs: list[str] = []
        for token in raw_tokens:
            token = token.strip()
            if not token:
                continue

            # 구두점은 그대로 유지
            if token in self._PUNCTUATION:
                morphs.append(token)
                continue

            # 한글 포함 여부 확인
            if not re.search(r'[가-힣]', token):
                morphs.append(token)
                continue

            # 사용자 정의 사전 및 도메인 사전 확인
            all_nouns = self._get_all_nouns()
            if token in all_nouns or token in self._user_verbs or token in self._user_adjectives:
                morphs.append(token)
                continue

            # 형태소 분해
            token_morphs = self._decompose_token(token)
            morphs.extend(token_morphs)

        # 순수 Python 속도 최적화: 분석 결과를 캐시에 저장
        self._analysis_cache[text] = list(morphs)
        return morphs

    def _split_by_whitespace_and_punct(self, text: str) -> list[str]:
        """공백과 구두점으로 텍스트를 1차 분할한다.

        Args:
            text: 입력 텍스트

        Returns:
            list[str]: 분할된 토큰 목록
        """
        # 공백과 구두점으로 분할 (구두점은 별도 토큰으로 유지)
        pattern = r'([\s\u3000.,!?:;\uFF0C\uFF1A\uFF1B\uFF01\uFF1F\uFF0E\u3002\uff1b\uff1a\uff0c\uff1f\uff01\uff0e\u3001\u300a\u300b\u3008\u3009\u300c\u300d\u300e\u300f\u3010\u3011\u3014\u3015\u3016\u3017\u3018\u3019\u301a\u301b\u301c\u301d\u301e\u301f\u3020\u3021\u3022\u3023\u3024\u3025\u3026\u3027\u3028\u3029\u302a\u302b\u302c\u302d\u302e\u302f\u3030\u3031\u3032\u3033\u3034\u3035\u3036\u3037\u3038\u3039\u303a\u303b\u303c\u303d\u303e\u303f\u3040\u3041\u3042\u3043\u3044\u3045\u3046\u3047\u3048\u3049\u304a\u304b\u304c\u304d\u304e\u304f\u3050\u3051\u3052\u3053\u3054\u3055\u3056\u3057\u3058\u3059\u305a\u305b\u305c\u305d\u305e\u305f\u3060\u3061\u3062\u3063\u3064\u3065\u3066\u3067\u3068\u3069\u306a\u306b\u306c\u306d\u306e\u306f\u3070\u3071\u3072\u3073\u3074\u3075\u3076\u3077\u3078\u3079\u307a\u307b\u307c\u307d\u307e\u307f\u3080\u3081\u3082\u3083\u3084\u3085\u3086\u3087\u3088\u3089\u308a\u308b\u308c\u308d\u308e\u308f\u3090\u3091\u3092\u3093\u3094\u3095\u3096\u3097\u3098\u3099\u309a\u309b\u309c\u309d\u309e\u309f\u30a0\u30a1\u30a2\u30a3\u30a4\u30a5\u30a6\u30a7\u30a8\u30a9\u30aa\u30ab\u30ac\u30ad\u30ae\u30af\u30b0\u30b1\u30b2\u30b3\u30b4\u30b5\u30b6\u30b7\u30b8\u30b9\u30ba\u30bb\u30bc\u30bd\u30be\u30bf\u30bb\u30bc\u30bd\u30be\u30bf\u30bb\u30bc\u30bd\u30be\u30bf\u30bb\u30bc\u30bd\u30be\u30bf\u30c0\u30c1\u30c2\u30c3\u30c4\u30c5\u30c6\u30c7\u30c8\u30c9\u30ca\u30cb\u30cc\u30cd\u30ce\u30cf\u30d0\u30d1\u30d2\u30d3\u30d4\u30d5\u30d6\u30d7\u30d8\u30d9\u30da\u30db\u30dc\u30dd\u30de\u30df\u30e0\u30e1\u30e2\u30e3\u30e4\u30e5\u30e6\u30e7\u30e8\u30e9\u30ea\u30eb\u30ec\u30ed\u30ee\u30ef\u30f0\u30f1\u30f2\u30f3\u30f4\u30f5\u30f6\u30f7\u30f8\u30f9\u30fa\u30fb\u30fc\u30fd\u30fe\u30ff])'
        parts = re.split(pattern, text)
        # 빈 문자열 제거
        return [p for p in parts if p.strip()]

    def _decompose_token(self, token: str) -> list[str]:
        """단일 토큰을 형태소로 분해한다.

        순서:
        1. 조사 제거 (뒤에서부터)
        2. 어미 제거 (뒤에서부터)
        3. 접미사 제거 (뒤에서부터)
        4. 나머지는 명사/어간으로 간주

        Args:
            token: 분해할 토큰

        Returns:
            list[str]: 형태소 목록
        """
        if len(token) <= 1:
            return [token]

        morphs: list[str] = []
        remaining = token

        # 1. 조사 제거 (최대 2개까지, 길이 내림차순)
        particle_found = True
        while particle_found and len(remaining) > 1:
            particle_found = False
            for particle in self._PARTICLES_SORTED:
                if remaining.endswith(particle) and len(remaining) > len(particle):
                    stem = remaining[: -len(particle)]
                    if len(stem) >= 1:
                        remaining = stem
                        morphs.insert(0, particle)  # 조사는 앞에 삽입 (뒤에서 제거하므로)
                        particle_found = True
                        break

        # 2. 어미 제거 (최대 2개까지)
        ending_found = True
        while ending_found and len(remaining) > 1:
            ending_found = False
            for ending in self._ENDINGS_SORTED:
                if remaining.endswith(ending) and len(remaining) > len(ending):
                    stem = remaining[: -len(ending)]
                    if len(stem) >= 1:
                        remaining = stem
                        morphs.insert(0, ending)
                        ending_found = True
                        break

        # 3. 접미사 제거 (보수적으로: 길이가 2 이상이고, 접미사 제거 후 어간이 2글자 이상인 경우만)
        # '성' 같이 명사의 일부일 수도 있는 접미사는 과도한 분할을 방지하기 위해 제거하지 않음
        for suffix in self._SUFFIXES_SORTED:
            if (
                remaining.endswith(suffix)
                and len(remaining) > len(suffix) + 1  # 어간이 최소 2글자 이상
                and len(suffix) >= 2  # 접미사 자체도 2글자 이상 (1글자 '성' 등은 제외)
            ):
                stem = remaining[: -len(suffix)]
                if len(stem) >= 2:
                    remaining = stem
                    morphs.insert(0, suffix)
                    break

        # 4. 나머지를 명사/어간으로 추가
        if remaining:
            morphs.insert(0, remaining)

        return morphs if morphs else [token]

    def analyze_batch(self, texts: list[str]) -> list[list[str]]:
        """여러 텍스트를 배치로 형태소 분석한다.

        Args:
            texts: 분석할 텍스트 목록

        Returns:
            list[list[str]]: 각 텍스트별 형태소 목록
        """
        return [self.analyze(text) for text in texts]

    def get_morph_count(self, text: str) -> int:
        """텍스트의 형태소 수를 반환한다.

        Args:
            text: 분석할 텍스트

        Returns:
            int: 형태소 수
        """
        return len(self.analyze(text))


# 전역 분석기 인스턴스 (싱글턴)
_morph_analyzer: Optional[KoreanMorphologicalAnalyzer] = None


def get_morphological_analyzer() -> KoreanMorphologicalAnalyzer:
    """전역 한국어 형태소 분석기 인스턴스를 반환한다 (싱글톤)."""
    global _morph_analyzer
    if _morph_analyzer is None:
        _morph_analyzer = KoreanMorphologicalAnalyzer()
    return _morph_analyzer


def morph_analyze(text: str) -> list[str]:
    """텍스트를 형태소로 분해한다 (편의 함수).

    Args:
        text: 분석할 한국어 텍스트

    Returns:
        list[str]: 형태소 목록
    """
    return get_morphological_analyzer().analyze(text)
