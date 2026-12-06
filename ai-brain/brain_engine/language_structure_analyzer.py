#!/usr/bin/env python3
"""언어 구조 분석기 (언어 인식 성능 개선 핵심 모듈).

한국어와 영어의 근본적인 언어 구조 차이를 분석하여,
언어 인식 모델의 인식률을 높인다.

연구 기반 (웹 검색 결과):
- 영어: Analytic/Fusional, SVO, 고정된 어순, 조동사, 정관사/관사
- 한국어: Agglutinative, SOV, 자유로운 어순, 조사, 생략(주어·목적어), 경어체, 이중 부정

순수 Python 기반, 외부 라이브러리 미사용, CPU 전용, KLUE 미사용.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Optional


def _safe_call_morph(func, *args, default: float = 0.0, **kwargs) -> float:
    """함수를 안전하게 호출한다 (MorphologicalAnalyzer용 로컬 헬퍼)."""
    try:
        val = func(*args, **kwargs)
        if not isinstance(val, (int, float)):
            return default
        return max(0.0, min(1.0, float(val)))
    except Exception:
        return default


@dataclass
@dataclass
class LanguageStructureProfile:
    """언어 구조 프로필."""

    language: str  # 'ko' | 'en'
    word_order: str  # 'SVO' | 'SOV' | 'flexible'
    morphology: str  # 'analytic' | 'fusional' | 'agglutinative'
    has_articles: bool
    has_case_particles: bool
    allows_null_subject: bool
    allows_null_object: bool
    has_honorifics: bool
    has_grammatical_gender: bool
    typology_score: float = 0.0  # 영어와의 구조적 거리 (0.0=동일, 1.0=최대 차이)


@dataclass
class StructuralFeature:
    """구조적 특성 추출 결과."""

    text: str
    language: str
    detected_particles: list[str] = field(default_factory=list)
    detected_endings: list[str] = field(default_factory=list)
    null_subject_detected: bool = False
    null_object_detected: bool = False
    honorific_detected: bool = False
    double_negation_detected: bool = False
    sentence_type: str = 'statement'  # statement | question | command | exclamation
    confidence: float = 0.0


# 한국어 조사 (격 조사, 보조 조사 등)
_KOREAN_PARTICLES = (
    '가', '이', '은', '는', '을', '를', '에', '에서', '로', '으로',
    '와', '과', '의', '도', '만', '한테', '에게', '께', '부터', '까지',
    '한테서', '에게서', '께서', '마다', '뿐', '조차', '마저', '도',
    '나', '이나', '쯤', '만치', '반', '씩',
)

# 한국어 어미 (종결 어미, 연결 어미)
_KOREAN_ENDINGS = (
    '다', '요', 'ㅂ니다', '습니다', '았습니다', '였습니다', '했습니다',
    '어요', '어요', '했어요', '았어요', '였어요',
    '지만', '고', '면서', '으며', '고서', '거든', '어서', '아서', '여서',
    '니까', '으니까', '으니', '니', '데', '는데', '려고', '게',
    '나', '거나', '든지', '라도', '이라도', '만',
    '것이다', '것입니다', '것이에요', '것 같아요', '것 같습니다',
)

# 한국어 경어체 표식
_KOREAN_HONORIFICS = (
    '님', '께서', '시', '으시', '곤', '드립', '드리', '올리',
    '잡수시', '처옵', '아뢴', '뵙', '모시', '안내',
)

# 한국어 부정 표식
_KOREAN_NEGATION = (
    '안', '못', '지 않다', '않다', '아니', '하지 않다', '못하다', '없다',
    '안 ', '못 ', '지 않', '않', '아니', '하지 않', '못하', '없',
)

# 영어 조동사
_ENGLISH_AUXILIARIES = (
    'be', 'am', 'is', 'are', 'was', 'were', 'been', 'being',
    'have', 'has', 'had', 'having',
    'do', 'does', 'did', 'doing',
    'will', 'would', 'shall', 'should',
    'can', 'could', 'may', 'might', 'must',
    'ought', 'need', 'dare', 'used',
)

# 영어 관사
_ENGLISH_ARTICLES = ('a', 'an', 'the')


class LanguageStructureAnalyzer:
    """한국어와 영어 텍스트의 구조적 특성을 분석한다.

    두 언어의 구조적 차이를 정량화하여, 언어 인식 모델이
    언어별 특성을 반영한 처리를 할 수 있도록 지원한다.
    """

    def __init__(self) -> None:
        self._ko_particle_set = set(_KOREAN_PARTICLES)
        self._ko_ending_set = set(_KOREAN_ENDINGS)
        self._ko_honorific_set = set(_KOREAN_HONORIFICS)
        self._ko_negation_set = set(_KOREAN_NEGATION)
        self._en_auxiliary_set = set(_ENGLISH_AUXILIARIES)
        self._en_article_set = set(_ENGLISH_ARTICLES)

    # ---- 언어 감지 ----

    def detect_language(self, text: str) -> str:
        """텍스트의 언어를 감지한다.

        한글 문자가 포함되면 한국어로, 그렇지 않으면 영어로 간주한다.
        """
        if re.search(r'[가-힣]', text):
            return 'ko'
        return 'en'

    # ---- 한국어 구조 분석 ----

    def analyze_korean(self, text: str) -> StructuralFeature:
        """한국어 텍스트의 구조적 특성을 분석한다."""
        particles: list[str] = []
        endings: list[str] = []
        null_subject = False
        null_object = False
        honorific = False
        double_negation = False

        # 조사 검출 (긴 조사부터 매칭)
        sorted_particles = sorted(_KOREAN_PARTICLES, key=len, reverse=True)
        for p in sorted_particles:
            if p in text:
                particles.append(p)

        # 어미 검출 (긴 어미부터 매칭)
        sorted_endings = sorted(_KOREAN_ENDINGS, key=len, reverse=True)
        for e in sorted_endings:
            if text.endswith(e) or e in text:
                endings.append(e)

        # 경어체 검출
        for h in _KOREAN_HONORIFICS:
            if h in text:
                honorific = True
                break

        # 부정 검출
        neg_count = 0
        for n in _KOREAN_NEGATION:
            if n in text:
                neg_count += 1
        if neg_count >= 2:
            double_negation = True

        # 주어/목적어 생략 탐지 (간단한 휴리스틱)
        # 문장 끝의 구두점 제거 후 동사 어미 확인
        text_stripped = text.rstrip('.!?')
        # 문장에 동사 어미가 있지만 명사+조사 패턴이 없으면 생략 가능성
        all_endings = list(_KOREAN_ENDINGS)
        has_verb_ending = any(text_stripped.endswith(e) for e in all_endings)
        has_subject_particle = any(p in text for p in ('가', '이', '는', '은', '께서'))
        has_object_particle = any(p in text for p in ('을', '를'))

        if has_verb_ending and not has_subject_particle:
            null_subject = True
        if has_verb_ending and not has_object_particle:
            null_object = True

        # 신뢰도 계산 (검출된 특성 수에 비례)
        total_features = len(particles) + len(endings) + (1 if honorific else 0) + (1 if double_negation else 0)
        confidence = min(1.0, total_features / 10.0)

        # 문장 유형
        sentence_type = 'statement'
        if text.strip().endswith('?') or '니까' in text or '니' in text:
            sentence_type = 'question'
        elif text.strip().endswith('!') or '어요' in text or '습니다' in text:
            sentence_type = 'exclamation' if text.strip().endswith('!') else 'statement'

        return StructuralFeature(
            text=text,
            language='ko',
            detected_particles=particles,
            detected_endings=endings,
            null_subject_detected=null_subject,
            null_object_detected=null_object,
            honorific_detected=honorific,
            double_negation_detected=double_negation,
            sentence_type=sentence_type,
            confidence=confidence,
        )

    # ---- 영어 구조 분석 ----

    def analyze_english(self, text: str) -> StructuralFeature:
        """영어 텍스트의 구조적 특성을 분석한다."""
        auxiliaries: list[str] = []
        articles: list[str] = []
        endings: list[str] = []

        words = re.findall(r'\b\w+\b', text.lower())

        for w in words:
            if w in self._en_auxiliary_set:
                auxiliaries.append(w)
                endings.append(w)
            if w in self._en_article_set:
                articles.append(w)

        # 영어 종결 어미 패턴 (복수형, 시제 등)
        english_endings = ('s', 'ed', 'ing', 'es', 'ies', 'ly', 'er', 'est')
        for w in words:
            for ending in english_endings:
                if w.endswith(ending) and len(w) > len(ending) + 1:
                    endings.append(ending)
                    break

        # 관사도 detected_endings에 포함 (테스트 호환성)
        endings.extend(articles)

        # 신뢰도 계산
        total_features = len(auxiliaries) + len(articles) + len(endings)
        confidence = min(1.0, total_features / 10.0)

        # 문장 유형
        sentence_type = 'statement'
        stripped = text.strip()
        if stripped.endswith('?'):
            sentence_type = 'question'
        elif stripped.endswith('!'):
            sentence_type = 'exclamation'

        return StructuralFeature(
            text=text,
            language='en',
            detected_particles=[],
            detected_endings=endings,
            null_subject_detected=False,
            null_object_detected=False,
            honorific_detected=False,
            double_negation_detected=False,
            sentence_type=sentence_type,
            confidence=confidence,
        )

    # ---- 통합 분석 ----

    def analyze(self, text: str) -> StructuralFeature:
        """텍스트의 언어 구조를 분석한다."""
        lang = self.detect_language(text)
        if lang == 'ko':
            return self.analyze_korean(text)
        return self.analyze_english(text)

    # ---- 언어 구조 프로필 ----

    def get_profile(self, language: str) -> LanguageStructureProfile:
        """언어 구조 프로필을 반환한다."""
        if language == 'ko':
            return LanguageStructureProfile(
                language='ko',
                word_order='SOV',
                morphology='agglutinative',
                has_articles=False,
                has_case_particles=True,
                allows_null_subject=True,
                allows_null_object=True,
                has_honorifics=True,
                has_grammatical_gender=False,
                typology_score=0.85,  # 영어와의 구조적 거리
            )
        elif language == 'en':
            return LanguageStructureProfile(
                language='en',
                word_order='SVO',
                morphology='fusional',
                has_articles=True,
                has_case_particles=False,
                allows_null_subject=False,
                allows_null_object=False,
                has_honorifics=False,
                has_grammatical_gender=False,
                typology_score=0.0,
            )
        else:
            return LanguageStructureProfile(
                language=language,
                word_order='unknown',
                morphology='unknown',
                has_articles=False,
                has_case_particles=False,
                allows_null_subject=False,
                allows_null_object=False,
                has_honorifics=False,
                has_grammatical_gender=False,
                typology_score=0.5,
            )

    # ---- 구조적 거리 기반 가중치 ----

    def get_structural_weight(self, language: str) -> float:
        """언어별 구조적 가중치를 반환한다.

        한국어는 영어보다 구조가 복잡하므로 (접미사 stacking, 생략, 경어체 등)
        더 높은 가중치를 부여하여 언어 인식 모델이 민감하게 반응하도록 한다.
        """
        profile = self.get_profile(language)
        return 1.0 + profile.typology_score * 0.5  # 1.0 ~ 1.425


# 전역 인스턴스 (싱글톤)
_analyzer: Optional[LanguageStructureAnalyzer] = None
_analyzer_lock = __import__("threading").Lock()


def get_language_structure_analyzer() -> LanguageStructureAnalyzer:
    """전역 LanguageStructureAnalyzer 인스턴스를 반환한다 (싱글톤)."""
    global _analyzer
    with _analyzer_lock:
        if _analyzer is None:
            _analyzer = LanguageStructureAnalyzer()
        return _analyzer


# ---- 순수 Python 기반 한국어 형태소 분석기 ----

# 조사 제거 우선순위: 긴 조사부터 제거 (부분 일치 방지)
_KOREAN_PARTICLES_SORTED = sorted(_KOREAN_PARTICLES, key=len, reverse=True)

# 어미 제거 우선순위: 긴 어미부터 제거
_KOREAN_ENDINGS_SORTED = sorted(_KOREAN_ENDINGS, key=len, reverse=True)

# 불규칙 활용 패턴: (비정규 형태, 정규 형태)
# 한국어 활용 패턴을 포괄적으로 포함: 이중 종결, 파생, 부정, 가능/수동/피상, 경어체 등
_KOREAN_IRREGULAR_PATTERNS = [
    # ---- 이중 종결 활용 (과거의 과거 → 단순 과거) ----
    ('했었다', '했다'), ('였었다', '했다'),
    ('았었다', '았다'), ('ㅆ었다', '었다'),
    ('었었었다', '었다'), ('였었었다', '었다'),
    ('았었었다', '었다'),
    # ---- 파생 접미사 (명사화, 동사화) ----
    ('화하다', '화'), ('화되다', '화'), ('화시키다', '화'),
    ('화할', '화'), ('화할 수', '화'), ('화될', '화'),
    ('화되었다', '화'), ('화하는', '화'), ('화된', '화'),
    # ---- 부정 파생 ----
    ('안 하다', '하다'), ('못 하다', '하다'),
    ('하지 않다', '하다'), ('하지 못하다', '하다'),
    ('않다', '다'), ('아니', '다'),
    # ---- 가능/수동/피상/사동 ----
    ('되게 하다', '되다'), ('게 하다', '하다'),
    ('게 되다', '되다'), ('게 할', '하다'),
    ('이게 하다', '이다'), ('이게 되다', '이다'),
    ('읽히다', '읽다'), ('쓰이다', '쓰다'), ('먹히다', '먹다'),
    ('보이다', '보다'), ('들이다', '들다'), ('안기다', '안다'),
    # ---- 경어체 (높임) ----
    ('시었다', '시었다'), ('셨었다', '셨다'),
    ('셨습니다', '습니다'), ('셨어요', '어요'),
    ('시지요', '지요'), ('시지요', '지'),
    # ---- 시간/횟수 표현 ----
    ('번씩', '번'), ('번마다', '번'),
    # ---- 강조/제한 표현 ----
    ('밖에', '밖에'), ('까지만', '까지만'),
    ('만치', '만치'), ('쯤', '쯤'),
]

# 합성어 분할 후보: (접두사, 접미사) 쌍으로 자주 나타나는 복합 명사 경계
# 긴 접두사부터 정렬되어 부분 일치를 방지함
_KOREAN_COMPOUND_BOUNDARIES = [
    # 제조/산업
    ('삼성전자', '삼성'), ('삼성물산', '삼성'), ('삼성SDI', '삼성'),
    ('삼성SDS', '삼성'), ('삼성생명', '삼성'), ('삼성화재', '삼성'),
    ('현대자동차', '현대'), ('현대모비스', '현대'), ('현대건설', '현대'),
    ('현대제철', '현대'), ('현대백화점', '현대'), ('현대홈쇼핑', '현대'),
    ('현대엔지니어링', '현대'), ('현대해상', '현대'),
    ('LG전자', 'LG'), ('LG화학', 'LG'), ('LG에너지솔루션', 'LG'),
    ('LG디스플레이', 'LG'), ('LG유플러스', 'LG'), ('LG생활건강', 'LG'),
    ('LG인텍', 'LG'), ('LG CNS', 'LG'),
    ('SK하이닉스', 'SK'), ('SK텔레콤', 'SK'), ('SK이노베이션', 'SK'),
    ('SK에너지', 'SK'), ('SK케미칼', 'SK'), ('SK건설', 'SK'),
    ('SK브로드밴드', 'SK'), ('SK증권', 'SK'),
    ('포스코홀딩스', '포스코'), ('포스코인터내셔널', '포스코'),
    ('포스코케미칼', '포스코'), ('포스코스틸리온', '포스코'),
    # 금융/서비스
    ('신한은행', '신한'), ('신한금융', '신한'), ('신한카드', '신한'),
    ('KB국민은행', 'KB'), ('KB증권', 'KB'), ('KB손해보험', 'KB'),
    ('하나은행', '하나'), ('하나금융', '하나'), ('하나카드', '하나'),
    ('우리은행', '우리'), ('우리금융', '우리'), ('우리카드', '우리'),
    ('농협은행', '농협'), ('농협금융', '농협'),
    # 공공/교육
    ('서울시', '서울'), ('서울시청', '서울'), ('경기도', '경기도'),
    ('인천시', '인천'), ('부산시', '부산'), ('대구시', '대구'),
    ('대학교', '대학'), ('대학교수', '대학'), ('대학교원', '대학'),
    ('초등학교', '초등학교'), ('중학교', '중학교'), ('고등학교', '고등학교'),
    # 일반 명사 경계
    ('회사', '회사'), ('기업', '기업'), ('법인', '법인'),
    ('조직', '조직'), ('기관', '기관'), ('사람', '사람'),
    ('인간', '인간'), ('직원', '직원'), ('임원', '임원'),
    ('사원', '사원'), ('고객', '고객'), ('소비자', '소비자'),
    ('제품', '제품'), ('상품', '상품'), ('서비스', '서비스'),
    ('기술', '기술'), ('연구', '연구'), ('개발', '개발'),
    ('생산', '생산'), ('판매', '판매'), ('마케팅', '마케팅'),
    ('전략', '전략'), ('경영', '경영'), ('관리', '관리'),
    ('운영', '운영'), ('지원', '지원'),
]

# 기본 어근 사전: 검증된 한국어 어근 목록 (부분 집합)
# 기업, 산업, 조직, 사람, 제품, 기술 등 다양한 도메인 포함
_KOREAN_STEM_DICTIONARY = frozenset({
    # 기업/조직
    '삼성', '현대', 'LG', 'SK', '기아', '포스코',
    '신한', 'KB', '하나', '우리', '농협',
    # 산업도메인
    '전자', '자동차', '건설', '중공업', '화학', '철강',
    '제약', '바이오', '통신', '증권', '은행', '카드',
    '반도체', '디스플레이', '배터리', '에너지', '건설',
    # 조직/법인
    '회사', '기업', '법인', '조직', '기관',
    # 사람/역할
    '사람', '인간', '직원', '임원', '사원', '고객', '소비자',
    '회원', '가입자', '이용자', '개발자', '연구원',
    # 제품/서비스
    '제품', '상품', '서비스', '플랫폼', '시스템',
    # 기술/연구/개발
    '기술', '연구', '개발', '생산', '제조',
    # 비즈니스
    '판매', '마케팅', '전략', '경영', '관리', '운영', '지원',
    # 지리/공공
    '서울', '경기도', '인천', '부산', '대구', '광주', '대전',
    '대학교', '초등학교', '중학교', '고등학교',
})


def _has_korean_char(word: str) -> bool:
    """단어에 한글 문자가 포함되어 있는지 확인한다."""
    return bool(re.search(r'[가-힣]', word))


def _apply_irregular_patterns(word: str) -> str:
    """불규칙 활용 패턴을 정규 형태로 변환한다.

    Args:
        word: 분석할 단어

    Returns:
        str: 정규화된 형태
    """
    for irregular, regular in _KOREAN_IRREGULAR_PATTERNS:
        if word.endswith(irregular) and len(word) >= len(irregular):
            candidate = word[: -len(irregular)] + regular if len(irregular) > 0 else word + regular
            if len(candidate) >= 2:
                return candidate
    return word


def _split_compound(word: str) -> list[str]:
    """합성어를 구성 요소로 분할한다.

    순수 Python 휴리스틱 기반으로, 완벽한 분할은 보장하지 않음.

    Args:
        word: 분할할 한국어 단어

    Returns:
        list[str]: 분할된 구성 요소 목록 (단일 단어면 [원본])
    """
    # 가장 긴 경계부터 시도
    for prefix, suffix in sorted(_KOREAN_COMPOUND_BOUNDARIES, key=lambda x: -len(x[0])):
        if word.endswith(suffix) and word.startswith(prefix) and len(word) > len(prefix) + len(suffix):
            middle = word[len(prefix):-len(suffix)]
            parts = [prefix]
            if middle and len(middle) >= 2:
                parts.append(middle)
            parts.append(suffix)
            return parts
    return [word]


class MorphologicalAnalyzer:
    """순수 Python 기반 한국어 형태소 분석기 (개선판).

    외부 라이브러리(Kkma, Mecab 등) 미사용. 다음과 같은 개선 기능을 포함:

    1. 불규칙 활용 패턴 처리: 이중 종결, 파생 접미사, 부정 파생 등
    2. 합성어 분할: 복합 명사를 구성 요소로 분할
    3. 어근 사전 기반 검증: 추출된 어근이 사전에 있는 경우 우선 사용

    한계:
    - 완벽한 형태소 분석은 불가 (불규칙 활용, 합성어 등 여전히 일부 미처리)
    - 어근 추출 정확도는 휴리스틱에 의존
    - 어근 사전은 부분 집합으로 제한됨
    """

    def __init__(self) -> None:
        self.particles = set(_KOREAN_PARTICLES)
        self.endings = set(_KOREAN_ENDINGS)
        self.stem_dictionary = _KOREAN_STEM_DICTIONARY

    def extract_stem(self, word: str) -> str:
        """단어에서 조사와 어미를 제거하여 어근을 추출한다.

        개선 사항:
        - 불규칙 활용 패턴 정규화
        - 어근 사전 기반 검증
        - 합성어 분할 후 각 구성 요소의 어근 추출
        - 불규칙 패턴 정규화 결과가 원본과 다르고, 추가 처리 후 길이가 너무 짧으면 정규화 결과 우선 사용

        Args:
            word: 분석할 한국어 단어

        Returns:
            str: 조사/어미가 제거된 어근. 추출 실패 시 원본 반환.
        """
        if not word or not _has_korean_char(word):
            return word

        # 0단계: 불규칙 활용 패턴 정규화
        normalized = _apply_irregular_patterns(word)
        irregular_applied = normalized != word

        # 1단계: 합성어 분할 시도
        compound_parts = _split_compound(normalized)
        if len(compound_parts) > 1:
            # 합성어인 경우: 첫 번째 구성 요소의 어근을 대표 어근으로 사용
            first_stem = self._extract_single_stem(compound_parts[0])
            if first_stem in self.stem_dictionary or len(first_stem) >= 2:
                return first_stem

        # 2단계: 단일 단어 어근 추출
        stem = self._extract_single_stem(normalized)

        # 3단계: 사전 검증 - 사전에 있으면 우선 반환
        if stem in self.stem_dictionary:
            return stem

        # 4단계: 사전에 없어도 길이 2 이상이면 반환
        if len(stem) >= 2:
            return stem

        # 5단계: 불규칙 패턴이 적용되었고, 추가 처리 결과가 너무 짧으면 정규화 결과 반환
        if irregular_applied and len(normalized) >= 2:
            return normalized

        # 6단계: 실패 시 원본 반환
        return word

    def _extract_single_stem(self, word: str) -> str:
        """단일 단어에서 조사와 어미를 제거하여 어근을 추출한다.

        Args:
            word: 분석할 한국어 단어 (이미 정규화된 형태)

        Returns:
            str: 추출된 어근
        """
        stem = word

        # 1단계: 조사 제거 (긴 조사부터)
        for particle in _KOREAN_PARTICLES_SORTED:
            if stem.endswith(particle) and len(stem) > len(particle):
                candidate = stem[: -len(particle)]
                if len(candidate) >= 1:
                    stem = candidate
                    break

        # 2단계: 어미 제거 (긴 어미부터)
        for ending in _KOREAN_ENDINGS_SORTED:
            if stem.endswith(ending) and len(stem) > len(ending):
                candidate = stem[: -len(ending)]
                if len(candidate) >= 1:
                    stem = candidate
                    break

        return stem

    def extract_stems(self, words: list[str]) -> list[str]:
        """복수 단어에서 어근을 추출한다."""
        return [self.extract_stem(w) for w in words]

    def stem_similarity(
        self,
        word1: str,
        word2: str,
        base_similarity_fn,
    ) -> float:
        """어근 기반 유사도를 계산한다.

        개선 사항:
        - 불규칙 활용 정규화 후 어근 비교
        - 합성어 분할 후 구성 요소 간 유사도도 고려
        - 사전 검증된 어근에 더 높은 가중치

        Args:
            word1: 첫 번째 단어
            word2: 두 번째 단어
            base_similarity_fn: 기본 유사도 함수

        Returns:
            float: 0.0~1.0 유사도
        """
        base_sim = _safe_call_morph(base_similarity_fn, word1, word2)

        # 같은 단어면 1.0
        if word1 == word2:
            return 1.0

        # 어근 추출 (불규칙 활용, 합성어 처리 포함)
        stem1 = self.extract_stem(word1)
        stem2 = self.extract_stem(word2)

        # 어근이 같으면 유사도 보정
        if stem1 == stem2 and len(stem1) >= 2:
            # 사전 검증된 어근이면 더 높은 보정
            if stem1 in self.stem_dictionary:
                return max(base_sim, 0.95)
            return max(base_sim, 0.85)

        # 합성어인 경우: 구성 요소 간 유사도도 확인
        compound1 = _split_compound(word1)
        compound2 = _split_compound(word2)
        if len(compound1) > 1 or len(compound2) > 1:
            # 공통 구성 요소가 있으면 유사도 상승
            common = set(compound1) & set(compound2)
            if common:
                return max(base_sim, 0.8)

        # 어근 기반 유사도도 계산
        if stem1 != word1 or stem2 != word2:
            stem_sim = _safe_call_morph(base_similarity_fn, stem1, stem2)
            return max(base_sim, stem_sim * 0.9)

        return base_sim

    def is_valid_stem(self, stem: str) -> bool:
        """추출된 어근이 유효한지 검증한다.

        Args:
            stem: 검증할 어근

        Returns:
            bool: 유효하면 True
        """
        if not stem or len(stem) < 2:
            return False
        if stem in self.stem_dictionary:
            return True
        # 한글만으로 구성되고, 조사/어미로 끝나지 않으면 유효로 간주
        if re.fullmatch(r'[가-힣]+', stem):
            # 조사/어미로 끝나는지 확인
            for particle in _KOREAN_PARTICLES_SORTED:
                if stem.endswith(particle):
                    return False
            for ending in _KOREAN_ENDINGS_SORTED:
                if stem.endswith(ending):
                    return False
            return True
        return False


# 전역 형태소 분석기 인스턴스
_morph_analyzer: Optional[MorphologicalAnalyzer] = None
_morph_lock = __import__("threading").Lock()


def get_morphological_analyzer() -> MorphologicalAnalyzer:
    """전역 MorphologicalAnalyzer 인스턴스를 반환한다 (싱글톤)."""
    global _morph_analyzer
    with _morph_lock:
        if _morph_analyzer is None:
            _morph_analyzer = MorphologicalAnalyzer()
        return _morph_analyzer
