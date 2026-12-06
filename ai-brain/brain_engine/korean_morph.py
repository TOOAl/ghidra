#!/usr/bin/env python3
"""연구용 한국어 형태소 분석기 (외부 라이브러리 미사용).

언어 전체 맥락 이해를 위해 한국어 문장에서 행위자, 술어, 시간, 조건,
조사, 어미, 동사 어간 등을 분리해 반환한다.

이 모듈은 연구용 휴리스틱 형태소 분석기이며, 외부 모델이나
학습 데이터를 사용하지 않는다. 정확도는 제한적이며,
독립 한국어 검토자의 검증이 반드시 필요하다.

구현 원리:
- 한글 음절을 초성·중성·종성으로 분해해 어미·조사 경계를 휴리스틱으로 탐지
- 고정 어미/조사 사전 기반 분할 (완전하지 않음, 오차 존재)
- 문장 끝 어미 우선 매칭, 중첩 어미(예: '고 있다', '았습니다') 처리 시도
- 실제 언어학적 형태소 분석(Kkma, Komoran, Mecaban 등)과는 다름
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Optional


# ---- 한글 자모 테이블 ------------------------------------------------------

_CHO = (
    'ㄱ','ㄲ','ㄴ','ㄷ','ㄸ','ㄹ','ㅁ','ㅂ','ㅃ','ㅅ','ㅆ','ㅇ','ㅈ','ㅉ','ㅊ','ㅋ','ㅌ','ㅍ','ㅎ',
)
_JUNG = (
    'ㅏ','ㅐ','ㅑ','ㅒ','ㅓ','ㅔ','ㅕ','ㅖ','ㅗ','ㅘ','ㅙ','ㅚ','ㅛ','ㅜ','ㅝ','ㅞ','ㅟ','ㅠ','ㅡ','ㅢ','ㅣ',
)
_JONG = (
    '', 'ㄱ','ㄲ','ㄳ','ㄴ','ㄵ','ㄶ','ㄷ','ㄹ','ㄺ','ㄻ','ㄼ','ㄽ','ㄾ','ㄿ','ㅀ','ㅁ','ㅂ','ㅄ','ㅅ','ㅆ','ㅇ',
    'ㅈ','ㅊ','ㅋ','ㅌ','ㅍ','ㅎ',
)


def decompose_char(ch: str) -> tuple[str, str, str]:
    """한글 음절을 (초성, 중성, 종성) 튜플로 분해. 한글이 아니면 ('', '', ch)."""
    code = ord(ch)
    if 0xAC00 <= code <= 0xD7A3:
        rel = code - 0xAC00
        jong_idx = rel % 28
        jung_idx = (rel // 28) % 21
        cho_idx = rel // (28 * 21)
        return (_CHO[cho_idx], _JUNG[jung_idx], _JONG[jong_idx])
    return ('', '', ch)


def compose_char(cho: str, jung: str, jong: str) -> str:
    """(초성, 중성, 종성)을 한글 음절로 조합. 실패하면 빈 문자열."""
    try:
        cho_idx = _CHO.index(cho)
        jung_idx = _JUNG.index(jung)
        jong_idx = _JONG.index(jong)
    except ValueError:
        return ''
    code = 0xAC00 + (cho_idx * 21 + jung_idx) * 28 + jong_idx
    return chr(code)


def has_jong(ch: str) -> bool:
    """문자에 종성이 있으면 True."""
    _, _, jong = decompose_char(ch)
    return jong != ''


def ends_with_jong(text: str) -> bool:
    """문자열의 마지막 문자에 종성이 있으면 True."""
    if not text:
        return False
    return has_jong(text[-1])


# ---- 조사 사전 (단일 조사 + 복합 조사, 길이 긴 순 정렬 필요) --------------

PARTICLES = sorted({
    # 주격
    '가', '이', '께서',
    # 보조격
    '는', '은',
    # 목적격
    '을', '를',
    # 처소격
    '에', '에서',
    # 향격
    '에게', '한테',
    # 수단·동반
    '와', '과', '로', '으로', '로서', '까지', '부터',
    # 강조·제한
    '만', '도', '나', '든지', '조차', '마저', '밖에',
    # 복합 조사 (길이 긴 순)
    '이여', '이여서', '이거', '이것',
}, key=len, reverse=True)


# ---- 어미 사전 (문장 끝 동사/형용사 어미, 길이 긴 순) ----------------------
# v4.5.3: 한국어 어미 변형 확장 - '했지만', '했어요', '했습니다' 등 다양한 형태 감지
PREDICATE_ENDINGS = sorted({
    # 종결 어미 (문장 끝)
    '습니다', '았습니다', '였습니다', '였어요', '했어요',
    '합니다', '입니다', '였습니다', '었습니다',
    '나요', '습니까', '습니까',
    '죠', '자', '라고', '라며',
    '다', '요', '네요', '군요',
    'ㅂ니다', '습니다', '었요', '었어요',
    '겠다', '겠습니', '겠읍니다',
    '라다', '라며', '라고',
    # 연결 어미 (문장 중간에서 다른 절과 연결)
    '지만', '고', '면서', '으며', '으며서', '고서', '고 나면', '고 나서는',
    '거든', '어서', '아서', '여서', '게', '게 되', '게 되면',
    # 변형 어미 ( '했지만', '했어요', '했습니다' 등)
    '했지만', '했어요', '했습니다', '였어요', '았어요', '했어요',
    '했지만요', '했었', '했었', '했었다', '했었다고',
    '는다', '는다', 'ㄴ다', 'ㄴ다고',
    '네요', '군요', '죠', '자',
}, key=len, reverse=True)

# 부정 표식
NEGATION_MARKERS = ('안', '못', '지 않다', '않다', '아니', '하지 않다', '못하다', '없다')

# 계획·의도 표식
PLAN_MARKERS = ('할 것이다', '계획', '예정', '미루다', '연기', '할까', '하려고', '할게', '할거')

# 보고·전달 표식
REPORT_MARKERS = ('라고 하다', '전하다', '보도', '발표', '말했다', '이라고')

# 소문·추정 표식
RUMOR_MARKERS = ('소문', '추정', '아마', '아마도', '아닐까', '일지도', '듯')

# 조건 표식
CONDITION_MARKERS = ('으면', '려면', '을 때', '를 때', '경우', '만약', '다면', '라면')


# ---- 동의어 그룹 (연구용 휴리스틱) ----------------------------------------

SYNONYM_GROUPS = (
    {'독서', '읽기', '책읽기'},
    {'운동', '체육', '운동수업', '체육수업'},
    {'계획', '일정', '안', '안건'},
    {'수정', '변경', '변경사항', '수정사항'},
    {'연기', '미루다', '연기하다', '순연'},
    {'시행', '시행하다', '시작', '진행'},
    {'모임', '행사', '활동'},
    {'일', '날짜', '날'},
    {'월요일', '월'},
)

# ---- Korean TimeBank 기반 한국어 시간 표현 사전 --------------------------
# Jeong et al. (2015) "Temporal Information Extraction from Korean Texts" 참조
# TIMEX3, EVENT 표현 등을 한국어 문맥에서 휴리스틱으로 탐지

ABSOLUTE_DATE_PATTERNS = (
    # 'X월 Y일' 형태
    r'\d{1,2}\s*월\s*\d{1,2}\s*일',
    # 'X월 Y일 Z요일' 형태
    r'\d{1,2}\s*월\s*\d{1,2}\s*일\s*[월화수목금토일]요일',
    # 'YYYY년 X월 Y일' 형태
    r'\d{4}\s*년\s*\d{1,2}\s*월\s*\d{1,2}\s*일',
    # 'X년 X월 Y일' 형태
    r'\d{1,2}\s*년\s*\d{1,2}\s*월\s*\d{1,2}\s*일',
    # 'X월 X주' 형태
    r'\d{1,2}\s*월\s*\d{1,2}\s*주',
)

RELATIVE_TIME_WORDS = (
    # 상대 날짜
    '내일', '모레', '어제', '그제', '오늘',
    '지난주', '이번주', '다음주', '저번주',
    '지난달', '이번달', '다음달', '저번달',
    '작년', '올해', '내년', '재작년',
    # 상대 시간
    '아침', '오전', '점심', '낮', '오후', '저녁', '밤',
    '새벽', '한밤중',
    # 요일 (완전한 요일명만)
    '월요일', '화요일', '수요일', '목요일', '금요일', '토요일', '일요일',
    # 주기
    '매일', '매주', '매달', '매년',
    '이번', '다음', '지난',
)

# 시간 단위
TIME_UNITS = ('시', '분', '초', '일', '주', '달', '월', '년', '연도')

# 기간 표현 (X일, X주, X개월 등)
# '\d+\s*월'은 절대 날짜 패턴('X월 Y일')의 일부이므로 별도 duration으로 매칭하지 않음
DURATION_PATTERNS = (
    r'\d+\s*일',
    r'\d+\s*주(일)?',
    r'\d+\s*개월',
    r'\d+\s*년',
    r'일주일', '이주일', '삼주일', '한달', '이달',
)


@dataclass
class TimeExpression:
    """시간 표현 정보."""
    surface: str
    expr_type: str  # 'absolute_date' | 'relative_time' | 'duration' | 'time_unit'
    normalized: Optional[tuple[int, int]] = None  # (월, 일) 또는 None
    start: int = 0
    end: int = 0
    confidence: str = 'low'


# ---- 데이터 클래스 ---------------------------------------------------------


@dataclass
class MorphemeToken:
    """형태소 토큰: 표층 형태, 어간/어미/조사 구분, 원형, 신뢰도."""
    surface: str
    morph_type: str  # 'noun' | 'verb' | 'adjective' | 'particle' | 'ending' | 'time' | 'unknown'
    lemma: str  # 원형 또는 자신
    start: int  # 원문 내 시작 인덱스
    end: int  # 원문 내 끝 인덱스 (exclusive)
    confidence: str = 'low'


@dataclass
class MorphResult:
    """형태소 분석 결과."""
    tokens: list[MorphemeToken] = field(default_factory=list)
    sentence: str = ''
    actor_candidates: list[str] = field(default_factory=list)
    predicate_candidates: list[str] = field(default_factory=list)
    time_expressions: list[TimeExpression] = field(default_factory=list)
    condition_expressions: list[str] = field(default_factory=list)
    negation: bool = False
    modality: str = 'unknown'  # assertion | plan | report | rumor | unknown


class KoreanMorphAnalyzer:
    """한국어 문장을 형태소 수준으로 분해하는 연구용 분석기.

    외부 라이브러리 미사용. 조사·어미 사전 기반 휴리스틱이며,
    실제 형태소 분석기(Kkma, Komoran, Mecaban 등)와는 결과가 다를 수 있다.
    """

    def __init__(self) -> None:
        self._particle_set = set(PARTICLES)
        self._ending_set = set(PREDICATE_ENDINGS)

    # ---- 공용 진입점 -------------------------------------------------------

    def analyze(self, sentence: str) -> MorphResult:
        """문장을 형태소 토큰 리스트와 후보 속성으로 분석한다."""
        result = MorphResult(sentence=sentence)

        # 1. 조사 기반 행위자 후보 추출 (조사 앞의 명사구)
        result.actor_candidates = self._extract_actor_candidates(sentence)

        # 2. 술어 후보 추출 (문장 끝 어미 기반)
        result.predicate_candidates = self._extract_predicate_candidates(sentence)

        # 3. 시간 표현 추출 ('X월 Y일', 상대 시간어)
        result.time_expressions = self._extract_time_expressions(sentence)

        # 4. 조건 표현 추출
        result.condition_expressions = self._extract_condition_expressions(sentence)

        # 5. 부정·양태 분류
        result.negation, result.modality = self._classify_polarity_modality(sentence)

        # 6. 토큰화 (간단한 공백 + 조사 경계 기반)
        result.tokens = self._tokenize(sentence)

        return result

    # ---- 내부: 행위자 후보 -------------------------------------------------

    def _extract_actor_candidates(self, sentence: str) -> list[str]:
        """조사가 붙는 명사구를 행위자 후보로 추출.

        v4.5.7 Phase 3 개선:
        - 공백 포함 기관명 지원 ("서울 시청이" → "서울 시청")
        - 복수 행위자 지원 ("이철수와 김영희가" → ["이철수", "김영희"])
        - 소유격 조사('의') 처리: "A의 B"에서 B만 후보, A는 제외
        - 중복 제거 개선 (부분 문자열 중복 제거)
        - 최대 50자까지 허용하여 긴 고유명사/기관명 포착
        - 동사 어미·조사로만 구성되거나 시간 표현은 제외
        """
        candidates: list[str] = []
        seen: set[str] = set()

        # 동사 어미 패턴 (행위자가 아니므로 제외)
        verb_endings = ('다', '요', 'ㅂ니다', '습니다', '아', '어', '여', '였', '았', '었', '였습니다', '았습니다', '했어요', '았어요', '합니다', '입니다')

        # 조사 패턴 (단독으로 행위자가 될 수 없음)
        particles = ('가', '이', '는', '은', '을', '를', '에', '에서', '로', '으로', '와', '과', '의', '도', '만', '한테', '에게', '께')

        # 시간 표현 패턴 (행위자 false positive 방지)
        # 단위어(시, 분, 초, 월, 년, 일, 날, 연도)는 숫자와 함께 나타나는 경우만 매칭
        # 시간 표현 패턴 (행위자 false positive 방지)
        # 단위어(시, 분, 초, 월, 년, 일, 날, 연도)는 숫자와 함께 나타나는 경우만 매칭
        time_pattern = re.compile(
            r'\d{4}\s*년|\d{1,2}\s*월|\d{1,2}\s*일|'
            r'\d+\s*시|\d+\s*분|\d+\s*초|'
            r'어제|오늘|내일|모레|그제|글피|'
            r'이전|이후|\b전\b|\b후\b|\b앞\b|\b뒤\b|'
            r'며칠|몇일|몇주|몇달|몇년|'
            r'사흘|나흘|닷새|엿새|이레|보름|'
            r'첫|둘째|셋째|마지막|그때|이때|'
            r'오전|오후|아침|저녁|밤|낮|'
            r'\b(?:월|년|일|날|연도)\b'
        )

        def _strip_trailing_particles(noun_phrase: str) -> str:
            """명사구 끝의 조사를 제거하여 순수 명사만 반환."""
            result = noun_phrase.strip()
            # 반복하여 끝의 조사 제거
            changed = True
            while changed and len(result) > 1:
                changed = False
                for p in ('가', '이', '는', '은', '을', '를', '께서', '와', '과', '도', '만', '에', '에서'):
                    if result.endswith(p):
                        result = result[: -len(p)].strip()
                        changed = True
                        break
            return result

        def _is_valid_actor(actor: str) -> bool:
            """행위자 후보가 유효한지 확인."""
            if len(actor) < 2 or actor in seen:
                return False
            if actor.endswith(verb_endings):
                return False
            if actor in particles:
                return False
            if time_pattern.search(actor):
                return False
            # 시간 표현이 포함된 경우 제외 (예: "2020년에 이철수" → "이철수"로 분리되어야 함)
            for p in ('년 ', '월 ', '일 ', '시 ', '분 ', '초 ', '에 ', '에서 '):
                if p in actor:
                    return False
            return True

        def _add_actor(actor: str) -> None:
            """행위자 후보를 추가 (소유격 처리, 조사 제거, 유효성 검사).

            주격 조사(가/이/는/은/께서)와 동반격 조사(와/과/)로만 분리하여
            각 유효한 부분을 후보로 등록한다. 목적격(을/를)과 처소격(에/에서)
            조사는 분할 대상이 아니므로, 객체 명사가 행위자로 잘못 포함되는 것을 방지한다.
            예: "연구원이 프로젝트에 참여했다" → ["연구원"] (프로젝트는 객체이므로 제외)
            """
            actor = actor.strip()
            # 소유격 처리: "A의 B" 형태에서 A(소유자/행위자)를 취함
            # 예: "이철수의 책상" → "이철수" (책상은 소유의 대상이므로 행위자 아님)
            if '의' in actor:
                parts = actor.split('의')
                actor = parts[0].strip()

            # 시간 표현이 포함된 경우, 시간 표현 이후의 명사만 추출
            # 예: "2020년에 이철수가" → "이철수", "2020년 이철수가" → "이철수"
            import re as _re
            time_strip_match = _re.match(r'^(?:\d{4}\s*년\s*(?:월\s*\d{1,2}\s*일\s*)?|(?:\d{1,2}\s*월\s*\d{1,2}\s*일\s*)|(?:\d{1,2}\s*년\s*))[에에서]\s*(.+)$', actor)
            if time_strip_match:
                actor = time_strip_match.group(1).strip()
            else:
                # 간단한 패턴: "YYYY년" 또는 "X월" 등으로 시작하는 경우 제거
                simple_time_match = _re.match(r'^(?:\d{4}\s*년|\d{1,2}\s*월|\d{1,2}\s*일)[에에서]?\s*(.+)$', actor)
                if simple_time_match:
                    actor = simple_time_match.group(1).strip()

            # 주격 조사와 동반격 조사로만 분리 (목적격/처소격은 분할하지 않음)
            split_parts = [actor]
            for p in ('이 ', '가 ', '은 ', '는 ', '께서 ', '와 ', '과 ', ', ', '와', '과'):
                new_parts = []
                for part in split_parts:
                    new_parts.extend(part.split(p))
                split_parts = new_parts

            for part in split_parts:
                part_stripped = _strip_trailing_particles(part.strip())
                if not _is_valid_actor(part_stripped):
                    continue

                # 원본 part가 목적격(을/를)이나 처소격(에/에서)으로 끝나는 경우 제외
                # (예: "프로젝트에" → "에"로 끝나므로 객체이므로 행위자 아님)
                part_stripped_for_check = part.strip()
                for ending in ('을', '를', '에', '에서'):
                    if part_stripped_for_check.endswith(ending) and len(part_stripped_for_check) > len(ending):
                        # 조사를 제거한 후 남은 부분이 의미 있는 명사인지 확인
                        # 하지만 목적격/처소격 표시가 있으면 객체이므로 행위자 아님
                        break
                else:
                    # 목적격/처소격으로 끝나지 않음 → 유효한 행위자 후보
                    candidates.append(part_stripped)
                    seen.add(part_stripped)

        # 1. 주격 조사 (가/이/는/은/께서)로 끝나는 행위자 패턴
        # 공백 포함 명사구 지원: "서울 시청이" → "서울 시청"
        # "의"를 포함하지 않는 명사구만 캡처 (소유자 방지)
        for pat in (
            r'([가-힣A-Za-z0-9]+(?:\s[가-힣A-Za-z0-9]+)*)(?:가|이|는|은|께서)\s',
            r'([가-힣A-Za-z0-9]+(?:\s[가-힣A-Za-z0-9]+)*)(?:가|이|는|은|께서)$',
        ):
            for m in re.finditer(pat, sentence):
                _add_actor(m.group(1))

        # 2. "A와 B가", "A과 B는", "A, B가" 형태의 복수 행위자 추출
        for m in re.finditer(
            r'([가-힣A-Za-z0-9]+(?:\s[가-힣A-Za-z0-9]+)*)\s*(?:와|과|,)\s*([가-힣A-Za-z0-9]+(?:\s[가-힣A-Za-z0-9]+)*)(?:가|이|는|은|께서)\s',
            sentence,
        ):
            _add_actor(m.group(1))
            _add_actor(m.group(2))

        # 3. "A와 B가" 형태 (문장 끝)
        for m in re.finditer(
            r'([가-힣A-Za-z0-9]+(?:\s[가-힣A-Za-z0-9]+)*)\s*(?:와|과|,)\s*([가-힣A-Za-z0-9]+(?:\s[가-힣A-Za-z0-9]+)*)(?:가|이|는|은|께서)$',
            sentence,
        ):
            _add_actor(m.group(1))
            _add_actor(m.group(2))

        # 4. 소유격 조사('의')가 붙은 경우
        # "A의 B"에서 A(소유자/행위자)를 후보로 추출
        # 예: "이철수의 책상" → "이철수" (책상은 소유의 대상이므로 행위자 아님)
        for m in re.finditer(r'([가-힣A-Za-z0-9 ]{1,30})\s*(?:의)\s+[가-힣A-Za-z0-9]+(?=\s|$|[.,!?])', sentence):
            _add_actor(m.group(1))

        # 5. 부분 문자열 중복 제거 (예: "삼성전자"와 "삼성전자 연구소"가 있으면 긴 것만 유지)
        filtered: list[str] = []
        for cand in candidates:
            is_substring = any(cand != other and cand in other for other in candidates)
            if not is_substring:
                filtered.append(cand)

        return filtered

    # ---- 내부: 술어 후보 ---------------------------------------------------

    def _extract_predicate_candidates(self, sentence: str) -> list[str]:
        """문장 끝 어미를 포함한 동사/형용사 어구를 술어 후보로 추출.

        v4.5.7 Phase 3 개선:
        - 더 다양한 동사 어미 패턴 (시제, 부정, 추측, 명령)
        - 부정사('안', '못', '않') 처리
        - 시제 표현('었', '겠', '겠') 지원
        - 중복 제거 개선
        """
        candidates: list[str] = []
        seen: set[str] = set()

        # 부정사 패턴 (술어 앞에 붙면 부정 의미)
        negation_words = ('안', '못', '않', '아니', '없', '없는')

        # v4.5.6: 짧은 동사 어간+어미 패턴 우선 (최대 5자 어간 + 어미)
        # 문장 끝에서 매칭하여 문장 전체가 아닌 술어만 추출
        short_endings = (
            '다', '요', 'ㅂ니다', '습니다', '았습니다', '였습니다',
            '했어요', '았어요', '합니다', '입니다', '겠어요', ' 있겠어요',
            '였어요', '았어요', '합니다', '입니다', '했습', '었습',
            '는', '은', '을', '를', '고', '으며', '으면서', '는데', '지만',
            '려고', '려', '면', '면서', '든', '든지', '거나', '이나',
        )

        # 문장 끝 패턴 (어미 + 선택적 구두점)
        for ending in short_endings:
            # 동사 어간(1-6자) + 어미, 문장 끝
            m = re.search(r'([가-힣]{1,6}' + re.escape(ending) + r')\s*$', sentence)
            if m:
                pred = m.group(1).strip()
                if pred and pred not in seen and not pred in negation_words:
                    candidates.append(pred)
                    seen.add(pred)
                    break

        # 문장 끝 + 구두점 패턴
        if not candidates:
            for ending in short_endings:
                m = re.search(r'([가-힣]{1,6}' + re.escape(ending) + r')[.!?]', sentence)
                if m:
                    pred = m.group(1).strip()
                    if pred and pred not in seen and not pred in negation_words:
                        candidates.append(pred)
                        seen.add(pred)
                        break

        # 동사 어간 + 어미 (문장 중간, 구두점 또는 조사 다음)
        if not candidates:
            for ending in ('다', '요', 'ㅂ니다', '습니다', '였습니다', '았습니다', '했어요', '았어요'):
                for m in re.finditer(r'([가-힣]{1,6}' + re.escape(ending) + r')[.!?\s]', sentence):
                    pred = m.group(1).strip()
                    if pred and pred not in seen and not pred in negation_words:
                        candidates.append(pred)
                        seen.add(pred)

        # 부정사 처리: "안 하다", "못 가다" 형태에서 부정 포함 술어 추출
        for neg in negation_words:
            for m in re.finditer(r'(' + re.escape(neg) + r')\s+([가-힣]{1,6}(?:다|요|ㅂ니다|습니다))', sentence):
                pred = neg + ' ' + m.group(2).strip()
                if pred not in seen:
                    candidates.append(pred)
                    seen.add(pred)

        return candidates[:10]  # 최대 10개로 제한하여 중복 매칭 방지

    def _extract_time_expressions(self, sentence: str) -> list[TimeExpression]:
        """'X월 Y일' 절대 날짜와 상대 시간어('내일', '오늘' 등)를 추출.

        Korean TimeBank 기반 시간 표현 사전을 확장 적용.
        """
        found: list[TimeExpression] = []
        seen: set[str] = set()

        # 절대 날짜 패턴 매칭
        for pat in ABSOLUTE_DATE_PATTERNS:
            for m in re.finditer(pat, sentence):
                surface = m.group(0)
                if surface in seen:
                    continue
                seen.add(surface)
                # 'X월 Y일' 부분만 정규화
                date_m = re.search(r'(\d{1,2})\s*월\s*(\d{1,2})\s*일', surface)
                normalized = None
                if date_m:
                    normalized = (int(date_m.group(1)), int(date_m.group(2)))
                found.append(TimeExpression(
                    surface=surface,
                    expr_type='absolute_date',
                    normalized=normalized,
                    start=m.start(),
                    end=m.end(),
                    confidence='medium',
                ))

        # 상대 시간어 매칭 (중복 제거)
        for tw in RELATIVE_TIME_WORDS:
            if tw in sentence and tw not in seen:
                seen.add(tw)
                start = sentence.find(tw)
                found.append(TimeExpression(
                    surface=tw,
                    expr_type='relative_time',
                    normalized=None,
                    start=start,
                    end=start + len(tw),
                    confidence='low',
                ))

        # 기간 표현 매칭
        for pat in DURATION_PATTERNS:
            for m in re.finditer(pat, sentence):
                surface = m.group(0)
                if surface in seen:
                    continue
                seen.add(surface)
                found.append(TimeExpression(
                    surface=surface,
                    expr_type='duration',
                    normalized=None,
                    start=m.start(),
                    end=m.end(),
                    confidence='low',
                ))

        return found

    # ---- 내부: 조건 표현 ---------------------------------------------------

    def _extract_condition_expressions(self, sentence: str) -> list[str]:
        """조건 표현('으면', '려면', '을 때', '경우' 등)을 추출."""
        found: list[str] = []
        for cond in CONDITION_MARKERS:
            if cond in sentence and cond not in found:
                found.append(cond)
        return found

    # ---- 내부: 부정·양태 ---------------------------------------------------

    def _classify_polarity_modality(
        self, sentence: str
    ) -> tuple[bool, str]:
        """부정 여부와 양태(assertion|plan|report|rumor|unknown)를 반환."""
        negation = any(w in sentence for w in NEGATION_MARKERS)
        if any(w in sentence for w in REPORT_MARKERS):
            modality = 'report'
        elif any(w in sentence for w in RUMOR_MARKERS):
            modality = 'rumor'
        elif any(w in sentence for w in PLAN_MARKERS):
            modality = 'plan'
        else:
            modality = 'assertion'
        return negation, modality

    # ---- 내부: 토큰화 ------------------------------------------------------

    def _tokenize(self, sentence: str) -> list[MorphemeToken]:
        """간단한 토큰화: 공백 + 조사 경계 기반.

        연구용 휴리스틱이며, 실제 형태소 분석 결과와 다를 수 있다.
        """
        tokens: list[MorphemeToken] = []
        # 1차: 공백으로 분할
        words = sentence.split()
        pos = 0
        for word in words:
            start = sentence.find(word, pos)
            end = start + len(word)
            pos = end

            # 조사 분리 시도 (단어 끝이 조사인 경우)
            morph_type = 'unknown'
            lemma = word
            for particle in PARTICLES:
                if word.endswith(particle) and len(word) > len(particle):
                    morph_type = 'particle'
                    lemma = word[: -len(particle)]
                    break
            if morph_type == 'unknown':
                # 어미 확인
                for ending in PREDICATE_ENDINGS:
                    if word.endswith(ending) and len(word) > len(ending):
                        morph_type = 'ending'
                        lemma = word[: -len(ending)]
                        break
                if morph_type == 'unknown':
                    morph_type = 'noun'

            tokens.append(MorphemeToken(
                surface=word,
                morph_type=morph_type,
                lemma=lemma,
                start=start,
                end=end,
                confidence='low',
            ))
        return tokens

    # ---- 편의 메서드 -------------------------------------------------------

    def normalize_kw(self, kw: str) -> str:
        """동의어 그룹의 대표어로 정규화."""
        for group in SYNONYM_GROUPS:
            if kw in group:
                return sorted(group)[0]
        return kw


__all__ = [
    'KoreanMorphAnalyzer', 'MorphemeToken', 'MorphResult',
    'decompose_char', 'compose_char', 'has_jong', 'ends_with_jong',
    'PARTICLES', 'PREDICATE_ENDINGS', 'SYNONYM_GROUPS',
]
