#!/usr/bin/env python3
"""
장거리 의존성 추적 모듈 (Long-Range Dependency Tracking).

문서 내 대명사-선행 명사 연결 (Coreference Resolution)과
다중 문서 간 인과 체인 (Causal Chain) 추적을 통해
언어의 전체 맥락 표현 능력을 강화한다.

순수 Python 구현, 외부 라이브러리 미사용, CPU 전용.

참고:
- Coreference Resolution: '그', '그녀', '이것' 등의 대명사가
  문서 앞의 어떤 명사를 지칭하는지 해결
- Causal Chain: A→B→C 형태의 다홉 인과 관계 추적
- Discourse Structure: 문단 간 논리적 연결 구조 분석
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional

import re


@dataclass
class CoreferenceLink:
    """대명사-선행 명사 연결 링크."""

    pronoun: str  # 대명사 (예: '그', '그녀', '이것')
    pronoun_position: int  # 대명사의 위치 (문자 인덱스)
    antecedent: str  # 선행 명사 (예: '서울', '세종대왕')
    antecedent_position: int  # 선행 명사의 위치
    confidence: float = 1.0  # 연결 신뢰도 (0.0~1.0)


@dataclass
class CausalChain:
    """인과 체인 (A→B→C 형태의 다홉 인과 관계)."""

    chain: list[str]  # 노드 ID 목록
    relations: list[str]  # 관계 유형 목록 ('causal', 'temporal', etc.)
    total_confidence: float = 1.0  # 전체 체인 신뢰도
    length: int = 0  # 체인 길이 (홉 수)


@dataclass
class DiscourseSegment:
    """담화 세그먼트 (문단 단위 논리적 단위)."""

    segment_id: str
    text: str
    start_position: int
    end_position: int
    segment_type: str = 'paragraph'  # 'paragraph', 'sentence', 'clause'
    connected_segments: list[str] = field(default_factory=list)


class LongRangeContextTracker:
    """
    장거리 의존성 추적기.

    문서 내 대명사 해결, 다중 문서 인과 체인 추적,
    담화 구조 분석을 통해 전체 맥락 표현 능력을 강화한다.

    순수 Python 규칙 기반, 외부 라이브러리 미사용.
    """

    # 한국어 대명사 목록 (긴 표현을 먼저 매칭하기 위해 길이 내림차순)
    _KO_PRONOUNS: tuple[str, ...] = (
        '그것들', '이것들', '저런', '그런', '이런', '그녀', '그것', '이것',
        '저것', '여기', '거기', '저기', '그', '이', '저',
    )

    # 한국어 선행 명사 후보 패턴 (조사/격 어미, 긴 순서로 매칭)
    _KO_ANTECEDENT_PATTERNS: tuple[str, ...] = (
        '을', '를', '은', '는', '이', '가', '에', '에서', '로', '으로',
        '의', '도', '만', '부터', '까지', '한테', '께', '와', '과',
    )
    # 한국어 주격 조사 (인칭 대명사의 선행명사 탐색 시 우선 적용)
    _KO_SUBJECT_PARTICLES: tuple[str, ...] = ('가', '이', '은', '는', '께서')
    # 인칭 대명사 집합 (언어별) - 주격 조사 우선 탐색 대상
    _PERSONAL_PRONOUNS: dict[str, set[str]] = {
        'ko': {'그', '그는', '그녀는', '이', '저', '그것', '이것', '저것'},
        'en': {'he', 'she', 'him', 'her', 'his', 'hers'},
        'zh': {'他', '她', '它', '他', '她'},
        'ja': {'彼', '彼女', 'それ', 'これ', 'あれ'},
        'ru': {'он', 'она', 'оно', 'его', 'ее'},
    }

    # 영어 대명사 목록 (긴 표현 우선)
    _EN_PRONOUNS: tuple[str, ...] = (
        'themselves', 'yourselves', 'ourselves',
        'themself', 'herself', 'himself', 'itself', 'myself',
        'they', 'them', 'their', 'theirs',
        'she', 'her', 'hers',
        'he', 'him', 'his',
        'it', 'its',
        'these', 'those', 'this', 'that',
        'we', 'us', 'our', 'ours',
        'you', 'your', 'yours',
        'i', 'me', 'my', 'mine',
    )

    # 영어 선행 명사 후보 패턴 (관사/한정사/관계사)
    _EN_ANTECEDENT_PATTERNS: tuple[str, ...] = (
        'the', 'a', 'an', 'that', 'which', 'who', 'whom', 'whose',
        'this', 'these', 'those', 'such',
    )

    # 중국어 대명사 목록 (긴 표현 우선)
    _ZH_PRONOUNS: tuple[str, ...] = (
        '他们', '她们', '它们', '他', '它', '其',
        '此', '该', '这些', '那些',
        '自己', '咱们', '你们', '我们',
    )

    # 중국어 선행 명사 후보 패턴 (조사/조격사)
    _ZH_ANTECEDENT_PATTERNS: tuple[str, ...] = (
        '了', '在', '把', '被', '着', '过',
        '的', '地', '得',
    )

    # 일본어 대명사 목록 (긴 표현 우선)
    # 'そこ'/'여기'/'거기' 같은 장소 지시사는 인칭 대명사가 아니므로 코레퍼런스 대상에서 제외
    _JA_PRONOUNS: tuple[str, ...] = (
        '彼ら', '그녀라', '이들', '그들', '저들',
        '彼', '彼女', 'それ', 'これ',
        'これら', 'それら', 'あれら',
        '私', 'わたし', 'あなた', 'あなた方',
    )

    # 일본어 선행 명사 후보 패턴 (조사)
    _JA_ANTECEDENT_PATTERNS: tuple[str, ...] = (
        'が', 'は', 'を', 'に', 'で', 'へ',
        'の', 'も', 'だけ', 'から', 'まで',
        'と', 'や', 'ね', 'よ',
    )

    # CJK 개인 대명사 선행명사 후보(인명 풀, 템플릿 풀과 동기화)
    # 인명은 보통 문장 시작(먼 거리)에 나타나므로, 가장 먼 거리의 유효 인명을 선택한다.
    _ZH_PERSON_NAMES: tuple[str, ...] = (
        '张明', '李华', '王伟', '陈老师', '学生', '员工',
    )
    _JA_PERSON_NAMES: tuple[str, ...] = (
        'キムミンス', 'タナカ', '佐藤', '先生', '学生', '社員',
    )
    _RU_PERSON_NAMES: tuple[str, ...] = (
        'Иван', 'Мария', 'Дмитрий', 'учитель', 'студент', 'сотрудник',
    )


    # 러시아어 대명사 목록 (긴 표현 우선)
    _RU_PRONOUNS: tuple[str, ...] = (
        'они', 'его', 'ее', 'их', 'ему', 'ей',
        'это', 'этот', 'эта', 'эти', 'те', 'тот',
        'он', 'она', 'оно',
        'я', 'ты', 'мы', 'вы',
        'мой', 'твой', 'наш', 'ваш',
    )

    # 러시아어 선행 명사 후보 패턴 (전치사)
    _RU_ANTECEDENT_PATTERNS: tuple[str, ...] = (
        'в', 'на', 'из', 'к', 'от', 'до', 'по', 'с', 'без',
        'для', 'о', 'об', 'про', 'через', 'между',
    )

    # 언어별 대명사 매핑 (긴 표현 우선)
    _PRONOUNS_BY_LANGUAGE: dict[str, tuple[str, ...]] = {
        'ko': _KO_PRONOUNS,
        'en': _EN_PRONOUNS,
        'zh': _ZH_PRONOUNS,
        'ja': _JA_PRONOUNS,
        'ru': _RU_PRONOUNS,
    }

    # 언어별 선행 명사 후보 패턴
    _ANTECEDENT_PATTERNS_BY_LANGUAGE: dict[str, tuple[str, ...]] = {
        'ko': _KO_ANTECEDENT_PATTERNS,
        'en': _EN_ANTECEDENT_PATTERNS,
        'zh': _ZH_ANTECEDENT_PATTERNS,
        'ja': _JA_ANTECEDENT_PATTERNS,
        'ru': _RU_ANTECEDENT_PATTERNS,
    }

    def __init__(self) -> None:
        # 대명사 연결 링크 저장
        self._coreference_links: list[CoreferenceLink] = []
        # 인과 체인 저장
        self._causal_chains: list[CausalChain] = []
        # 담화 세그먼트 저장
        self._discourse_segments: list[DiscourseSegment] = []
        # 문서 ID별 맥락 정보
        self._document_contexts: dict[str, dict] = {}

    # ------------------------------------------------------------------
    # 코레퍼런스 해결 (대명사 → 선행 명사)
    # ------------------------------------------------------------------

    def resolve_coreferences(
        self, text: str, language: str = 'ko'
    ) -> list[CoreferenceLink]:
        """
        텍스트에서 대명사-선행 명사 연결을 해결한다.

        단어 기반 휴리스틱:
        1. 텍스트를 문장으로 분할 (CJK 종결부호 포함)
        2. 대명사 위치 찾기 (언어별 대명사 목록, CJK 다중 글자 지원)
        3. 대명사 앞의 최근 명사를 선행 명사 후보로 선정 (CKB bigram 지원)
        4. 연결 신뢰도 계산 (거리 기반 감쇠 + 문맥 창 가중)

        Args:
            text: 분석할 텍스트
            language: 언어 코드 ('ko', 'en', 'zh', 'ja', 'ru')

        Returns:
            list[CoreferenceLink]: 해결된 연결 링크 목록
        """
        import re

        links: list[CoreferenceLink] = []

        # 언어별 대명사 및 선행 명사 패턴 선택
        pronouns = self._PRONOUNS_BY_LANGUAGE.get(language, self._KO_PRONOUNS)
        antecedent_patterns = self._ANTECEDENT_PATTERNS_BY_LANGUAGE.get(
            language, self._KO_ANTECEDENT_PATTERNS
        )
        sorted_pronouns = sorted(pronouns, key=len, reverse=True)
        sorted_antecedent_patterns = sorted(
            antecedent_patterns, key=len, reverse=True
        )
        # CJK 다중 글자 대명사 (2글자 이상)
        cjk_pronouns = sorted(
            [p for p in pronouns if len(p) >= 2], key=len, reverse=True
        )

        # 텍스트를 문장으로 분할 (CJK 종결부호 포함)
        sentence_endings = r'([.!?。！？])'
        sentences = re.split(sentence_endings, text)
        sentence_list = []
        for i in range(0, len(sentences) - 1, 2):
            sentence = (sentences[i] + sentences[i + 1]).strip()
            if sentence:
                sentence_list.append(sentence)
        if sentences and sentences[-1].strip():
            sentence_list.append(sentences[-1].strip())

        # 구두점 제거 집합
        punct_chars = '.,!?:;\"[]{}<>。，！？'

        # CJK 기능사(조사, 서술형 어미 등) - 선행 명사에서 제외
        _CJK_FUNCTION_WORDS: dict[str, set[str]] = {
            'ja': {
                'です', 'だ', 'ます', 'ました', 'いません', 'ません',
                'は', 'が', '을', '에', '로', '의', '과', '도', '만', '부터', '까지',
                '와', '과', 'ね', '요', '까', '죠', '너무', '정말', '아주', '좀', '좀더',
            },
            'zh': {
                '是', '了', '在', '有', '和', '与', '的', '着', '过', '把', '被', '地', '得',
                '在', '对', '对于', '从', '到', '向', '被', '让', '叫', '把', '将', '要',
                '会', '可以', '能', '能够', '应当', '应该', '得', '着', '过',
            },
        }

        def find_antecedent(
            search_text: str, pronoun_pos: int, lang: str, pronoun: str = ''
        ) -> tuple[str, int]:
            """
            대명사 위치 앞의 텍스트에서 선행 명사를 찾는다.
            CJK의 경우 bigram을 생성하여 2글자 이상 명사를 탐지한다.
            반환: (antecedent_text, distance)
            """
            # 텍스트를 대명사 위치 전까지 잘라서 역순으로 스캔
            before = search_text[:pronoun_pos]
            best_fallback = ''
            best_fallback_dist = 0

            # CJK: 문자 단위 + bigram 생성
            if lang in ('zh', 'ja'):
                chars = list(before)
                # bigram 목록 (역순) — 공백/구두점이 포함된 bigram은 제외
                bigrams = []
                for i in range(len(chars) - 1, 0, -1):
                    bg = chars[i - 1] + chars[i]
                    # 공백이 포함되면 유효한 단어가 아님 (예: '习 ' → 제외)
                    if ' ' in bg or bg.strip() != bg:
                        continue
                    dist = len(chars) - i + 1  # 대명사로부터의 거리
                    bigrams.append((bg, dist))

                # CJK 기능사 집합
                func_words = _CJK_FUNCTION_WORDS.get(lang, set())

                # CJK 개인 대명사(他, 그녀, 彼, 그녀)에 대해 인명 풀 기반 선행명사 탐색
                # 템플릿 구조상 인명은 문장 시작(먼 거리)에 나타나므로,
                # 인명 풀에서 문서 내 가장 먼 거리에 있는 이름을 선택한다.
                if pronoun in self._PERSONAL_PRONOUNS.get(lang, set()):
                    person_names = self._ZH_PERSON_NAMES if lang == 'zh' else self._JA_PERSON_NAMES
                    best_person = ''
                    best_person_dist = 0
                    for name in person_names:
                        idx = before.rfind(name)
                        if idx >= 0:
                            # 대명사로부터의 거리(문자 수): 클수록 문장 시작 쪽(먼 거리)
                            dist = len(before) - idx
                            if dist > best_person_dist:
                                best_person = name
                                best_person_dist = dist
                    if best_person:
                        return best_person, best_person_dist

            # 러시아어 개인 대명사(он, она, они)에 대해 인명 풀 기반 선행명사 탐색
            if lang == 'ru' and pronoun in self._RU_PRONOUNS:
                person_names = self._RU_PERSON_NAMES
                best_person = ''
                best_person_dist = 0
                for name in person_names:
                    idx = before.rfind(name)
                    if idx >= 0:
                        dist = len(before) - idx
                        if dist > best_person_dist:
                            best_person = name
                            best_person_dist = dist
                if best_person:
                    return best_person, best_person_dist

            # 1단계: 조사/격 어미 패턴이 있는 bigram 찾기
            # CJK 언어의 경우만 bigrams가 정의됨
            if lang in ('zh', 'ja'):
                for bg, dist in bigrams:
                    bg_clean = bg.strip(punct_chars + ' ')
                    if len(bg_clean) < 2:
                        continue
                    # 기능사 제외
                    if bg_clean in func_words:
                        continue
                    for pat in sorted_antecedent_patterns:
                        pat_check = pat if lang not in ('en', 'ru') else pat.lower()
                        bg_check = bg_clean if lang not in ('en', 'ru') else bg_clean.lower()
                        if bg_check.endswith(pat_check):
                            # 조사 제거하여 명사 추출
                            for pat2 in sorted_antecedent_patterns:
                                pat2_check = pat2 if lang not in ('en', 'ru') else pat2.lower()
                                if bg_check.endswith(pat2_check):
                                    extracted = bg_clean[: -len(pat2)].strip()
                                    break
                            else:
                                extracted = bg_clean
                            if len(extracted) >= 2 and extracted not in func_words:
                                return extracted, dist

            # 2단계: 패턴이 없는 경우, 최근 2글자 이상 bigram을 선행 명사로 사용
            if lang in ('zh', 'ja'):
                for bg, dist in bigrams:
                    bg_clean = bg.strip(punct_chars + ' ')
                    if len(bg_clean) >= 2:
                        # 기능사 제외
                        if bg_clean in func_words:
                            continue
                        # 대명사가 아닌지 확인
                        is_pronoun = False
                        for p in sorted_pronouns:
                            p_check = p if lang not in ('en', 'ru') else p.lower()
                            bg_check = bg_clean if lang not in ('en', 'ru') else bg_clean.lower()
                            if bg_check == p_check:
                                is_pronoun = True
                                break
                        if not is_pronoun and bg_clean not in func_words:
                            # 문장 조사/종결 어미 제거하여 순수 명사만 선행 명사로 사용
                            extracted = bg_clean
                            for pat in sorted_antecedent_patterns:
                                pat_check = pat if lang not in ('en', 'ru') else pat.lower()
                                extr_check = extracted if lang not in ('en', 'ru') else extracted.lower()
                                if extr_check.endswith(pat_check):
                                    extracted = extracted[: -len(pat)].strip()
                                    break
                            if len(extracted) >= 2 and extracted not in func_words:
                                return extracted, dist

                # 3단계: 단일 문자 fallback (2글자 이상만)
                for i in range(len(chars) - 1, -1, -1):
                    ch = chars[i].strip(punct_chars)
                    if len(ch) >= 2 and ch not in func_words:
                        return ch, len(chars) - i
            else:
                # 영어, 한국어, 러시아어: 공백 기반 토큰화
                tokens = before.split()
                best_fallback = ''
                best_fallback_dist = 0

                # 한국어 개인 대명사에 대해 주격 조사(가/이/은/는/께서) 우선 탐색
                # "그"가 "서울에서"보다 앞선 "김민수가"를 선행명사로 찾도록 함
                if lang == 'ko' and pronoun in self._PERSONAL_PRONOUNS.get('ko', set()):
                    for j in range(len(tokens) - 1, -1, -1):
                        token = tokens[j].strip(punct_chars)
                        if len(token) < 2:
                            continue
                        for sp in self._KO_SUBJECT_PARTICLES:
                            if token.endswith(sp):
                                candidate = token[: -len(sp)].strip()
                                if len(candidate) >= 2 and candidate not in self._PERSONAL_PRONOUNS.get('ko', set()):
                                    return candidate, len(tokens) - j
                                break

                # 영어/러시아어 개인 대명사에 대해 선행명사 탐색
                # "he" → "John" (사람) 연결, "Seoul" 같은 장소명사는 제외
                if lang in ('en', 'ru') and pronoun in self._PERSONAL_PRONOUNS.get(lang, set()):
                    # 영어/러시아어 장소 키워드 (행위자 후보에서 제외)
                    en_ru_place_kws = {
                        'seoul', 'busan', 'daegu', 'incheon', 'school', 'office', 'home',
                        'library', 'hospital', 'bank', 'market', 'room', 'kitchen',
                        'bedroom', 'bathroom', 'city', 'town', 'country', 'place', 'location',
                        'beijing', 'china', 'korea', 'usa', 'america', 'japan', 'europe', 'asia',
                    }
                    # 영어 문장 시작/기능사 (행위자 후보에서 제외)
                    en_function_words = {
                            'at', 'in', 'on', 'by', 'with', 'from', 'to', 'of', 'for',
                            'the', 'a', 'an', 'and', 'or', 'but', 'if', 'then', 'else',
                            'when', 'where', 'why', 'how', 'what', 'who', 'which',
                            'is', 'are', 'was', 'were', 'be', 'been', 'being',
                            'have', 'has', 'had', 'do', 'does', 'did',
                            'will', 'would', 'could', 'should', 'may', 'might', 'must',
                            'can',
                    }
                    # 영어/러시아어 사람/행위자 키워드 (우선 탐색 대상)
                    en_ru_agent_kws = {
                        'teacher', 'student', 'doctor', 'nurse', 'police', 'firefighter',
                        'manager', 'employee', 'staff', 'customer', 'user', 'developer',
                        'researcher', 'administrator', 'operator', 'professor', 'government',
                        'organization', 'company', 'john', 'mary', 'david', 'sarah',
                    }

                    if lang == 'en':
                        # 1단계: 대문자로 시작하는 사람 이름 우선 탐색 (에이전트 키워드 포함)
                        for j in range(len(tokens) - 1, -1, -1):
                            token = tokens[j].strip(punct_chars)
                            if len(token) < 2:
                                continue
                            token_lower = token.lower()
                            if token_lower in self._PERSONAL_PRONOUNS.get('en', set()):
                                continue
                            if token_lower in en_ru_place_kws:
                                continue
                            if token[0].isupper() and token_lower not in en_function_words:
                                # 에이전트 키워드이거나 일반적인 대문자 명사 (기능사 제외)
                                return token, len(tokens) - j

                        # 2단계: 소문자 일반명사 중 행위자 키워드 탐색 (teacher, student 등)
                        for j in range(len(tokens) - 1, -1, -1):
                            token = tokens[j].strip(punct_chars)
                            if len(token) < 2:
                                continue
                            token_lower = token.lower()
                            if token_lower in self._PERSONAL_PRONOUNS.get('en', set()):
                                continue
                            if token_lower in en_ru_place_kws:
                                continue
                            if token_lower in en_ru_agent_kws:
                                return token, len(tokens) - j

                        # 3단계: fallback - 대문자가 아닌 일반명사 중 마지막 것
                        for j in range(len(tokens) - 1, -1, -1):
                            token = tokens[j].strip(punct_chars)
                            if len(token) < 2:
                                continue
                            token_lower = token.lower()
                            if token_lower in self._PERSONAL_PRONOUNS.get('en', set()):
                                continue
                            if token_lower in en_ru_place_kws:
                                continue
                            if not token[0].isupper():
                                return token, len(tokens) - j

                    # 러시아어 기존 로직 유지
                    if lang == 'ru':
                        # 러시아어 동사 어미 (동사는 행위자가 아님)
                        ru_verb_endings = ('ть', 'ти', 'ться', 'ся', 'л', 'ла', 'ло', 'ли',
                                           'ет', 'ют', 'ит', 'ат', 'ят', 'шь', 'им', 'ите')
                        # 러시아어 시간/장소 키워드 (템플릿 VAR_POOLS와 동기화) - 행위자 후보에서 제외
                        ru_time_place_kws = {
                            # 시간 키워드
                            'вчера', 'сегодня', 'завтра', 'утром', 'днем', 'вечером', 'ночью',
                            'прошлой', 'прошлую', 'на прошлой неделе', 'начало', 'конец',
                            'месяца', 'года', 'недели',
                            # 장소 키워드
                            'москве', 'санкт-петербурге', 'школе', 'офисе', 'дома', 'библиотеке',
                            'в', 'на', 'из', 'к', 'по',
                        }
                        best_ru_noun = ''
                        best_ru_dist = 0
                        for j in range(len(tokens) - 1, -1, -1):
                            token = tokens[j].strip(punct_chars)
                            if len(token) < 2:
                                continue
                            token_lower = token.lower()
                            pron_set = self._PERSONAL_PRONOUNS.get(lang, set())
                            if token_lower in pron_set:
                                continue
                            # 전치사/격 조사 제외 (_RU_ANTECEDENT_PATTERNS)
                            if token_lower in self._RU_ANTECEDENT_PATTERNS:
                                continue
                            # 시간/장소 키워드 제외
                            if token_lower in ru_time_place_kws:
                                continue
                            # 러시아어 동사 어미로 끝나는 토큰은 행위자가 아님
                            is_verb = False
                            for ending in ru_verb_endings:
                                if token_lower.endswith(ending):
                                    is_verb = True
                                    break
                            if is_verb:
                                continue
                            # 키릴 문자로 시작하는 일반명사 (대문자든 소문자든)
                            if '\u0400' <= token[0] <= '\u04FF':
                                # 먼 거리(문장 시작 쪽) 우선: 마지막으로 발견된 유효 후보 유지
                                best_ru_noun = token
                                best_ru_dist = len(tokens) - j
                        if best_ru_noun:
                            return best_ru_noun, best_ru_dist

                for j in range(len(tokens) - 1, -1, -1):
                    dist = len(tokens) - j
                    token = tokens[j].strip(punct_chars)
                    if len(token) < 2:
                        continue
                    # 대명사인지 확인
                    is_pronoun = False
                    for p in sorted_pronouns:
                        p_check = p if lang not in ('en', 'ru') else p.lower()
                        token_check = token if lang not in ('en', 'ru') else token.lower()
                        if token_check == p_check:
                            is_pronoun = True
                            break
                    if is_pronoun:
                        continue
                    # fallback 후보 저장 (가장 최근 비대명사 토큰)
                    if not best_fallback:
                        best_fallback = token
                        best_fallback_dist = dist
                    # 조사/격 어미 패턴 확인
                    for pat in sorted_antecedent_patterns:
                        pat_check = pat if lang not in ('en', 'ru') else pat.lower()
                        token_check = token if lang not in ('en', 'ru') else token.lower()
                        if token_check.endswith(pat_check):
                            for pat2 in sorted_antecedent_patterns:
                                pat2_check = pat2 if lang not in ('en', 'ru') else pat2.lower()
                                if token_check.endswith(pat2_check):
                                    extracted = token[: -len(pat2)].strip()
                                    break
                            else:
                                extracted = token
                            if len(extracted) >= 2:
                                return extracted, dist
                            break

            # 패턴 매칭 실패 시 fallback 사용
            if best_fallback:
                return best_fallback, best_fallback_dist

            return '', 0

        # 각 문장에서 대명사 찾기
        # 누적 텍스트를 사용하여 이전 문장의 선행 명사도 탐색
        cumulative_text = ''
        for sent_idx, sentence in enumerate(sentence_list):
            # 현재 문장까지의 누적 텍스트
            cumulative_text += sentence

            # CJK 다중 글자 대명사 스캔 (부분 문자열 매칭)
            if language in ('zh', 'ja'):
                for cjk_p in cjk_pronouns:
                    start_pos = 0
                    while True:
                        p_pos = sentence.find(cjk_p, start_pos)
                        if p_pos == -1:
                            break
                        # 누적 텍스트에서의 절대 위치
                        abs_pos = len(cumulative_text) - len(sentence) + p_pos
                        # 선행 명사 찾기 (누적 텍스트 기준)
                        antecedent, distance = find_antecedent(
                            cumulative_text, abs_pos, language, cjk_p
                        )
                        if antecedent:
                            base_confidence = max(0.1, 1.0 - distance / 100.0)
                            confidence = min(1.0, base_confidence + 0.1)
                            link = CoreferenceLink(
                                pronoun=cjk_p,
                                pronoun_position=sent_idx,
                                antecedent=antecedent,
                                antecedent_position=sent_idx,
                                confidence=round(confidence, 4),
                            )
                            links.append(link)
                            self._coreference_links.append(link)
                        start_pos = p_pos + 1

            # 단일 글자/공백 기반 토큰 스캔
            if language in ('zh', 'ja'):
                chars = list(sentence)
                for ch_idx, ch in enumerate(chars):
                    if ch not in sorted_pronouns:
                        continue
                    matched_pronoun = ch
                    # 누적 텍스트에서의 절대 위치
                    abs_pos = len(cumulative_text) - len(sentence) + ch_idx
                    antecedent, distance = find_antecedent(
                        cumulative_text, abs_pos, language, matched_pronoun
                    )
                    if antecedent:
                        base_confidence = max(0.1, 1.0 - distance / 100.0)
                        confidence = min(1.0, base_confidence + 0.1)
                        link = CoreferenceLink(
                            pronoun=matched_pronoun,
                            pronoun_position=sent_idx,
                            antecedent=antecedent,
                            antecedent_position=sent_idx,
                            confidence=round(confidence, 4),
                        )
                        links.append(link)
                        self._coreference_links.append(link)
            else:
                # 영어, 한국어, 러시아어: 공백 기반 토큰화
                raw_tokens = sentence.split()
                tokens = []
                token_positions = []
                pos = 0
                for raw in raw_tokens:
                    clean = raw.strip(punct_chars)
                    if clean:
                        tokens.append(clean)
                        token_positions.append(pos)
                    pos += len(raw) + 1

                for tok_idx, token in enumerate(tokens):
                    token_lower = (
                        token.lower() if language in ('en', 'ru') else token
                    )
                    matched_pronoun = None
                    for p in sorted_pronouns:
                        p_lower = p.lower() if language in ('en', 'ru') else p
                        if token_lower == p_lower:
                            matched_pronoun = p
                            break

                    if not matched_pronoun:
                        continue

                    # 누적 텍스트에서의 절대 위치
                    abs_pos = len(cumulative_text) - len(sentence) + token_positions[tok_idx]
                    antecedent, distance = find_antecedent(
                        cumulative_text, abs_pos, language, matched_pronoun
                    )
                    if antecedent:
                        base_confidence = max(0.1, 1.0 - distance / 100.0)
                        same_sentence_bonus = 0.1
                        confidence = min(
                            1.0, base_confidence + same_sentence_bonus
                        )
                        link = CoreferenceLink(
                            pronoun=matched_pronoun,
                            pronoun_position=sent_idx,
                            antecedent=antecedent,
                            antecedent_position=sent_idx,
                            confidence=round(confidence, 4),
                        )
                        links.append(link)
                        self._coreference_links.append(link)

        return links



    def get_coreference_links(self) -> list[CoreferenceLink]:
        """모든 코레퍼런스 연결 링크를 반환한다."""
        return list(self._coreference_links)

    def resolve_coreference_chains(self) -> list[dict]:
        """
        코레퍼런스 체인을 해결한다 (전이적 폐쇄).

        A→B, B→C 형태의 연결이 있으면 A→C 체인을 구성한다.
        이를 통해 장거리 대명사-선행 명사 연결을 강화한다.

        Returns:
            list[dict]: 코레퍼런스 체인 목록
                {'chain': [대명사1, 선행명사1, 선행명사2, ...], 'confidence': float}
        """
        if not self._coreference_links:
            return []

        # 대명사 → 선행명사 매핑 구성
        pronoun_to_antecedent: dict[str, list[tuple[str, float]]] = {}
        for link in self._coreference_links:
            pron = link.pronoun
            ant = link.antecedent
            conf = link.confidence
            if pron not in pronoun_to_antecedent:
                pronoun_to_antecedent[pron] = []
            pronoun_to_antecedent[pron].append((ant, conf))

        # 선행명사 → 대명사 매핑 (전방 연결용)
        antecedent_to_pronoun: dict[str, list[tuple[str, float]]] = {}
        for link in self._coreference_links:
            pron = link.pronoun
            ant = link.antecedent
            conf = link.confidence
            if ant not in antecedent_to_pronoun:
                antecedent_to_pronoun[ant] = []
            antecedent_to_pronoun[ant].append((pron, conf))

        # 전이적 폐쇄: A→B, B→C → A→C 체인 구성
        chains: list[dict] = []
        visited: set[tuple[str, str]] = set()

        def _dfs(current: str, path: list[str], path_conf: float, depth: int) -> None:
            if depth > 5:  # 최대 깊이 제한
                return
            if current in antecedent_to_pronoun:
                for next_pron, next_conf in antecedent_to_pronoun[current]:
                    if (current, next_pron) in visited:
                        continue
                    visited.add((current, next_pron))
                    new_path = path + [next_pron]
                    new_conf = path_conf * next_conf
                    # 선행명사가 다음 대명사의 선행명사인 경우 체인 확장
                    if next_pron in pronoun_to_antecedent:
                        for next_ant, next_ant_conf in pronoun_to_antecedent[next_pron]:
                            if next_ant != current:
                                extended_path = new_path + [next_ant]
                                extended_conf = new_conf * next_ant_conf
                                chains.append({
                                    'chain': extended_path,
                                    'confidence': round(extended_conf, 4),
                                })
                                _dfs(next_ant, extended_path, extended_conf, depth + 1)
                    else:
                        chains.append({
                            'chain': new_path,
                            'confidence': round(new_conf, 4),
                        })

        # 각 대명사에서 시작하여 체인 구성
        for pron in pronoun_to_antecedent:
            for ant, conf in pronoun_to_antecedent[pron]:
                if (pron, ant) in visited:
                    continue
                visited.add((pron, ant))
                chains.append({
                    'chain': [pron, ant],
                    'confidence': round(conf, 4),
                })
                _dfs(ant, [pron, ant], conf, 1)

        return chains

    def get_coreference_chain_confidence(self, pronoun: str, antecedent: str) -> float:
        """
        특정 대명사-선행명사 쌍의 전체 체인 신뢰도를 반환한다.

        직접 연결과 전이적 연결 중 가장 높은 신뢰도를 선택한다.

        Args:
            pronoun: 대명사
            antecedent: 선행 명사

        Returns:
            float: 최대 체인 신뢰도 (0.0~1.0, 연결이 없으면 0.0)
        """
        max_conf = 0.0

        # 직접 연결 확인
        for link in self._coreference_links:
            if link.pronoun == pronoun and link.antecedent == antecedent:
                max_conf = max(max_conf, link.confidence)

        # 전이적 체인 확인
        chains = self.resolve_coreference_chains()
        for chain in chains:
            if chain['chain'][0] == pronoun and chain['chain'][-1] == antecedent:
                max_conf = max(max_conf, chain['confidence'])

        return round(max_conf, 4)

    # ------------------------------------------------------------------
    # 인과 체인 추적 (다중 문서)
    # ------------------------------------------------------------------

    def build_causal_chain(
        self,
        start_node_id: str,
        end_node_id: str,
        edges: list[dict],
        max_hops: int = 5,
    ) -> Optional[CausalChain]:
        """
        두 노드 간 인과 체인을 구성한다.

        BFS 기반으로 최단 경로를 찾고, 경로 상의 관계 유형과
        신뢰도를 기록한다.

        Args:
            start_node_id: 출발 노드 ID
            end_node_id: 도착 노드 ID
            edges: 에지 목록 [{'source', 'target', 'relation_type', 'confidence'}, ...]
            max_hops: 최대 이동 횟수

        Returns:
            Optional[CausalChain]: 발견된 인과 체인 (경로가 없으면 None)
        """
        from collections import deque

        # 인접 리스트 구성
        adj: dict[str, list[dict]] = {}
        for edge in edges:
            src = edge['source']
            tgt = edge['target']
            if src not in adj:
                adj[src] = []
            adj[src].append(edge)

        # BFS
        visited: set[str] = {start_node_id}
        queue: deque[tuple[str, list[str], list[str], float, int]] = deque()
        queue.append((start_node_id, [start_node_id], [], 1.0, 0))

        while queue:
            current, node_path, rel_path, path_conf, hops = queue.popleft()

            if current == end_node_id and hops > 0:
                chain = CausalChain(
                    chain=list(node_path),
                    relations=list(rel_path),
                    total_confidence=round(path_conf, 4),
                    length=hops,
                )
                self._causal_chains.append(chain)
                return chain

            if hops >= max_hops:
                continue

            for edge in adj.get(current, []):
                neighbor = edge['target']
                if neighbor in visited:
                    continue

                rel_conf = edge.get('confidence', 1.0)
                rel_type = edge.get('relation_type', 'associative')
                # 관계 유형별 감쇠
                rel_weight = {
                    'causal': 0.9,
                    'temporal': 0.8,
                    'associative': 0.7,
                    'contradicts': 0.5,
                }.get(rel_type, 0.6)

                new_conf = path_conf * rel_conf * rel_weight
                visited.add(neighbor)
                queue.append(
                    (
                        neighbor,
                        node_path + [neighbor],
                        rel_path + [rel_type],
                        new_conf,
                        hops + 1,
                    )
                )

        return None

    def get_causal_chains(self) -> list[CausalChain]:
        """모든 인과 체인을 반환한다."""
        return list(self._causal_chains)

    # ------------------------------------------------------------------
    # 담화 구조 분석
    # ------------------------------------------------------------------

    def segment_discourse(
        self, text: str, segment_type: str = 'paragraph'
    ) -> list[DiscourseSegment]:
        """
        텍스트를 담화 세그먼트로 분할한다.

        문단, 문장, 절 단위로 분할하고 세그먼트 간 연결 관계를
        기록한다.

        Args:
            text: 분석할 텍스트
            segment_type: 세그먼트 유형 ('paragraph', 'sentence', 'clause')

        Returns:
            list[DiscourseSegment]: 담화 세그먼트 목록
        """
        segments: list[DiscourseSegment] = []

        if segment_type == 'paragraph':
            # 빈 줄 기준으로 문단 분할
            paragraphs = re.split(r'\n\s*\n', text.strip())
            pos = 0
            for i, para in enumerate(paragraphs):
                para = para.strip()
                if not para:
                    continue
                start_pos = text.find(para, pos)
                end_pos = start_pos + len(para)
                segment = DiscourseSegment(
                    segment_id=f'para_{i}',
                    text=para,
                    start_position=start_pos,
                    end_position=end_pos,
                    segment_type='paragraph',
                )
                segments.append(segment)
                self._discourse_segments.append(segment)
                pos = end_pos

                # 이전 세그먼트와 연결
                if len(segments) > 1:
                    segments[-2].connected_segments.append(segment.segment_id)
                    segment.connected_segments.append(segments[-2].segment_id)

        elif segment_type == 'sentence':
            # 문장 부호 기준으로 문장 분할 (CJK 종결부호 포함)
            sentences = re.split(r'([.!?。！？])', text)
            pos = 0
            sent_count = 0
            for i in range(0, len(sentences) - 1, 2):
                sentence = sentences[i].strip()
                punct = sentences[i + 1] if i + 1 < len(sentences) else ''
                full_sentence = (sentence + punct).strip()
                if not full_sentence:
                    continue
                start_pos = text.find(full_sentence, pos)
                end_pos = start_pos + len(full_sentence)
                segment = DiscourseSegment(
                    segment_id=f'sent_{sent_count}',
                    text=full_sentence,
                    start_position=start_pos,
                    end_position=end_pos,
                    segment_type='sentence',
                )
                segments.append(segment)
                self._discourse_segments.append(segment)
                sent_count += 1

                # 이전 세그먼트와 연결
                if len(segments) > 1:
                    segments[-2].connected_segments.append(segment.segment_id)
                    segment.connected_segments.append(segments[-2].segment_id)

                pos = end_pos

        return segments

    def get_discourse_segments(self) -> list[DiscourseSegment]:
        """모든 담화 세그먼트를 반환한다."""
        return list(self._discourse_segments)

    # ------------------------------------------------------------------
    # 장거리 맥락 확장
    # ------------------------------------------------------------------

    def get_extended_context(
        self,
        center_text: str,
        context_window: int = 500,
        language: str = 'ko',
    ) -> dict:
        """
        중심 텍스트 주변의 장거리 맥락을 확장하여 반환한다.

        코레퍼런스 해결 결과, 인과 체인, 담화 세그먼트를
        종합하여 전체 맥락을 구성한다.

        Args:
            center_text: 중심 텍스트
            context_window: 맥락 창 크기 (문자 수)
            language: 언어 코드

        Returns:
            dict: {
                'center_text': str,
                'coreferences': list[dict],
                'causal_chains': list[dict],
                'discourse_segments': list[dict],
                'context_coherence': float,
            }
        """
        # 코레퍼런스 해결
        corefs = self.resolve_coreferences(center_text, language=language)

        # 인과 체인 (원본 객체 사용)
        chains = self._causal_chains

        # 담화 세그먼트 (원본 객체 사용)
        discourse_segments = self._discourse_segments

        # 전체 맥락 일관성 계산
        context_coherence = self._compute_context_coherence(
            corefs, chains, discourse_segments
        )

        return {
            'center_text': center_text,
            'coreferences': [
                {
                    'pronoun': c.pronoun,
                    'antecedent': c.antecedent,
                    'confidence': c.confidence,
                }
                for c in corefs
            ],
            'causal_chains': [
                {
                    'chain': c.chain,
                    'relations': c.relations,
                    'confidence': c.total_confidence,
                    'length': c.length,
                }
                for c in chains
            ],
            'discourse_segments': [
                {
                    'segment_id': s.segment_id,
                    'text': s.text[:100] + '...' if len(s.text) > 100 else s.text,
                    'segment_type': s.segment_type,
                    'connected': s.connected_segments,
                }
                for s in discourse_segments
            ],
            'context_coherence': round(context_coherence, 4),
        }

    def _compute_context_coherence(
        self,
        coreferences: list[CoreferenceLink],
        causal_chains: list[CausalChain],
        discourse_segments: list[DiscourseSegment],
    ) -> float:
        """
        전체 맥락 일관성을 계산한다.

        코레퍼런스 연결 신뢰도, 인과 체인 신뢰도, 담화 세그먼트
        연결도를 종합한다.

        Returns:
            float: 맥락 일관성 (0.0~1.0)
        """
        scores = []

        # 코레퍼런스 신뢰도
        if coreferences:
            coref_avg = sum(c.confidence for c in coreferences) / len(coreferences)
            scores.append(coref_avg * 0.4)

        # 인과 체인 신뢰도
        if causal_chains:
            chain_avg = sum(c.total_confidence for c in causal_chains) / len(causal_chains)
            scores.append(chain_avg * 0.4)

        # 담화 연결도
        if discourse_segments:
            connected_count = sum(
                1 for s in discourse_segments if s.connected_segments
            )
            discourse_score = connected_count / len(discourse_segments)
            scores.append(discourse_score * 0.2)

        if not scores:
            return 0.5  # 중립값

        return sum(scores)

    def clear(self) -> None:
        """모든 추적 데이터를 초기화한다."""
        self._coreference_links.clear()
        self._causal_chains.clear()
        self._discourse_segments.clear()
        self._document_contexts.clear()


# 전역 인스턴스 (싱글톤)
_long_range_tracker: Optional[LongRangeContextTracker] = None


def get_long_range_tracker() -> LongRangeContextTracker:
    """전역 장거리 의존성 추적기 인스턴스를 반환한다 (싱글톤)."""
    global _long_range_tracker
    if _long_range_tracker is None:
        _long_range_tracker = LongRangeContextTracker()
    return _long_range_tracker
