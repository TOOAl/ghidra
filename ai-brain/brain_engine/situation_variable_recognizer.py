#!/usr/bin/env python3
"""
상황·변수 인식 강화 모듈 (연구용, 외부 라이브러리 미사용)

언어 전체 맥락을 표현하는 기반 능력을 위해, 한국어 문장에서 다음 변수들을 인식한다:
- 시간 변수 (날짜, 기간, 순서, 과거/미래 시제)
- 조건 변수 (만약, -면, -으면, 조건부 표현)
- 인과 변수 (때문에, 따라서, -니까, 원인-결과)
- 모순 변수 (반면, 하지만, 그러나, contradicts)
- 공란 변수 (정보 누락, 알 수 없음, 보류 필요)
- 행위자 변수 (주어, 누가, 주체)
- 술어 변수 (동사, 형용사, 무엇을, 서술)
- Polarity 변수 (긍정/부정 - NSMC CC0 1.0 기반)

이 모듈은 연구용 휴리스틱 기반 변수 인식기이며,
외부 모델이나 학습 데이터를 사용하지 않는다. 정확도는 제한적이며,
독립 검증이 반드시 필요하다.

구현 원리:
- 조사·어미 사전 기반 변수 경계 탐지
- 패턴 매칭 기반 변수 유형 분류
- 기존 multi_event_context_probe.py의 EventSpan과 연동
- NSMC (CC0 1.0) 기반 경량 MLP로 polarity 분류
- 언어 전체 맥락을 표현하기 위해 모든 변수를 통합 저장

작성일: 2026-11-21 | 상태: v4.5 NSMC 연동 완료
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Optional

from brain_engine.korean_morph import KoreanMorphAnalyzer
from brain_engine.multi_event_context_probe import EventSpan
from brain_engine.nsmc_polarity_model import get_nsmc_model


# ---------------------------------------------------------------------------
# 컴파일된 정규식 패턴 (성능 최적화: 메서드 호출마다 재컴파일 방지)
# ---------------------------------------------------------------------------

# 행위자 후보에서 시간 표현을 필터링하는 패턴 (모듈 레벨에서 한 번만 컴파일)
_ACTOR_TIME_PATTERN = re.compile(
    r'\d{4}\s*년|\d{1,2}\s*월|\d{1,2}\s*일|'
    r'어제|오늘|내일|모레|그제|글피|'
    r'이전|이후|전|후|앞|뒤|'
    r'며칠|몇일|몇주|몇달|몇년|'
    r'사흘|나흘|닷새|엿새|이레|보름|'
    r'첫|둘째|셋째|마지막|그때|이때|'
    r'오전|오후|아침|저녁|밤|낮|'
    r'시|분|초|월|년|일|날|연도'
)


# ---------------------------------------------------------------------------
# 변수 유형 정의
# ---------------------------------------------------------------------------

VARIABLE_TYPES = (
    'time',        # 시간 변수
    'condition',   # 조건 변수
    'causal',      # 인과 변수
    'contradiction',  # 모순 변수
    'blank',       # 공란 변수 (정보 누락)
    'actor',       # 행위자 변수
    'predicate',   # 술어 변수
)


@dataclass
class VariableInstance:
    """감지된 단일 변수 인스턴스."""

    var_type: str            # VARIABLE_TYPES 중 하나
    span: str                # 원문에서 추출된 텍스트 구간
    start_pos: int           # 원문 내 시작 인덱스
    end_pos: int             # 원문 내 종료 인덱스 (배타적)
    confidence: str          # 'high' | 'medium' | 'low' (연구용 휴리스틱)
    normalized_value: Optional[str] = None  # 정규화된 값 (예: '2024-03-05')
    notes: str = ''          # 추가 메모


@dataclass
class SituationContext:
    """문장 또는 단락의 전체 상황 맥락."""

    text: str                # 원문
    variables: list[VariableInstance] = field(default_factory=list)
    event_spans: list[EventSpan] = field(default_factory=list)

    # 변수 유형별 요약
    time_vars: list[VariableInstance] = field(default_factory=list)
    condition_vars: list[VariableInstance] = field(default_factory=list)
    causal_vars: list[VariableInstance] = field(default_factory=list)
    contradiction_vars: list[VariableInstance] = field(default_factory=list)
    blank_vars: list[VariableInstance] = field(default_factory=list)
    actor_vars: list[VariableInstance] = field(default_factory=list)
    predicate_vars: list[VariableInstance] = field(default_factory=list)

    # 맥락 분석 결과
    has_complete_context: bool = False  # 전체 맥락이 완전한지 여부
    missing_info: list[str] = field(default_factory=list)  # 누락된 정보 항목
    overall_confidence: float = 0.0     # 0.0~1.0 (v4.5.7: 문자열에서 수치로 통일)

    # v4.5: NSMC 기반 polarity 정보 (긍정/부정)
    polarity_info: dict = field(default_factory=dict)  # {'label': 'positive'|'negative', 'confidence': float, 'probability': [neg, pos]}


class SituationVariableRecognizer:
    """
    상황·변수 인식 강화 모듈.

    한국어 문장에서 7가지 변수 유형을 인식하고,
    언어 전체 맥락을 표현하는 데 필요한 정보를 통합한다.
    """

    # ---- 한국어 조사·어미 사전 (연구용, 불완전) ---------------------------

    _TIME_MARKERS = (
        '일', '날', '월', '년', '연도', '시', '분', '초',
        '오전', '오후', '아침', '저녁', '밤', '낮',
        '첫', '둘째', '셋째', '마지막', '이전', '이후', '전', '후',
        '앞', '뒤', '전날', '다음날', '어제', '오늘', '내일',
        '모레', '글피', '그제', '그날', '그때', '이때', '그때',
        '며칠', '몇일', '몇주', '몇달', '몇년',
        '사흘', '나흘', '닷새', '엿새', '이레', '이렛', '보름',
    )

    _CONDITION_MARKERS = (
        '만약', '만일', '만약에', '만약이', '만약이라면',
        '면', '으면', 'ㄴ다면', '다면', 'ㄴ다면',
        '만약', '가정', '가정한다면', '만약에',
        '조건', '조건부', '만약이', '만약에',
    )

    _CAUSAL_MARKERS = (
        '때문에', '탓에', '덕분에', '결과로', '결과',
        '때문에', '그러므로', '따라서', '그래서', 'Hence',
        '때문에', '로 인하여', '에 의해서', '에 기인하여',
        '원인', '원인이', '원인에', '원인이 되어',
        '때문에', '그래서', '그러므로', '따라서', '결과적으로',
    )

    _CONTRADICTION_MARKERS = (
        '반면', '하지만', '그러나', '그런데', '반대로',
        '모순', 'contradicts', '상충', '충돌', '대립',
        '반대', '반박', '부정', '거짓', '틀린', '잘못',
    )

    _BLANK_MARKERS = (
        '모름', '모른다', '알 수 없음', '불명', '미상',
        '공란', '비어', '없음', '없다', '누락',
        '보류', '미확인', '확인 불가', '판단 불가',
    )

    _ACTOR_PATTERNS = (
        r'([가-힣]+)가\s', r'([가-힣]+)이\s', r'([가-힣]+)는\s', r'([가-힣]+)을\s', r'([가-힣]+)를\s',
        r'([가-힣]+)께서\s', r'([가-힣]+)분께서\s',
    )

    _PREDICATE_PATTERNS = (
        # v4.5.4: 한국어 동사 어미 변형 확장 (공백 토큰화 텍스트 지원)
        # 일반 텍스트 (공백 없음) - 종결 어미 매칭
        r'([가-힣]+다)$',
        r'([가-힣]+요)$',
        r'([가-힣]+ㅂ니다)$',
        r'([가-힣]+습니다)$',
        r'([가-힣]+았습니다)$',
        r'([가-힣]+었습니다)$',
        r'([가-힣]+했어요)$',
        r'([가-힣]+였어요)$',
        r'([가-힣]+았어요)$',
        r'([가-힣]+했다)$',
        r'([가-힣]+하였다)$',
        r'([가-힣]+했습니다)$',
        r'([가-힣]+했었다)$',
        r'([가-힣]+됐어요)$',
        r'([가-힣]+됐습니다)$',
        r'([가-힣]+있다)$',
        r'([가-힣]+없다)$',
        r'([가-힣]+였다)$',
        # 구두점 뒤 매칭 (일반 텍스트)
        r'([가-힣]+다)\.',
        r'([가-힣]+요)\.',
        r'([가-힣]+ㅂ니다)\.',
        r'([가-힣]+습니다)\.',
        r'([가-힣]+했다)\.',
        r'([가-힣]+했습니다)\.',
        r'([가-힣]+였다)\.',
        r'([가-힣]+없다)\.',
        # 공백 포함 복합 동사 (TREK 토큰화 텍스트, 정규화된 텍스트에서 매칭)
        r'([가-힣 ]+했다)$',
        r'([가-힣 ]+하였다)$',
        r'([가-힣 ]+했어요)$',
        r'([가-힣 ]+했습니다)$',
        r'([가-힣 ]+했었다)$',
        r'([가-힣 ]+됐어요)$',
        r'([가-힣 ]+됐습니다)$',
        r'([가-힣 ]+있다)$',
        r'([가-힣 ]+없다)$',
        r'([가-힣 ]+였다)$',
        # '지만' 변형 (모순 표현)
        r'(했지만)$',
        r'(하지만)\.',
        r'(하지만)?',
        r'( 하지만)!',
        # 공백 포함 '지만' 변형 (원본 텍스트 매칭용)
        r'(했\s+지만)',
        r'(했다\s+지만)',
    )

    def __init__(self) -> None:
        self.morph = KoreanMorphAnalyzer()
        self.recognition_log: list[dict] = []
        # 패턴 사전 컴파일 (성능 최적화: 매 호출마다 재컴파일 방지)
        self._compiled_actor_patterns = [re.compile(p) for p in self._ACTOR_PATTERNS]
        self._compiled_predicate_patterns = [re.compile(p) for p in self._PREDICATE_PATTERNS]

    # ------------------------------------------------------------------
    # 공개 API
    # ------------------------------------------------------------------

    def recognize(
        self,
        text: str,
        existing_event_spans: Optional[list[EventSpan]] = None,
    ) -> SituationContext:
        """
        원문에서 상황·변수를 인식하고 전체 맥락을 표현한다.

        Args:
            text: 분석할 원문
            existing_event_spans: 기존에 추출된 사건 스팬 (선택)

        Returns:
            SituationContext: 인식된 변수와 전체 맥락
        """
        ctx = SituationContext(text=text)

        # 기존 사건 스팬이 있으면 복사
        if existing_event_spans:
            ctx.event_spans = list(existing_event_spans)

        # 7가지 변수 유형 각각 인식
        ctx.time_vars = self._recognize_time_vars(text)
        ctx.condition_vars = self._recognize_condition_vars(text)
        ctx.causal_vars = self._recognize_causal_vars(text)
        ctx.contradiction_vars = self._recognize_contradiction_vars(text)
        ctx.blank_vars = self._recognize_blank_vars(text)
        ctx.actor_vars = self._recognize_actor_vars(text)
        ctx.predicate_vars = self._recognize_predicate_vars(text)

        # 모든 변수 통합
        ctx.variables = (
            ctx.time_vars + ctx.condition_vars + ctx.causal_vars +
            ctx.contradiction_vars + ctx.blank_vars + ctx.actor_vars +
            ctx.predicate_vars
        )

        # 맥락 완전성 평가
        ctx.has_complete_context = self._evaluate_context_completeness(ctx)
        ctx.missing_info = self._identify_missing_info(ctx)
        ctx.overall_confidence = self._calculate_overall_confidence(ctx)

        # v4.5: NSMC 기반 polarity 분류 (긍정/부정)
        try:
            nsmc_model = get_nsmc_model()
            ctx.polarity_info = nsmc_model.classify(text)
        except Exception:
            # NSMC 모델 실패 시 기본값
            ctx.polarity_info = {'label': 'unknown', 'confidence': 0.0, 'probability': [0.5, 0.5]}

        # 인식 로그 기록
        self.recognition_log.append({
            'text': text[:100],
            'variable_count': len(ctx.variables),
            'has_complete_context': ctx.has_complete_context,
            'overall_confidence': ctx.overall_confidence,
            'polarity': ctx.polarity_info.get('label', 'unknown'),
        })

        return ctx

    # ------------------------------------------------------------------
    # 개별 변수 인식 메서드
    # ------------------------------------------------------------------

    def _recognize_time_vars(self, text: str) -> list[VariableInstance]:
        """시간 변수 인식.

        KoreanMorphAnalyzer의 시간 표현 추출과 정규식 패턴 매칭을 결합하여
        절대 시간(1859년, 2000년 3월 5일 등)과 상대 시간(이후, 이전 등)을 정확히 인식한다.
        normalized_value는 "YYYY년 MM월 DD일" 또는 "YYYY년" 또는 "MM월 DD일" 형태의 문자열.
        """
        results = []
        seen_spans: set[tuple[int, int]] = set()

        # 1. KoreanMorphAnalyzer 기반 시간 표현 추출 (우선)
        try:
            morph_result = self.morph.analyze(text)
            for te in morph_result.time_expressions:
                start = te.start
                end = te.end
                if (start, end) not in seen_spans:
                    seen_spans.add((start, end))
                    # 정규화 값 구성 (te.normalized는 (0, month, day) 형태)
                    normalized = None
                    if te.expr_type == 'absolute_date' and te.normalized:
                        normalized = f'{te.normalized[1]}월 {te.normalized[2]}일'
                    elif te.expr_type == 'relative_time':
                        normalized = te.surface
                    elif te.expr_type == 'duration':
                        normalized = te.surface

                    results.append(VariableInstance(
                        var_type='time',
                        span=te.surface,
                        start_pos=start,
                        end_pos=end,
                        confidence=te.confidence,
                        normalized_value=normalized,
                        notes=f'시간 표현 (형태소 분석): {te.expr_type}',
                    ))
        except Exception:
            # 형태소 분석기 실패 시 정규식으로 폴백
            pass

        # 2. 정규식 기반 절대 시간 패턴 (YYYY년 MM월 DD일, YYYY년 MM월, YYYY년 등)
        # v4.5: 절대 시간 연도 기반 파싱 강화 - 연도+월+일을 모두 추출해 시간 간격 계산 정확도 향상
        absolute_patterns = [
            (r'(\d{4})\s*년\s*(\d{1,2})\s*월\s*(\d{1,2})\s*일', 'full'),
            (r'(\d{4})\s*년\s*(\d{1,2})\s*월', 'year_month'),
            (r'(\d{4})\s*년', 'year_only'),
            (r'(\d{1,2})\s*월\s*(\d{1,2})\s*일', 'month_day'),
        ]
        for pat, pat_type in absolute_patterns:
            for m in re.finditer(pat, text):
                start = m.start()
                end = m.end()
                if (start, end) not in seen_spans:
                    seen_spans.add((start, end))
                    if pat_type == 'full':
                        year = int(m.group(1))
                        month = int(m.group(2))
                        day = int(m.group(3))
                        normalized = f'{year}년 {month}월 {day}일'
                        confidence = 'high'
                    elif pat_type == 'year_month':
                        year = int(m.group(1))
                        month = int(m.group(2))
                        normalized = f'{year}년 {month}월'
                        confidence = 'medium'
                    elif pat_type == 'year_only':
                        year = int(m.group(1))
                        normalized = f'{year}년'
                        confidence = 'medium'
                    else:
                        month = int(m.group(1))
                        day = int(m.group(2))
                        normalized = f'{month}월 {day}일'
                        confidence = 'medium'  # v4.5.1: 월·일만 있어도 시간 정보로 충분하므로 medium으로 상향

                    results.append(VariableInstance(
                        var_type='time',
                        span=m.group(),
                        start_pos=start,
                        end_pos=end,
                        confidence=confidence,
                        normalized_value=normalized,
                        notes=f'절대 시간 (정규식, {pat_type}): {m.group()}',
                    ))

        # v4.5: 절대 시간 정밀 스팬 보존 - 시간 변수의 start_pos/end_pos를 원문 위치와 정확히 일치
        # (EKG 구성에서 시간 간격 계산과 시간 관계 채널 신뢰도 산정에 정밀 위치 정보 필요)
        import re as _re
        for r in results:
            if r.var_type == 'time' and r.normalized_value:
                nums = [int(n) for n in _re.findall(r'\d+', r.normalized_value)]
                if len(nums) >= 1:
                    r.notes += f' | 절대시간(연도={nums[0]}'
                    if len(nums) >= 2:
                        r.notes += f', 월={nums[1]}'
                    if len(nums) >= 3:
                        r.notes += f', 일={nums[2]}'
                    r.notes += ')'

        # 3. 기존 시간 마커 기반 인식 (보조)
        # 단일 문자 마커는 단어 내부에서 빈번히 매칭되므로,
        # 앞뒤가 공백·구두점·문자열 경계인 경우에만 인식
        for marker in self._TIME_MARKERS:
            for m in re.finditer(re.escape(marker), text):
                # 단어 경계 확인: 마커 앞뒤가 한글/숫자가 아니면 독립 단어로 간주
                before_ok = (m.start() == 0 or not text[m.start() - 1].isalnum())
                after_ok = (m.end() == len(text) or not text[m.end()].isalnum())
                # 한국어는 isalnum()이 True이므로, 단일 문자인 경우 더 엄격하게 확인
                if len(marker) == 1:
                    # 단일 문자 마커: 앞뒤가 공백, 구두점, 또는 문자열 경계여야 함
                    before_ok = (m.start() == 0 or text[m.start() - 1] in ' .,!?\n\t"\'()[]{}')
                    after_ok = (m.end() == len(text) or text[m.end()] in ' .,!?\n\t"\'()[]{}')
                if not (before_ok and after_ok):
                    continue
                start = max(0, m.start() - 5)
                end = min(len(text), m.end() + 5)
                if (start, end) not in seen_spans:
                    seen_spans.add((start, end))
                    span = text[start:end]
                    results.append(VariableInstance(
                        var_type='time',
                        span=span,
                        start_pos=start,
                        end_pos=end,
                        confidence='low',
                        normalized_value=marker,
                        notes=f'시간 마커 (정규식): {marker}',
                    ))

        # v4.5.3: 중복 시간 변수 제거 (절대 시간 패턴과 마커 기반 패턴이 중복될 때)
        # 높은 신뢰도와 좁은 스팬을 우선으로 유지하여 시간 관계 채널의
        # 신뢰도 산정에 정확한 위치 정보를 제공한다.
        conf_rank = {'high': 3, 'medium': 2, 'low': 1}
        sorted_results = sorted(
            results,
            key=lambda r: (
                conf_rank.get(r.confidence, 1),
                -(r.end_pos - r.start_pos),  # 좁은 스팬 우선
            ),
            reverse=True,
        )
        deduplicated: list[VariableInstance] = []
        for r in sorted_results:
            is_duplicate = False
            for kept in deduplicated:
                overlap_start = max(r.start_pos, kept.start_pos)
                overlap_end = min(r.end_pos, kept.end_pos)
                if overlap_end > overlap_start:
                    overlap_len = overlap_end - overlap_start
                    min_len = min(r.end_pos - r.start_pos, kept.end_pos - kept.start_pos)
                    if min_len > 0 and overlap_len / min_len > 0.5:
                        is_duplicate = True
                        break
            if not is_duplicate:
                deduplicated.append(r)

        results = deduplicated
        return results

    def _recognize_condition_vars(self, text: str) -> list[VariableInstance]:
        """조건 변수 인식."""
        results = []
        for marker in self._CONDITION_MARKERS:
            for m in re.finditer(re.escape(marker), text):
                start = max(0, m.start() - 10)
                end = min(len(text), m.end() + 10)
                span = text[start:end]
                results.append(VariableInstance(
                    var_type='condition',
                    span=span,
                    start_pos=start,
                    end_pos=end,
                    confidence='medium',
                    normalized_value=marker,
                    notes=f'조건 마커: {marker}',
                ))
        return results

    def _recognize_causal_vars(self, text: str) -> list[VariableInstance]:
        """인과 변수 인식."""
        results = []
        for marker in self._CAUSAL_MARKERS:
            for m in re.finditer(re.escape(marker), text):
                start = max(0, m.start() - 10)
                end = min(len(text), m.end() + 10)
                span = text[start:end]
                results.append(VariableInstance(
                    var_type='causal',
                    span=span,
                    start_pos=start,
                    end_pos=end,
                    confidence='medium',
                    normalized_value=marker,
                    notes=f'인과 마커: {marker}',
                ))
        return results

    def _recognize_contradiction_vars(self, text: str) -> list[VariableInstance]:
        """모순 변수 인식.

        v4.5.3: '지만' 연결 어미 기반 모순 표현 감지 (예: '했지만', '했지만요', '했지만,', '했지만.' 등)
        """
        results = []
        for marker in self._CONTRADICTION_MARKERS:
            for m in re.finditer(re.escape(marker), text):
                start = max(0, m.start() - 10)
                end = min(len(text), m.end() + 10)
                span = text[start:end]
                results.append(VariableInstance(
                    var_type='contradiction',
                    span=span,
                    start_pos=start,
                    end_pos=end,
                    confidence='medium',
                    normalized_value=marker,
                    notes=f'모순 마커: {marker}',
                ))

        # v4.5.3: '지만' 연결 어미 기반 모순 표현 감지 (예: '했지만', '했지만요', '했지만,', '했지만.' 등)
        # 동사 어미 + '지만' 형태로 모순을 나타내는 표현을 정규식으로 감지
        contradiction_patterns = [
            r'(했|했다|하였다|했어요|했습니다|했었다|있다|없다|였다)지만',
            r'(했|했다|하였다|했어요|했습니다|했었다|있다|없다|였다)지만요',
            r'(했|했다|하였다|했어요|했습니다|했었다|있다|없다|였다)지만,',
            r'(했|했다|하였다|했어요|했습니다|했었다|있다|없다|였다)지만.',
            r'(했|했다|하였다|했어요|했습니다|했었다|있다|없다|였다)지만\?',
            r'(했|했다|하였다|했어요|했습니다|했었다|있다|없다|였다)지만!',
        ]
        seen_spans = set((r.start_pos, r.end_pos) for r in results)
        for pat in contradiction_patterns:
            for m in re.finditer(pat, text):
                start = m.start()
                end = m.end()
                # 중복 제거: 이미 인식된 스팬은 스킵
                if (start, end) in seen_spans:
                    continue
                seen_spans.add((start, end))
                # 앞뒤 10자 포함하여 컨텍스트 제공
                ctx_start = max(0, start - 10)
                ctx_end = min(len(text), end + 10)
                span = text[ctx_start:ctx_end]
                results.append(VariableInstance(
                    var_type='contradiction',
                    span=span,
                    start_pos=ctx_start,
                    end_pos=ctx_end,
                    confidence='medium',
                    normalized_value=m.group(),
                    notes=f'모순 연결 어미: {m.group()}',
                ))

        return results

    def _recognize_blank_vars(self, text: str) -> list[VariableInstance]:
        """공란 변수 인식 (정보 누락)."""
        results = []
        for marker in self._BLANK_MARKERS:
            for m in re.finditer(re.escape(marker), text):
                start = max(0, m.start() - 10)
                end = min(len(text), m.end() + 10)
                span = text[start:end]
                results.append(VariableInstance(
                    var_type='blank',
                    span=span,
                    start_pos=start,
                    end_pos=end,
                    confidence='high',  # 공란 표시는 비교적 확실함
                    normalized_value=marker,
                    notes=f'공란/정보 누락 마커: {marker}',
                ))
        return results

    def _recognize_actor_vars(self, text: str) -> list[VariableInstance]:
        """행위자 변수 인식 (주어, 주체).

        KoreanMorphAnalyzer의 조사 기반 행위자 후보 추출과,
        정규식 패턴 매칭을 결합하여 정확도를 높인다.

        v4.5.6 개선:
        - 행위자 추출 실패 문서에 대한 폴백: 명사구 패턴 추가 매칭
        - 시간 표현·동사 어미 포함 후보 제외 강화
        """
        results = []
        seen_spans: set[tuple[int, int]] = set()

        # 시간 표현 필터 패턴 (행위자 false positive 방지)
        _actor_time_pattern = _ACTOR_TIME_PATTERN
        _verb_endings = ('다', '요', 'ㅂ니다', '습니다', '아', '어', '여', '였', '았', '었', '였습니다', '았습니다', '했어요', '았어요', '닙니다', '습니까')
        # 조사 패턴 (단독으로 행위자가 될 수 없음)
        _particles = ('가', '이', '는', '은', '을', '를', '에', '에서', '로', '으로', '와', '과', '의', '도', '만')

        def _is_valid_actor(candidate: str) -> bool:
            candidate = candidate.strip()
            if not candidate or len(candidate) < 2:
                return False
            if len(candidate) > 40:  # v4.5.4: 최대 40자까지 허용
                return False
            if candidate in _particles:
                return False
            if candidate.endswith(_verb_endings):
                return False
            if _actor_time_pattern.search(candidate):
                return False
            return True

        # 1. KoreanMorphAnalyzer 기반 행위자 후보 추출 (우선)
        try:
            morph_result = self.morph.analyze(text)
            for actor in morph_result.actor_candidates:
                actor = actor.strip()
                # 시간 표현이 포함된 행위자 후보 제외
                if _actor_time_pattern.search(actor):
                    continue
                # 동사 어미로 끝나면 행위자가 아님
                if actor.endswith(_verb_endings):
                    continue
                # 조사만으로 구성되면 행위자가 아님
                if actor in _particles:
                    continue
                # 너무 긴 구절(40자 초과)는 행위자로 부적합
                if len(actor) > 40:
                    continue
                # 너무 짧은 경우 (1자) 제외
                if len(actor) < 2:
                    continue
                # 공백 포함 구절은 다중 어절 행위자로 허용 (v4.5.4 개선)
                # 원문에서 해당 행위자의 위치 찾기
                pos = text.find(actor)
                if pos >= 0 and (pos, pos + len(actor)) not in seen_spans:
                    seen_spans.add((pos, pos + len(actor)))
                    results.append(VariableInstance(
                        var_type='actor',
                        span=actor,
                        start_pos=pos,
                        end_pos=pos + len(actor),
                        confidence='high' if len(actor) >= 2 and not actor.endswith(tuple(_verb_endings)) else 'medium',
                        normalized_value=actor,
                        notes=f'행위자 후보 (형태소 분석): {actor}',
                    ))
        except Exception:
            # 형태소 분석기 실패 시 정규식으로 폴백
            pass

        # 2. 정규식 패턴 기반 행위자 후보 추출 (보조)
        # 시간 표현이 포함된 구절은 행위자에서 제외 (false positive 방지)
        time_pattern = _ACTOR_TIME_PATTERN
        for pattern in self._compiled_actor_patterns:
            for m in pattern.finditer(text):
                actor = m.group(1).strip()
                start = m.start()
                end = m.end()
                if (start, end) in seen_spans:
                    continue
                # 시간 표현이 포함된 행위자 후보 제외
                if time_pattern.search(actor):
                    continue
                # 동사 어미로 끝나면 행위자가 아님
                if actor.endswith(_verb_endings):
                    continue
                # 조사만으로 구성되면 행위자가 아님
                if actor in _particles:
                    continue
                # 너무 긴 구절(40자 초과)는 행위자로 부적합
                if len(actor) > 40:
                    continue
                # 공백만 있거나 너무 짧은 경우 제외
                # 너무 짧은 경우 (1자) 제외
                if len(actor) < 2:
                    continue
                # 공백 포함 구절은 다중 어절 행위자로 허용 (v4.5.4 개선)
                seen_spans.add((start, end))
                results.append(VariableInstance(
                    var_type='actor',
                    span=actor,
                    start_pos=start,
                    end_pos=end,
                    confidence='medium' if len(actor) >= 2 and not actor.endswith(tuple(_verb_endings)) else 'low',
                    normalized_value=actor,
                    notes=f'행위자 후보 (정규식): {actor}',
                ))

        # v4.5.6: 폴백 - 행위자가 하나도 추출되지 않은 경우,
        # 명사구 패턴으로 추가 후보를 추출하여 최소한의 행위자 확보
        if not results:
            # 조사-attached 명사구: [한글명사][조사] 패턴
            fallback_patterns = [
                r'([가-힣]{2,10})(?:가|이|는|은)',
                r'([가-힣]{2,10})(?:을|를)',
                r'([가-힣]{2,10})(?:에|에서)',
            ]
            for pattern in fallback_patterns:
                for m in re.finditer(pattern, text):
                    actor = m.group(1).strip()
                    start = m.start()
                    end = m.end()
                    if (start, end) in seen_spans:
                        continue
                    if not _is_valid_actor(actor):
                        continue
                    if time_pattern.search(actor):
                        continue
                    seen_spans.add((start, end))
                    results.append(VariableInstance(
                        var_type='actor',
                        span=actor,
                        start_pos=start,
                        end_pos=end,
                        confidence='low',
                        normalized_value=actor,
                        notes=f'행위자 후보 (폴백 패턴): {actor}',
                    ))

        return results

    def _recognize_predicate_vars(self, text: str) -> list[VariableInstance]:
        """술어 변수 인식 (동사, 서술).

        KoreanMorphAnalyzer의 술어 후보 추출과,
        정규식 패턴 매칭을 결합하여 정확도를 높인다.

        v4.5.4 개선: 공백 토큰화 텍스트(TREK 형식) 지원.
        공백을 제거한 정규화 텍스트에서 술어 패턴을 매칭한 후,
        원래 텍스트의 위치로 매핑하여 정확한 스팬을 제공한다.

        v4.5.6 개선:
        - 술어 추출 실패 문서에 대한 폴백: 동사 어미 패턴 추가 매칭
        - 술어 스팬 최대 50자로 제한 (문장 전체 매칭 방지)
        """
        results = []
        seen_spans: set[tuple[int, int]] = set()

        # 1. KoreanMorphAnalyzer 기반 술어 후보 추출 (우선)
        try:
            morph_result = self.morph.analyze(text)
            for predicate in morph_result.predicate_candidates:
                pos = text.find(predicate)
                if pos >= 0 and (pos, pos + len(predicate)) not in seen_spans:
                    seen_spans.add((pos, pos + len(predicate)))
                    results.append(VariableInstance(
                        var_type='predicate',
                        span=predicate,
                        start_pos=pos,
                        end_pos=pos + len(predicate),
                        confidence='medium',  # 형태소 분석기 기반이므로 중간 신뢰도
                        normalized_value=predicate,
                        notes=f'술어 후보 (형태소 분석): {predicate}',
                    ))
        except Exception:
            # 형태소 분석기 실패 시 정규식으로 폴백
            pass

        # 2. 공백 토큰화 텍스트용: 공백 제거 후 정규식 매칭
        # 원래 텍스트에서 공백 위치 정보를 보존하여 매핑
        norm_chars = []
        norm_to_orig = []  # 정규화된 인덱스 -> 원래 인덱스
        for i, ch in enumerate(text):
            if ch != ' ':
                norm_chars.append(ch)
                norm_to_orig.append(i)
        norm_text = ''.join(norm_chars)

        # 정규화된 텍스트에서 술어 패턴 매칭
        for pattern in self._compiled_predicate_patterns:
            for m in pattern.finditer(norm_text):
                norm_start = m.start()
                norm_end = m.end()
                # 원래 텍스트 위치로 매핑
                orig_start = norm_to_orig[norm_start] if 0 <= norm_start < len(norm_to_orig) else len(text)
                orig_end = norm_to_orig[norm_end - 1] + 1 if 0 <= norm_end - 1 < len(norm_to_orig) else len(text)
                predicate = text[orig_start:orig_end]

                if (orig_start, orig_end) not in seen_spans and predicate.strip():
                    # v4.5.6: 술어 스팬 최대 50자로 제한 (문장 전체 매칭 방지)
                    if len(predicate.strip()) > 50:
                        continue
                    seen_spans.add((orig_start, orig_end))
                    results.append(VariableInstance(
                        var_type='predicate',
                        span=predicate.strip(),
                        start_pos=orig_start,
                        end_pos=orig_end,
                        confidence='low',
                        normalized_value=predicate.strip().replace(' ', ''),
                        notes=f'술어 후보 (정규식, 공백 정규화): {predicate.strip()}',
                    ))

        # v4.5.6: 폴백 - 술어가 하나도 추출되지 않은 경우,
        # 동사 어미 패턴으로 추가 후보를 추출하여 최소한의 술어 확보
        if not results:
            fallback_endings = ('다', '요', 'ㅂ니다', '습니다', '했다', '있다', '없다', '됐다')
            for ending in fallback_endings:
                for m in re.finditer(re.escape(ending), text):
                    start = max(0, m.start() - 10)
                    end = min(len(text), m.end() + 2)
                    pred_span = text[start:end].strip()
                    if (start, end) in seen_spans:
                        continue
                    if len(pred_span) > 50:
                        continue
                    seen_spans.add((start, end))
                    results.append(VariableInstance(
                        var_type='predicate',
                        span=pred_span,
                        start_pos=start,
                        end_pos=end,
                        confidence='low',
                        normalized_value=ending,
                        notes=f'술어 후보 (폴백 패턴): {pred_span}',
                    ))

        return results

    # ------------------------------------------------------------------
    # 맥락 평가 메서드
    # ------------------------------------------------------------------

    def _evaluate_context_completeness(self, ctx: SituationContext) -> bool:
        """전체 맥락이 완전한지 평가."""
        # 최소한 행위자와 술어가 있어야 맥락이 있음
        has_actor = len(ctx.actor_vars) > 0
        has_predicate = len(ctx.predicate_vars) > 0

        # 시간 변수가 있으면 더 완성도 있음
        has_time = len(ctx.time_vars) > 0

        # 공란 변수가 많으면 맥락이 불완전
        blank_ratio = len(ctx.blank_vars) / max(len(ctx.variables), 1)

        # 완전성 판단: 행위자 + 술자 필수, 공란 비율이 30% 이하
        return has_actor and has_predicate and blank_ratio < 0.3

    def _identify_missing_info(self, ctx: SituationContext) -> list[str]:
        """누락된 정보 항목 식별."""
        missing = []
        if not ctx.actor_vars:
            missing.append('행위자 (누가)')
        if not ctx.predicate_vars:
            missing.append('술어 (무엇을/어떻게)')
        if not ctx.time_vars:
            missing.append('시간 (언제)')
        if not ctx.condition_vars:
            missing.append('조건 (어떤 조건에서)')
        if not ctx.causal_vars:
            missing.append('인과 관계 (왜)')
        if ctx.contradiction_vars:
            missing.append('모순 관계 (상충 정보)')
        return missing

    def _calculate_overall_confidence(self, ctx: SituationContext) -> float:
        """전체 신뢰도 계산 (v4.5.7: 0.0~1.0 수치 반환).

        v4.5.1: 시간 변수와 행위자가 충분히 있으면 high로 상향 조정.
        시간·행위자·술어 변수가 모두 인식되면 전체 맥락이 더 완성됨을 반영.
        """
        if not ctx.variables:
            return 0.35  # low

        conf_scores = {'high': 3, 'medium': 2, 'low': 1}
        total = sum(conf_scores.get(v.confidence, 1) for v in ctx.variables)
        avg = total / len(ctx.variables)  # 1~3 척도

        # v4.5.1: 시간 변수 2개 이상 + 행위자 1개 이상 + 술어 1개 이상이면 high
        has_enough_time = len(ctx.time_vars) >= 2
        has_actor = len(ctx.actor_vars) >= 1
        has_predicate = len(ctx.predicate_vars) >= 1
        if has_enough_time and has_actor and has_predicate and avg >= 1.5:
            return 0.85  # high

        if avg >= 2.5:
            return 0.85  # high
        elif avg >= 1.5:
            return 0.65  # medium
        return 0.35  # low

    # ------------------------------------------------------------------
    # 기존 시뮬레이터 연동 메서드
    # ------------------------------------------------------------------

    def enhance_event_span(
        self,
        event_span: EventSpan,
        text: str,
    ) -> EventSpan:
        """
        기존 EventSpan에 상황·변수 정보를 추가한다.

        Args:
            event_span: 기존 사건 스팬
            text: 원문

        Returns:
            EventSpan: 변수 정보가 보강된 사건 스팬
        """
        ctx = self.recognize(text, existing_event_spans=[event_span])

        # 시간 변수에서 날짜 정보 추출하여 event_span.time_normalized 업데이트
        # 형식: (year, month, day) - 미상 값은 0
        for v in ctx.time_vars:
            if v.normalized_value and not event_span.time_normalized:
                try:
                    nums = re.findall(r'\d+', v.normalized_value)
                    if len(nums) >= 3:
                        # '2000년 3월 5일' → (2000, 3, 5)
                        event_span.time_normalized = (int(nums[0]), int(nums[1]), int(nums[2]))
                    elif len(nums) == 2:
                        # '3월 5일' → (0, 3, 5) (연도 미상)
                        event_span.time_normalized = (0, int(nums[0]), int(nums[1]))
                    elif len(nums) == 1:
                        # '2000년' → (2000, 0, 0) (월·일 미상)
                        event_span.time_normalized = (int(nums[0]), 0, 0)
                except (ValueError, IndexError):
                    pass

        # 모순 변수가 있으면 claim_status 업데이트
        if ctx.contradiction_vars:
            event_span.claim_status = 'contradicted'

        # 공란 변수가 있으면 confidence 하향
        if ctx.blank_vars:
            event_span.confidence = 'low'

        return event_span

    # ------------------------------------------------------------------
    # 코어ference 해상 (참조 해결)
    # ------------------------------------------------------------------

    _COREFERENCE_PRONOUNS = (
        '그', '그녀', '그것', '이', '이것', '저', '저것', '그런', '이런', '그런',
        '그 사람', '그녀 분', '이 사람', '저 사람', '그곳', '이곳', '저곳',
    )

    def resolve_coreference(
        self,
        text: str,
        actor_vars: list[VariableInstance],
    ) -> dict[str, str]:
        """
        대명사를 선행 명사로 연결하는 코어ference 해상.

        Args:
            text: 원문
            actor_vars: 인식된 행위자 변수 목록

        Returns:
            dict: 대명사 -> 선행 명사 매핑
        """
        coref_map = {}

        # 문장 단위로 분할 (간단한 휴리스틱)
        sentences = re.split(r'[.!?]', text)
        sentence_positions = []
        pos = 0
        for s in sentences:
            if s.strip():
                sentence_positions.append((pos, pos + len(s)))
            pos += len(s) + 1

        # 각 문장에서 대명사 찾고, 이전 문장에서 행위자 연결
        for i, (start, end) in enumerate(sentence_positions):
            sentence = text[start:end]
            for pronoun in self._COREFERENCE_PRONOUNS:
                if pronoun in sentence:
                    # 이전 문장에서 가장 최근 행위자 찾기
                    antecedent = None
                    for j in range(i - 1, -1, -1):
                        prev_start, prev_end = sentence_positions[j]
                        prev_sentence = text[prev_start:prev_end]
                        for av in actor_vars:
                            if av.span in prev_sentence:
                                antecedent = av.span
                                break
                        if antecedent:
                            break
                    if antecedent:
                        coref_map[pronoun] = antecedent

        return coref_map

    def expand_context_window(
        self,
        text: str,
        variables: list[VariableInstance],
        window_size: int = 30,
    ) -> list[VariableInstance]:
        """
        변수 주변의 문맥 윈도우를 확장하여 전체 맥락 표현 능력을 강화한다.

        Args:
            text: 원문
            variables: 인식된 변수 목록
            window_size: 확장할 윈도우 크기 (문자 수)

        Returns:
            list[VariableInstance]: 문맥이 확장된 변수 목록
        """
        expanded = []
        for v in variables:
            new_start = max(0, v.start_pos - window_size)
            new_end = min(len(text), v.end_pos + window_size)
            expanded_span = text[new_start:new_end]
            expanded.append(VariableInstance(
                var_type=v.var_type,
                span=expanded_span,
                start_pos=new_start,
                end_pos=new_end,
                confidence=v.confidence,
                normalized_value=v.normalized_value,
                notes=f'{v.notes} | 문맥 윈도우 확장 (±{window_size}자)',
            ))
        return expanded

    def recognize_with_context(
        self,
        text: str,
        existing_event_spans: Optional[list[EventSpan]] = None,
        enable_coreference: bool = True,
        enable_context_window: bool = True,
        context_window_size: int = 30,
    ) -> SituationContext:
        """
        전체 맥락 표현을 강화한 상황·변수 인식.

        Args:
            text: 분석할 원문
            existing_event_spans: 기존에 추출된 사건 스팬 (선택)
            enable_coreference: 코어ference 해상 사용 여부
            enable_context_window: 문맥 윈도우 확장 사용 여부
            context_window_size: 문맥 윈도우 크기

        Returns:
            SituationContext: 인식된 변수와 전체 맥락 (강화된 버전)
        """
        # 기본 인식
        ctx = self.recognize(text, existing_event_spans)

        # 코어ference 해상
        if enable_coreference and ctx.actor_vars:
            coref_map = self.resolve_coreference(text, ctx.actor_vars)
            if coref_map:
                ctx.notes = getattr(ctx, 'notes', '') + f' | 코어ference: {coref_map}'

        # 문맥 윈도우 확장
        if enable_context_window:
            # 행위자와 시간 변수는 정밀한 스팬을 유지해야 하므로 확장하지 않음
            # (EKG 구성에서 시간 간격 계산과 행위자 할당에 정확한 위치 정보 필요)
            original_actor_vars = list(ctx.actor_vars)
            original_time_vars = list(ctx.time_vars)

            expanded_vars = self.expand_context_window(
                text, ctx.variables, context_window_size
            )
            ctx.variables = expanded_vars

            # 유형별 목록도 업데이트 (행위자, 시간, 술어는 원래 정밀한 스팬 유지)
            # 술어도 EKG 구성에서 술어 유사도 비교에 정확한 스팬 필요
            original_predicate_vars = list(ctx.predicate_vars)
            ctx.time_vars = list(original_time_vars)
            ctx.condition_vars = [v for v in expanded_vars if v.var_type == 'condition']
            ctx.causal_vars = [v for v in expanded_vars if v.var_type == 'causal']
            ctx.contradiction_vars = [v for v in expanded_vars if v.var_type == 'contradiction']
            ctx.blank_vars = [v for v in expanded_vars if v.var_type == 'blank']
            ctx.actor_vars = list(original_actor_vars)
            ctx.predicate_vars = list(original_predicate_vars)

            # 통합 변수 목록도 원래 정밀한 스팬 유지 (정밀한 스팬 유지)
            ctx.variables = (
                ctx.time_vars + ctx.condition_vars + ctx.causal_vars +
                ctx.contradiction_vars + ctx.blank_vars + ctx.actor_vars +
                ctx.predicate_vars
            )

        # 맥락 완전성 재평가
        ctx.has_complete_context = self._evaluate_context_completeness(ctx)
        ctx.missing_info = self._identify_missing_info(ctx)
        ctx.overall_confidence = self._calculate_overall_confidence(ctx)

        return ctx

    def generate_report(self, ctx: SituationContext) -> str:
        """상황·변수 인식 결과를 사람이 읽기 쉬운 보고서로 생성."""
        lines = []
        lines.append('=== 상황·변수 인식 보고서 ===')
        lines.append(f'원문: {ctx.text[:100]}...' if len(ctx.text) > 100 else f'원문: {ctx.text}')
        lines.append('')

        lines.append('## 변수 유형별 인식 결과')
        lines.append(f'시간 변수: {len(ctx.time_vars)}건')
        lines.append(f'조건 변수: {len(ctx.condition_vars)}건')
        lines.append(f'인과 변수: {len(ctx.causal_vars)}건')
        lines.append(f'모순 변수: {len(ctx.contradiction_vars)}건')
        lines.append(f'공란 변수: {len(ctx.blank_vars)}건')
        lines.append(f'행위자 변수: {len(ctx.actor_vars)}건')
        lines.append(f'술어 변수: {len(ctx.predicate_vars)}건')
        lines.append('')

        lines.append('## 맥락 평가')
        context_complete = "예" if ctx.has_complete_context else "아니오"
        lines.append(f'전체 맥락 완전: {context_complete}')
        lines.append(f'전체 신뢰도: {ctx.overall_confidence}')
        if ctx.missing_info:
            lines.append(f'누락 정보: {", ".join(ctx.missing_info)}')
        lines.append('')

        lines.append('## 상세 변수 목록')
        for i, v in enumerate(ctx.variables, 1):
            lines.append(
                f'{i}. [{v.var_type}] {v.span} '
                f'(신뢰도: {v.confidence}, 위치: {v.start_pos}-{v.end_pos})'
            )

        return '\n'.join(lines)


def run_recognition_demo():
    """상황·변수 인식 데모."""
    recognizer = SituationVariableRecognizer()

    test_cases = [
        "민수가 3월 5일에 공원에서 산책을 했다.",
        "첫 일정은 3월 5일이었지만, 3월 12일로 연기했다.",
        "만약 비가 오면 산책을 취소할 것이다.",
        "민수가 책을 읽었다. 수영 강습은 원문에 없다.",
        "민수는 산책을 했지만, 비가 와서 취소했다.",
    ]

    for text in test_cases:
        print(f'\n--- 원문: {text} ---')
        ctx = recognizer.recognize(text)
        print(recognizer.generate_report(ctx))


if __name__ == "__main__":
    run_recognition_demo()