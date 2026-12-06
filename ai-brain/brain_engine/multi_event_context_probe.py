#!/usr/bin/env python3
"""연구 탐침: 원문·질문에서 다중 사건과 질문 표적을 분리해 표현한다.

이 모듈은 **언어 전체 맥락을 이해하는 시스템이 아니다**.
합성·규칙 기반 스팬 추출 연구용이며, 독립 검증 데이터나 외부 평가 자료는 사용하지 않는다.
문장 경계·행위자·시간·조건 스팬은 휴리스틱으로 추출하므로 오차가 존재할 수 있다.
실제 화자·출처·권리 여부는 이 코드가 보장하지 않으며, 운영 연결을 금한다.

실패 학습: 원문만으로 표적을 확정할 수 없는 경우, 어떤 원인으로 보류했는지
failure_mode와 failure_log에 기록해 추후 학습 데이터로 활용할 수 있다.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Optional

from brain_engine.korean_morph import KoreanMorphAnalyzer
from brain_engine.nsmc_polarity_model import get_nsmc_model


@dataclass
class EventSpan:
    event_id: str
    predicate_span: Optional[str] = None
    actor_span: Optional[str] = None
    time_span: Optional[str] = None
    time_normalized: Optional[tuple[int, int, int]] = None  # (year, month, day) 연구용 단순 정규화 (미상 0)
    condition_span: Optional[str] = None
    polarity: str = 'unknown'          # positive | negative | unknown
    modality: str = 'unknown'          # assertion | plan | report | rumor | unknown
    source_span: Optional[str] = None  # 원문에서 이 사건을 언급한 텍스트 구간
    claim_status: str = 'unknown'      # confirmed | contradicted | unknown | abstained
    confidence: str = 'low'            # high | medium | low (연구용 휴리스틱)


@dataclass
class EventRelation:
    from_event: str
    to_event: str
    relation_type: str  # before | revises | reports | contradicts | unknown
    date_shift_days: Optional[int] = None  # 두 시간 스팬 간 일수 차이 (연구용 추정)
    stated_shift_days: Optional[int] = None  # 원문이 주장한 연기/변경 일수
    confidence: str = 'low'


@dataclass
class QuestionTarget:
    target_event_id: Optional[str] = None
    requested_slot: Optional[str] = None  # who | when | where | what | condition | status | unknown
    confidence: str = 'low'


@dataclass
class SpeakerInfo:
    recorded_speaker: Optional[str] = None   # 기록상 화자
    testified_speaker: Optional[str] = None  # 증언·출처상 화자
    verified_status: str = 'unverified'      # verified | disputed | unverified


@dataclass
class FailureLog:
    """프로브 실행 중 관찰된 실패/불확실성 기록. 학습 데이터 후보."""
    step: str  # 'extract_event' | 'infer_relation' | 'select_target' | 'separate_speaker'
    event_id: Optional[str]
    detail: str  # 인간이 읽을 수 있는 실패 원인
    severity: str  # 'info' | 'warning' | 'blocker'


@dataclass
class ProbeResult:
    events: list[EventSpan] = field(default_factory=list)
    relations: list[EventRelation] = field(default_factory=list)
    question_target: QuestionTarget = field(default_factory=QuestionTarget)
    speakers: SpeakerInfo = field(default_factory=SpeakerInfo)
    abstain: bool = False
    reason: str = ''
    failure_mode: Optional[str] = None  # 'no_events' | 'no_target' | 'low_confidence' | None
    failure_log: list[FailureLog] = field(default_factory=list)


class MultiEventContextProbe:
    """원문과 질문을 받아 다중 사건·표적 구조를 반환하는 연구 탐침."""

    TIME_WORDS = (
        '오늘','내일','어제','이번 주','다음 주','지난 주','이번 달','다음 달','지난 달',
        '월요일','화요일','수요일','목요일','금요일','토요일','일요일',
        '아침','낮','오후','저녁','밤','시','분',
    )
    # 한국어 조사와 어미 (행위자·술어 추출 휴리스틱)
    ACTOR_HINTS = ('가','이','는','은','께서','가 ','이 ','는 ','은 ')
    NULL_MARKERS = ('근거가 없음','확인할 수 없음','모름','알 수 없음')

    # 한국어 동의어/대칭 표현 매핑 (연구용 휴리스틱, 완전하지 않음)
    SYNONYM_GROUPS = (
        {'독서','읽기','책읽기'},
        {'운동','체육','운동수업','체육수업'},
        {'계획','일정','안','안건'},
        {'수정','변경','변경사항','수정사항'},
        {'연기','미루다','연기하다','순연'},
        {'시행','시행하다','시작','진행'},
        {'모임','행사','활동'},
        {'일','날짜','날'},
        {'월요일','월'},
    )

    # 대칭 표현: '그 계획', '이 사건', '위 안건' 등을 원문 사건과 연결
    ANAPHORA_KEYWORDS = ('그','이','저','해당','위','동일','앞의','뒤의')

    # 한국어 술어 어미 (문장 끝 동사/형용사)
    # v4.5.3: 한국어 동사 어미 변형 확장 - '했지만', '했어요', '했습니다' 등 다양한 형태 감지
    PREDICATE_ENDINGS = (
        # 종결 어미 (문장 끝) - 길이 긴 순
        '했습니다', '하였습니다', '였습니다', '했어요', '였어요', '했어요',
        '했습니다', '았습니다', '였습니다',
        '했지만', '했지만요', '했지만,', '했지만.', '했지만?', '했지만!',
        '했습니다', '했습니다', '했습니다', '했습니다', '했습니다',
        '했어요', '했어요', '했어요', '했어요', '했어요',
        '했었다', '했었다고', '했다고', '했다네요', '했다군요', '했다죠', '했다자',
        '이다', '였다', '였다고', '였다네요', '였다군요', '였다죠', '였다자',
        '있다', '없다',
        '습니다', '았습니다', '였습니다',
        'ㅂ니다', '습니다', '었요', '었어요',
        '겠습니', '겠읍니다',
        '다', '요', '네요', '군요',
        '죠', '자', '라고', '라며',
        # 연결 어미 (문장 중간)
        '지만', '고', '면서', '으며', '으며서', '고서', '고 나면', '고 나서는',
        '거든', '어서', '아서', '여서', '게', '게 되', '게 되면',
    )

    # 부정 표식 (극성 추출 휴리스틱)
    NEGATION_MARKERS = ('안','못','지 않다','않다','아니','하지 않다','못하다','없다')

    # 계획·의도 표식 (양태 추출 휴리스틱)
    PLAN_MARKERS = ('할 것이다','계획','예정','미루다','연기','할까','하려고','할게','할거')

    # 보고·전달 표식
    REPORT_MARKERS = ('라고 하다','전하다','보도','발표','말했다','이라고')

    # 소문·추정 표식
    RUMOR_MARKERS = ('소문','추정','아마','아마도','아닐까','일지도','듯')

    # 조건 표식
    CONDITION_MARKERS = ('으면','려면','을 때','를 때','경우','만약','다면','라면')

    # 2026년 기준 연구용 달력 (윤년 아님). 실제 연도는 인증하지 않음.
    _DAYS_BEFORE_MONTH = [0, 31, 59, 90, 120, 151, 181, 212, 243, 273, 304, 334]

    def __init__(self, seed: int = 0):
        self.seed = seed
        self.morph = KoreanMorphAnalyzer()

    # ---- 공용 진입점 -----------------------------------------------------

    def probe(self, text: str, question: str,
              conversation_time: Optional[str] = None) -> ProbeResult:
        """전체 맥락·상황·변수를 분리해 반환한다. 진실을 인증하지 않는다.

        실패 학습: 각 단계에서 불확실성이 관찰되면 failure_log에 기록한다.
        """
        result = ProbeResult()

        if not text or not question:
            result.abstain = True
            result.reason = '빈 원문 또는 질문'
            result.failure_mode = 'empty_input'
            result.failure_log.append(FailureLog(
                step='probe', event_id=None,
                detail='원문 또는 질문이 비어 있음',
                severity='blocker',
            ))
            return result

        sentences = self._split_sentences(text)
        if not sentences:
            result.abstain = True
            result.reason = '문장을 추출할 수 없음'
            result.failure_mode = 'no_sentences'
            result.failure_log.append(FailureLog(
                step='probe', event_id=None,
                detail='문장 분할 실패: 구두점 또는 줄바꿈이 없음',
                severity='blocker',
            ))
            return result

        base_date = self._parse_date_expr(conversation_time) if conversation_time else None

        # 1. 다중 사건 후보 추출 (원문 전체를 대상으로, 질문과 무관하게)
        for idx, sentence in enumerate(sentences):
            event = self._extract_event(sentence, f'e{idx}', base_date=base_date)
            if event.predicate_span is None:
                result.failure_log.append(FailureLog(
                    step='extract_event', event_id=f'e{idx}',
                    detail=f'술어 미확인 문장 건너뜀: {sentence[:40]}',
                    severity='info',
                ))
                continue
            result.events.append(event)

        # 2. 사건 간 관계 (시간·수정·보도·충돌 휴리스틱)
        result.relations = self._infer_relations(result.events, text)

        # 3. 질문 표적 분리: 질문이 어느 사건의 무엇을 묻는지
        result.question_target = self._select_question_target(question, result.events)

        # 4. 발화 출처 / 화자 분리 (검증 아님)
        result.speakers = self._separate_speakers(text)

        # 5. 불충분 시 보류 (환각 방지 최소 규칙)
        if not result.events:
            result.abstain = True
            result.reason = '사건 후보 없음'
            result.failure_mode = 'no_events'
            result.failure_log.append(FailureLog(
                step='probe', event_id=None,
                detail='추출된 사건 후보가 없음',
                severity='blocker',
            ))
        elif result.question_target.target_event_id is None:
            result.abstain = True
            result.reason = '질문 표적 미확인'
            result.failure_mode = 'no_target'
            result.failure_log.append(FailureLog(
                step='select_target', event_id=None,
                detail=f'질문과 일치하는 사건 표적을 찾지 못함 (질문: {question[:40]})',
                severity='blocker',
            ))
        elif result.question_target.confidence == 'low':
            result.failure_log.append(FailureLog(
                step='select_target', event_id=result.question_target.target_event_id,
                detail='표적 신뢰도가 낮음 (표면 중첩 및 동의어 매칭만 가능)',
                severity='warning',
            ))

        return result

    # ---- 내부: 문장 분할 --------------------------------------------------

    def _split_sentences(self, text: str) -> list[str]:
        """구두점뿐 아니라 동사 어미('다', '요', '습니다' 등) 기반 경계도 추가.

        구두점 없는 다중 문장('가람가 열렸다. 나래가 뛰었다')을 분리하기 위해
        구두점 뒤의 공백이나 줄바꿈 외에, 어미 뒤의 공백도 경계 후보로 삼는다.
        연구용 휴리스틱이며 오탐 가능성이 있다.
        """
        # 1차: 줄바꿈 분리
        lines = [ln.strip() for ln in text.strip().split('\n') if ln.strip()]
        parts: list[str] = []
        for line in lines:
            # 2차: 구두점 뒤 경계
            chunks = re.split(r'(?<=[.!?…])\s+', line)
            # 3차: 어미 뒤 공백 경계 (구두점 없이 여러 문장이 공백으로 이어진 경우)
            final_chunks: list[str] = []
            for chunk in chunks:
                sub = re.split(r'(?<=[다요습니다했어요았습니다였습니다죠자라고라며])\s+', chunk)
                final_chunks.extend([c.strip() for c in sub if c.strip()])
            parts.extend(final_chunks)
        return [p for p in parts if p]

    # ---- 내부: 날짜 표현 파싱 (연구용 휴리스틱) --------------------------

    @staticmethod
    def _parse_date_expr(expr: Optional[str]) -> Optional[tuple[int, int]]:
        """'2월 15일' → (2, 15). 월·일이 모두 있어야 반환. 연도는 가정하지 않음."""
        if not expr:
            return None
        m = re.search(r'(\d{1,2})\s*월\s*(\d{1,2})\s*일', expr)
        if m:
            return (0, int(m.group(1)), int(m.group(2)))
        return None

    @staticmethod
    def _day_of_year(month: int, day: int) -> Optional[int]:
        if not (1 <= month <= 12) or not (1 <= day <= 31):
            return None
        return MultiEventContextProbe._DAYS_BEFORE_MONTH[month - 1] + day

    @staticmethod
    def _resolve_relative_time(expr: str, base: Optional[tuple[int, int, int]]) -> Optional[tuple[int, int, int]]:
        """'내일' 등을 기준 날짜 기준으로 해석. 기준이 없으면 None."""
        if base is None:
            return None
        yday = MultiEventContextProbe._day_of_year(base[1], base[2])
        if yday is None:
            return None
        if expr == '내일':
            target = yday + 1
        elif expr == '모레':
            target = yday + 2
        elif expr == '어제':
            target = yday - 1
        elif expr == '오늘':
            target = yday
        else:
            return None
        # 2026년 범위 내로 클램프 (연구용 단순화)
        if target < 1:
            target = 1
        if target > 365:
            target = 365
        for m in range(12, 0, -1):
            if MultiEventContextProbe._DAYS_BEFORE_MONTH[m - 1] < target:
                day = target - MultiEventContextProbe._DAYS_BEFORE_MONTH[m - 1]
                return (base[0] if base and base[0] > 0 else 0, m, day)
        return (base[0] if base and base[0] > 0 else 0, 1, target)

    # ---- 내부: 단일 사건 추출 (휴리스틱, 연구용) -------------------------

    def _extract_event(self, sentence: str, event_id: str,
                       base_date: Optional[tuple[int, int, int]] = None) -> EventSpan:
        event = EventSpan(event_id=event_id, source_span=sentence)

        # 형태소 분석 (외부 라이브러리 미사용, 휴리스틱 기반)
        morph_result = self.morph.analyze(sentence)

        # 술어: 형태소 분석기의 술어 후보 우선, 없으면 기존 휴리스틱 사용
        predicate = None
        if morph_result.predicate_candidates:
            predicate = morph_result.predicate_candidates[0]
        else:
            predicate = self._extract_predicate(sentence)
        if predicate:
            event.predicate_span = predicate

        # 행위자: 형태소 분석기의 행위자 후보 우선, 없으면 기존 휴리스틱 사용
        actor = None
        if morph_result.actor_candidates:
            actor = morph_result.actor_candidates[0]
        else:
            actor = self._extract_actor(sentence)
        if actor:
            event.actor_span = actor

        # 시간: 형태소 분석기의 시간 표현 우선, 없으면 기존 휴리스틱 사용
        if morph_result.time_expressions:
            time_expr = morph_result.time_expressions[0]
            time_surface = time_expr.surface
            # 절대 날짜 패턴 확인
            date_expr = self._parse_date_expr(time_surface)
            if date_expr is not None:
                event.time_span = f'{date_expr[1]}월 {date_expr[2]}일'
                event.time_normalized = date_expr
            else:
                event.time_span = time_surface
                # 상대 시간 표현은 기준 날짜가 있을 때만 절대 날짜로 해결
                if time_surface in ('내일', '모레', '어제', '오늘'):
                    event.time_normalized = self._resolve_relative_time(time_surface, base_date)
        else:
            date_expr = self._parse_date_expr(sentence)
            if date_expr is not None:
                event.time_span = f'{date_expr[1]}월 {date_expr[2]}일'
                event.time_normalized = date_expr
            else:
                for tw in self.TIME_WORDS:
                    if tw in sentence:
                        start = sentence.find(tw)
                        event.time_span = sentence[start:start + len(tw)]
                        # 상대 시간 표현은 기준 날짜가 있을 때만 절대 날짜로 해결
                        if tw in ('내일', '모레', '어제', '오늘'):
                            event.time_normalized = self._resolve_relative_time(tw, base_date)
                        break

        # 조건: 형태소 분석기의 조건 표현 우선, 없으면 기존 휴리스틱 사용
        condition = None
        if morph_result.condition_expressions:
            condition = morph_result.condition_expressions[0]
        else:
            condition = self._extract_condition(sentence)
        if condition:
            event.condition_span = condition

        # 극성/양태: 형태소 분석기 결과 우선, 기존 휴리스틱은 백업으로 사용
        morph_result = self.morph.analyze(sentence)
        if morph_result.negation:
            event.polarity = 'negative'
        if morph_result.modality != 'unknown':
            event.modality = morph_result.modality
        else:
            self._classify_polarity_modality(sentence, event)

        # v4.5: NSMC 기반 polarity 분류로 극성 보완 (하이브리드: 규칙 + NSMC)
        # 규칙 기반 결과와 NSMC 모델 결과를 결합하여 더 신뢰도 높은 polarity 결정
        rule_polarity = event.polarity  # 규칙 기반 결과 보존
        try:
            nsmc_model = get_nsmc_model()
            nsmc_result = nsmc_model.classify(sentence)
            nsmc_label = nsmc_result['label']
            nsmc_conf = nsmc_result['confidence']

            # 하이브리드 로직:
            # 1. 규칙 기반과 NSMC가 일치하면 높은 확신도로 적용
            # 2. 일치하지 않으면 NSMC 결과는 참고만 하고 규칙 기반 우선 적용
            # 3. 규칙 기반이 unknown이면 NSMC 결과 적용 (낮은 확신도 감안)
            if rule_polarity != 'unknown' and rule_polarity == nsmc_label:
                # 둘 다 일치 → 높은 확신도
                event.polarity = rule_polarity
            elif rule_polarity == 'unknown':
                # 규칙 기반만 unknown → NSMC 결과 적용 (낮은 확신도 감안)
                event.polarity = nsmc_label
            # rule_polarity != 'unknown' and rule_polarity != nsmc_label:
            #   규칙 기반 우선 유지 (NSMC 정확도 제한으로 인해)
        except Exception:
            # NSMC 모델 실패 시 기존 규칙 기반 결과 유지
            pass

        # 신뢰도: 추출된 스팬이 많을수록 높음 (연구용 휴리스틱)
        filled = sum(1 for f in (event.predicate_span, event.actor_span,
                                 event.time_span, event.condition_span) if f)
        event.confidence = 'high' if filled >= 3 else ('medium' if filled >= 2 else 'low')

        # claim_status: 원문만으로는 확인할 수 없음 (운영 진실 인증 아님)
        event.claim_status = 'unknown'
        return event

    @staticmethod
    def _extract_predicate(sentence: str) -> Optional[str]:
        """한국어 동사/형용사 어미를 확장해 술어 후보를 추출."""
        # 문장 끝의 어미 패턴 우선 매칭
        for ending in MultiEventContextProbe.PREDICATE_ENDINGS:
            m = re.search(r'([가-힣]+' + re.escape(ending) + r')\s*$', sentence)
            if m:
                return m.group(1)
        # 어미가 없으면 마지막 동사 어휘 추출 (매우 단순화)
        m = re.search(r'([가-힣]+(다|요|ㅂ니다|습니다))', sentence)
        if m:
            return m.group(1)
        return None

    @staticmethod
    def _extract_actor(sentence: str) -> Optional[str]:
        """조사가 붙는 행위자 후보를 여러 패턴으로 추출."""
        patterns = [
            r'([가-힣A-Za-z0-9 ]{1,15})(?:가|이|는|은|께서)\s',
            r'([가-힣A-Za-z0-9 ]{1,15})(?:가|이|는|은|께서)$',
        ]
        for pat in patterns:
            m = re.search(pat, sentence)
            if m:
                actor = m.group(1).strip()
                if len(actor) >= 1:
                    return actor
        return None

    @staticmethod
    def _extract_condition(sentence: str) -> Optional[str]:
        """조건 표현을 추출."""
        for cond in MultiEventContextProbe.CONDITION_MARKERS:
            if cond in sentence:
                start = sentence.find(cond)
                return sentence[max(0, start - 15):start + len(cond)]
        return None

    def _classify_polarity_modality(self, sentence: str, event: EventSpan) -> None:
        """부정·계획·보고·소문 표식으로 극성과 양태를 분류."""
        # 부정 우선 확인
        if any(w in sentence for w in self.NEGATION_MARKERS):
            event.polarity = 'negative'

        # 양태 확인 (우선순위: report > rumor > plan > assertion)
        if any(w in sentence for w in self.REPORT_MARKERS):
            event.modality = 'report'
        elif any(w in sentence for w in self.RUMOR_MARKERS):
            event.modality = 'rumor'
        elif any(w in sentence for w in self.PLAN_MARKERS):
            event.modality = 'plan'
        else:
            event.modality = 'assertion'
            if event.polarity == 'unknown':
                event.polarity = 'positive'

    # ---- 내부: 사건 간 관계 ----------------------------------------------

    def _infer_relations(self, events: list[EventSpan], text: str) -> list[EventRelation]:
        relations: list[EventRelation] = []
        if len(events) < 2:
            return relations

        # 모순 탐지: 같은 행위자·시간을 갖는 사건이 서로 다른 술어를 가질 때
        for i in range(len(events)):
            for j in range(i + 1, len(events)):
                e1, e2 = events[i], events[j]
                same_actor = (e1.actor_span and e2.actor_span and
                              e1.actor_span == e2.actor_span)
                same_time = (e1.time_normalized and e2.time_normalized and
                             e1.time_normalized == e2.time_normalized)
                diff_pred = (e1.predicate_span and e2.predicate_span and
                             e1.predicate_span != e2.predicate_span)
                if (same_actor or same_time) and diff_pred:
                    relations.append(EventRelation(
                        e1.event_id, e2.event_id, 'contradicts',
                        confidence='medium'))
                    # 로그: 모순 발견

        # 단순 규칙: 시간 표현이 있으면 이전 관계, '수정'·'연기' 등 있으면 revises/contradicts
        for i in range(len(events) - 1):
            e1, e2 = events[i], events[i + 1]
            date_shift = None
            if e1.time_normalized and e2.time_normalized:
                d1 = self._day_of_year(e1.time_normalized[1], e1.time_normalized[2])
                d2 = self._day_of_year(e2.time_normalized[1], e2.time_normalized[2])
                if d1 is not None and d2 is not None:
                    date_shift = d2 - d1
                    relations.append(EventRelation(
                        e1.event_id, e2.event_id, 'before',
                        date_shift_days=date_shift, confidence='medium'))
            if any(w in e2.source_span for w in ('수정','변경','연기','미루다')):
                stated = self._parse_stated_shift_days(e2.source_span)
                relations.append(EventRelation(
                    e1.event_id, e2.event_id, 'revises',
                    date_shift_days=date_shift, stated_shift_days=stated,
                    confidence='medium'))
            if any(w in e2.source_span for w in ('라고 하다','전하다','보도')):
                relations.append(EventRelation(
                    e1.event_id, e2.event_id, 'reports', confidence='low'))

        return relations

    @staticmethod
    def _parse_stated_shift_days(sentence: str) -> Optional[int]:
        """원문이 주장한 연기/변경 일수 추출 (연구용 휴리스틱).

        '2월 15일' 같은 날짜 표현은 일수 주장으로 오탐하지 않도록
        'X월 Y일' 패턴을 먼저 제거한 뒤 검사한다.
        """
        cleaned = re.sub(r'\d{1,2}\s*월\s*\d{1,2}\s*일', ' ', sentence)
        m = re.search(r'(\d+)\s*일', cleaned)
        if m:
            return int(m.group(1))
        if '일주일' in cleaned:
            return 7
        if '이주일' in cleaned or '2주일' in cleaned:
            return 14
        if '한 달' in cleaned:
            return 30
        return None

    # ---- 내부: 유사도 및 동의어 유틸리티 --------------------------------

    @staticmethod
    def _char_ngrams(text: str, n: int = 2) -> set[str]:
        cleaned = ''.join(text.split())
        return {cleaned[i:i+n] for i in range(len(cleaned) - n + 1)} if len(cleaned) >= n else set(cleaned)

    @staticmethod
    def _ngram_overlap(a: str, b: str) -> float:
        na = MultiEventContextProbe._char_ngrams(a)
        nb = MultiEventContextProbe._char_ngrams(b)
        if not na or not nb:
            return 0.0
        return len(na & nb) / len(na | nb)

    @staticmethod
    def _normalize_kw(kw: str) -> str:
        """동의어 그룹의 대표어로 정규화 (연구용 휴리스틱)."""
        for group in MultiEventContextProbe.SYNONYM_GROUPS:
            if kw in group:
                return sorted(group)[0]
        return kw

    @staticmethod
    def _question_keywords(question: str) -> set[str]:
        """질문에서 의미 있는 핵심 어구를 추출 (조사 제거, 동의어 정규화)."""
        cleaned = re.sub(r'[가-힣]{1,3}(가|이|은|는|을|를|에|에서|에게|한테|와|과|으로|로서|까지|부터|만|도|나|든지)\s*', ' ', question)
        tokens = {t.strip() for t in cleaned.split() if len(t.strip()) >= 2}
        return {MultiEventContextProbe._normalize_kw(t) for t in tokens}

    # ---- 내부: 질문 표적 분리 --------------------------------------------

    def _select_question_target(self, question: str,
                                events: list[EventSpan]) -> QuestionTarget:
        target = QuestionTarget(target_event_id=None, requested_slot='unknown')

        # 요청 슬롯 추정
        slot_map = {
            '누구': 'who', '어떤 사람': 'who', '행위자': 'who',
            '언제': 'when', '시간': 'when', '기한': 'when', '마감': 'when',
            '어디': 'where', '장소': 'where',
            '무엇': 'what', '무엇을': 'what', '행동': 'what',
            '조건': 'condition',
            '상태': 'status', '확인': 'status',
        }
        for kw, slot in slot_map.items():
            if kw in question:
                target.requested_slot = slot
                break

        q_kw = self._question_keywords(question)

        # 표적 사건: 표면 중첩 + 문자 n-gram 유사도 + 동의어 + 대칭 표현
        # 점수가 0이면 해당 사건과 관련 없음 → 표적 미확인 (보류 대상)
        best_event = None
        best_score = 0.0
        for ev in events:
            score = 0.0
            src = ev.source_span or ''

            # (1) 표면 중첩: 행위자/술어/시간이 질문에 직접 등장
            if ev.actor_span and ev.actor_span in question:
                score += 2.0
            if ev.predicate_span and ev.predicate_span in question:
                score += 1.0
            if ev.time_span and ev.time_span in question:
                score += 1.0

            # (2) 문자 n-gram 유사도: 동의어/유사 표현을 부분적으로 포착
            score += 2.0 * self._ngram_overlap(question, src)

            # (3) 동의어 정규화 후 키워드 중첩
            src_kw = {MultiEventContextProbe._normalize_kw(t) for t in re.split(r'\s+', src) if len(t) >= 2}
            overlap_kw = q_kw & src_kw
            score += 1.5 * len(overlap_kw)

            # (4) 대칭 표현('그 계획', '이 사건' 등)은 단독으로 표적을 특정할 수 없음.
            # 표면 중첩이나 동의어 중첩이 있을 때만 약한 가산점.
            if any(a in question for a in self.ANAPHORA_KEYWORDS):
                has_direct_overlap = (
                    (ev.actor_span and ev.actor_span in question) or
                    (ev.predicate_span and ev.predicate_span in question) or
                    (ev.time_span and ev.time_span in question) or
                    bool(overlap_kw)
                )
                if has_direct_overlap:
                    score += 0.5

            if score > best_score:
                best_score = score
                best_event = ev.event_id

        target.target_event_id = best_event
        # 신뢰도: 최고 점수가 임계치 이상일 때만 medium, 그 외는 low/none
        # 대칭 표현만으로 점수가 올랐으면 low로 유지 (불확실성 명시)
        if best_score >= 3.0:
            target.confidence = 'medium'
        elif best_score > 0:
            target.confidence = 'low'
        else:
            target.confidence = 'none'
        return target

    # ---- 내부: 화자/출처 분리 --------------------------------------------

    def _separate_speakers(self, text: str) -> SpeakerInfo:
        info = SpeakerInfo()
        # 기록상 화자: '기록상', '문서에', '작성자' 등 근접 표현
        if any(w in text for w in ('기록상','문서상','작성자','기록에','문서에')):
            info.recorded_speaker = '문서 기록상 화자(미확정)'
        # 증언상 화자: '증언', '말하다', '전하다'
        if any(w in text for w in ('증언','말하다','전하다','주장','발언')):
            info.testified_speaker = '증언/출처상 화자(미확정)'
        info.verified_status = 'unverified'
        return info


__all__ = [
    'MultiEventContextProbe', 'ProbeResult', 'EventSpan', 'EventRelation',
    'QuestionTarget', 'SpeakerInfo', 'FailureLog',
]
