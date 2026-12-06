#!/usr/bin/env python3
"""다중 이벤트 맥락 프로브(MultiEventContextProbe) 단위 테스트 (P3-3: 코어 모듈 테스트).

외부 라이브러리 미사용. 순수 Python 기반 맥락 프로브 로직을 검증한다.
"""

import sys
from pathlib import Path
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from brain_engine.multi_event_context_probe import (
    MultiEventContextProbe,
    EventSpan,
    EventRelation,
    QuestionTarget,
    SpeakerInfo,
    FailureLog,
    ProbeResult,
)


class EventSpanTests(unittest.TestCase):
    """EventSpan 데이터 클래스 테스트"""

    def test_creation(self):
        """이벤트 스팬 생성"""
        span = EventSpan(
            event_id='e1',
            predicate_span='열다',
            actor_span='이철수',
            time_span='내일',
            polarity='positive',
            modality='plan',
            confidence='high',
        )
        self.assertEqual(span.event_id, 'e1')
        self.assertEqual(span.predicate_span, '열다')
        self.assertEqual(span.actor_span, '이철수')
        self.assertEqual(span.time_span, '내일')
        self.assertEqual(span.polarity, 'positive')
        self.assertEqual(span.modality, 'plan')
        self.assertEqual(span.confidence, 'high')


class ProbeResultTests(unittest.TestCase):
    """ProbeResult 데이터 클래스 테스트"""

    def test_creation(self):
        """프로브 결과 생성"""
        result = ProbeResult(
            events=[],
            relations=[],
            abstain=False,
            reason='',
        )
        self.assertEqual(len(result.events), 0)
        self.assertEqual(len(result.relations), 0)
        self.assertFalse(result.abstain)
        self.assertEqual(result.reason, '')


class MultiEventContextProbeTests(unittest.TestCase):
    """MultiEventContextProbe 클래스 테스트"""

    def setUp(self):
        self.probe = MultiEventContextProbe(seed=42)

    def test_initialization(self):
        """초기화"""
        self.assertEqual(self.probe.seed, 42)
        self.assertIsNotNone(self.probe.morph)

    def test_probe_basic(self):
        """기본 프로브"""
        result = self.probe.probe(
            text='이철수가 내일 회의를 열 계획입니다.',
            question='누가 회의를 열 것인가?',
        )
        self.assertIsInstance(result, ProbeResult)
        self.assertIsInstance(result.events, list)
        self.assertIsInstance(result.relations, list)
        self.assertIsInstance(result.question_target, QuestionTarget)
        self.assertIsInstance(result.speakers, SpeakerInfo)
        self.assertIsInstance(result.abstain, bool)
        self.assertIsInstance(result.reason, str)

    def test_probe_empty_text(self):
        """빈 텍스트"""
        result = self.probe.probe(
            text='',
            question='무엇인가?',
        )
        self.assertIsInstance(result, ProbeResult)

    def test_probe_no_events(self):
        """이벤트 없는 텍스트"""
        result = self.probe.probe(
            text='오늘 날씨가 좋습니다.',
            question='무엇인가?',
        )
        self.assertIsInstance(result, ProbeResult)

    def test_probe_with_time(self):
        """시간 정보 포함"""
        result = self.probe.probe(
            text='회의는 2024년 3월 15일에 열립니다.',
            question='회의는 언제인가?',
            conversation_time='2024-03-10',
        )
        self.assertIsInstance(result, ProbeResult)
        # 시간 이벤트가 있을 수도 있고 없을 수도 있음 (휴리스틱 기반)
        self.assertIsInstance(result.events, list)

    def test_deterministic_same_seed(self):
        """동일한 시드로 동일한 결과"""
        probe1 = MultiEventContextProbe(seed=42)
        probe2 = MultiEventContextProbe(seed=42)
        result1 = probe1.probe('이철수가 내일 회의를 엽니다.', '누가?')
        result2 = probe2.probe('이철수가 내일 회의를 엽니다.', '누가?')
        self.assertEqual(len(result1.events), len(result2.events))
        self.assertEqual(result1.abstain, result2.abstain)


if __name__ == '__main__':
    unittest.main()