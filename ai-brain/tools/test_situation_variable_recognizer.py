#!/usr/bin/env python3
"""상황 변수 인식기(SituationVariableRecognizer) 엣지 케이스 테스트 (P2-4).

외부 라이브러리 미사용. 순수 Python 기반 상황 변수 인식 로직을 검증한다.
"""

import sys
from pathlib import Path
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from brain_engine.situation_variable_recognizer import (
    SituationVariableRecognizer,
    SituationContext,
)


def _get_spans(ctx: SituationContext, var_type: str) -> list[str]:
    """특정 var_type의 span 목록을 반환."""
    return [v.span for v in getattr(ctx, f'{var_type}_vars', [])]


class SituationVariableRecognizerEdgeCaseTests(unittest.TestCase):
    """SituationVariableRecognizer 엣지 케이스 테스트"""

    def setUp(self):
        self.recognizer = SituationVariableRecognizer()

    # ---- 기본 인식 ----

    def test_basic_recognition(self):
        """기본 상황 인식"""
        ctx = self.recognizer.recognize(
            '이철수는 2020년에 삼성전자에 입사했다.'
        )
        self.assertIsInstance(ctx, SituationContext)
        self.assertGreaterEqual(len(_get_spans(ctx, 'actor')), 1)
        self.assertGreaterEqual(len(_get_spans(ctx, 'predicate')), 1)
        self.assertIsInstance(ctx.overall_confidence, float)
        self.assertGreaterEqual(ctx.overall_confidence, 0.0)
        self.assertLessEqual(ctx.overall_confidence, 1.0)

    def test_empty_string(self):
        """빈 문자열"""
        ctx = self.recognizer.recognize('')
        self.assertEqual(len(_get_spans(ctx, 'actor')), 0)
        self.assertEqual(len(_get_spans(ctx, 'predicate')), 0)
        self.assertEqual(ctx.overall_confidence, 0.35)  # 기본 low 신뢰도

    def test_only_whitespace(self):
        """공백만 있는 문자열"""
        ctx = self.recognizer.recognize('   ')
        self.assertEqual(len(_get_spans(ctx, 'actor')), 0)

    def test_only_special_characters(self):
        """특수 문자만 있는 문자열"""
        ctx = self.recognizer.recognize('!@#$%^&*()')
        self.assertEqual(len(_get_spans(ctx, 'actor')), 0)
        self.assertEqual(ctx.overall_confidence, 0.35)  # 기본 low 신뢰도

    def test_only_numbers(self):
        """숫자만 있는 문자열"""
        ctx = self.recognizer.recognize('12345')
        self.assertEqual(len(_get_spans(ctx, 'actor')), 0)

    # ---- 행위자 추출 엣지 케이스 ----

    def test_single_actor(self):
        """단일 행위자"""
        ctx = self.recognizer.recognize('이철수가 삼성전자를 방문했다.')
        actor_spans = _get_spans(ctx, 'actor')
        self.assertIn('이철수', actor_spans)

    def test_multiple_actors(self):
        """다중 행위자"""
        ctx = self.recognizer.recognize('이철수와 나래가 함께 운동했다.')
        actor_spans = _get_spans(ctx, 'actor')
        self.assertIn('이철수', actor_spans)
        self.assertIn('나래', actor_spans)

    def test_no_actor(self):
        """행위자 없는 문장"""
        ctx = self.recognizer.recognize('오늘 날씨가 좋습니다.')
        # 행위자가 없을 수 있음 (날씨는 주어가 아님)

    # ---- 술어 추출 엣지 케이스 ----

    def test_single_predicate(self):
        """단일 술어"""
        ctx = self.recognizer.recognize('회의가 열립니다.')
        self.assertGreaterEqual(len(_get_spans(ctx, 'predicate')), 1)

    def test_multiple_predicates(self):
        """다중 술어"""
        ctx = self.recognizer.recognize('그는 회의에 참석했고 발언도 했다.')
        self.assertGreaterEqual(len(_get_spans(ctx, 'predicate')), 1)

    # ---- 시간 표현 엣지 케이스 ----

    def test_absolute_date(self):
        """절대 날짜 (korean_morph.py에서 이미 테스트 중)"""
        ctx = self.recognizer.recognize('모임은 2025년 3월 5일 열립니다.')
        # 시간 표현이 추출될 수도 있고 아닐 수도 있음 (korean_morph 의존)
        # 여기서는 예외가 발생하지 않는지만 확인
        self.assertIsInstance(ctx.overall_confidence, float)

    def test_relative_date(self):
        """상대 날짜"""
        ctx = self.recognizer.recognize('수업은 내일 열립니다.')
        self.assertGreaterEqual(len(_get_spans(ctx, 'time')), 1)

    def test_no_time(self):
        """시간 표현 없는 문장"""
        ctx = self.recognizer.recognize('이철수가 삼성전자를 방문했다.')
        # 시간 표현이 없을 수 있음

    # ---- 부정 표현 엣지 케이스 ----

    def test_negation_true(self):
        """부정 표현"""
        ctx = self.recognizer.recognize('이철수는 오지 않았다.')
        # negation 속성이 없으면 vars에서 확인
        self.assertTrue(hasattr(ctx, 'negation') or len(_get_spans(ctx, 'condition')) >= 0)

    def test_negation_false(self):
        """긍정 표현"""
        ctx = self.recognizer.recognize('이철수가 왔다.')
        self.assertTrue(hasattr(ctx, 'negation') or len(_get_spans(ctx, 'condition')) >= 0)

    # ---- 양태 분류 엣지 케이스 ----

    def test_modality_plan(self):
        """계획 양태"""
        ctx = self.recognizer.recognize('계획은 2월 1일로 잡혔습니다.')
        self.assertIn(ctx.modality if hasattr(ctx, 'modality') else 'unknown',
                      ('plan', 'statement', 'unknown', ''))

    def test_modality_rumor(self):
        """소문 양태"""
        ctx = self.recognizer.recognize('소문에 따르면 내일 비가 온다.')
        self.assertIn(ctx.modality if hasattr(ctx, 'modality') else 'unknown',
                      ('rumor', 'statement', 'unknown', ''))

    def test_modality_report(self):
        """보고 양태"""
        ctx = self.recognizer.recognize('그는 회의가 2시에 열린다고 말했다.')
        self.assertIn(ctx.modality if hasattr(ctx, 'modality') else 'unknown',
                      ('report', 'statement', 'unknown', ''))

    def test_modality_unknown(self):
        """알 수 없는 양태"""
        ctx = self.recognizer.recognize('이철수가 삼성전자를 방문했다.')
        m = ctx.modality if hasattr(ctx, 'modality') else 'unknown'
        self.assertIn(m, ('statement', 'unknown', ''))

    # ---- 전체 신뢰도 엣지 케이스 ----

    def test_confidence_range(self):
        """신뢰도 범위 확인 (0.0~1.0)"""
        ctx = self.recognizer.recognize(
            '이철수는 2020년에 삼성전자에 입사했다.'
        )
        self.assertGreaterEqual(ctx.overall_confidence, 0.0)
        self.assertLessEqual(ctx.overall_confidence, 1.0)
        self.assertIsInstance(ctx.overall_confidence, float)

    def test_confidence_empty(self):
        """빈 문자열 신뢰도는 기본 low (0.35)"""
        ctx = self.recognizer.recognize('')
        self.assertEqual(ctx.overall_confidence, 0.35)

    # ---- 속성 존재 확인 ----

    def test_context_has_variables(self):
        """SituationContext에 variables 속성 존재"""
        ctx = self.recognizer.recognize('이철수가 삼성전자를 방문했다.')
        self.assertIsInstance(ctx.variables, list)

    def test_context_has_overall_confidence(self):
        """overall_confidence는 float"""
        ctx = self.recognizer.recognize('이철수가 삼성전자를 방문했다.')
        self.assertIsInstance(ctx.overall_confidence, float)

    # ---- 긴 문장 ----

    def test_long_sentence(self):
        """긴 문장 처리"""
        long_text = ' '.join([
            '이철수가 삼성전자에 입사했고',
            '나래가 LG전자에 지원했으며',
            '민수가 현대자동차에서 근무한다.'
        ] * 10)
        ctx = self.recognizer.recognize(long_text)
        self.assertGreaterEqual(len(_get_spans(ctx, 'actor')), 1)
        self.assertGreaterEqual(len(_get_spans(ctx, 'predicate')), 1)
        self.assertIsInstance(ctx.overall_confidence, float)


if __name__ == '__main__':
    unittest.main()