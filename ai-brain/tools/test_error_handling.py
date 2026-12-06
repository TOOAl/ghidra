#!/usr/bin/env python3
"""에러 핸들링 및 예외 상황 테스트 (P2-5).

외부 라이브러리 미사용. 순수 Python으로 예외 상황과 에지 케이스를 검증한다.
"""

import sys
from pathlib import Path
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from brain_engine.long_term_dependency_tracker import (
    LongTermDependencyTracker,
    get_entity_normalizer,
)
from brain_engine.situation_variable_recognizer import SituationVariableRecognizer


class ErrorHandlingTests(unittest.TestCase):
    """에러 핸들링 및 예외 상황 테스트"""

    def setUp(self):
        self.tracker = LongTermDependencyTracker()
        self.recognizer = SituationVariableRecognizer()
        self.normalizer = get_entity_normalizer()

    # ---- LongTermDependencyTracker 예외 상황 ----

    def test_track_document_empty_text(self):
        """빈 텍스트로 문서 추적"""
        result = self.tracker.track_document(text='', document_id='empty_doc')
        self.assertIsNotNone(result)
        self.assertIsInstance(result.overall_confidence, float)

    def test_track_document_special_chars(self):
        """특수 문자만 있는 텍스트"""
        result = self.tracker.track_document(text='!@#$%', document_id='special_doc')
        self.assertIsNotNone(result)
        self.assertIsInstance(result.overall_confidence, float)

    def test_track_document_very_long(self):
        """매우 긴 텍스트"""
        long_text = '이철수가 삼성전자에 입사했다. ' * 1000
        result = self.tracker.track_document(text=long_text, document_id='long_doc')
        self.assertIsNotNone(result)
        self.assertIsInstance(result.overall_confidence, float)

    def test_track_document_same_id_twice(self):
        """같은 document_id로 두 번 추적"""
        result1 = self.tracker.track_document(text='테스트 문서입니다.', document_id='dup_doc')
        result2 = self.tracker.track_document(text='두 번째 문서입니다.', document_id='dup_doc')
        self.assertIsNotNone(result1)
        self.assertIsNotNone(result2)

    def test_track_document_unicode(self):
        """유니코드 텍스트 (이모지 등)"""
        result = self.tracker.track_document(
            text='이철수😀가 삼성전자🏢에 입사했다.',
            document_id='unicode_doc',
        )
        self.assertIsNotNone(result)
        self.assertIsInstance(result.overall_confidence, float)

    # ---- EntityNormalizer 예외 상황 ----

    def test_normalize_none(self):
        """None 입력 처리 (빈 문자열 반환)"""
        result = self.normalizer.normalize(None)
        self.assertEqual(result, '')

    def test_normalize_very_long_entity(self):
        """매우 긴 개체명"""
        long_name = '삼성전자' * 100
        result = self.normalizer.normalize(long_name)
        self.assertIsInstance(result, str)

    def test_normalize_mixed_script(self):
        """혼합 문서 (한글 + 영어 + 숫자)"""
        result = self.normalizer.normalize('삼성전자 Samsung Electronics 001')
        self.assertIsInstance(result, str)

    def test_are_same_entity_empty(self):
        """빈 문자열 두 개 비교"""
        self.assertTrue(self.normalizer.are_same_entity('', ''))
        self.assertFalse(self.normalizer.are_same_entity('', '삼성'))

    def test_are_same_entity_none(self):
        """None 입력 비교"""
        self.assertFalse(self.normalizer.are_same_entity(None, '삼성'))

    # ---- SituationVariableRecognizer 예외 상황 ----

    def test_recognize_empty_text(self):
        """빈 텍스트 인식"""
        ctx = self.recognizer.recognize('')
        self.assertIsInstance(ctx.overall_confidence, float)

    def test_recognize_special_chars(self):
        """특수 문자만 있는 텍스트"""
        ctx = self.recognizer.recognize('!@#$%^&*()')
        self.assertIsInstance(ctx.overall_confidence, float)

    def test_recognize_very_long_text(self):
        """매우 긴 텍스트"""
        long_text = '이철수가 삼성전자에 입사했다. ' * 500
        ctx = self.recognizer.recognize(long_text)
        self.assertIsInstance(ctx.overall_confidence, float)
        self.assertGreaterEqual(ctx.overall_confidence, 0.0)
        self.assertLessEqual(ctx.overall_confidence, 1.0)

    def test_recognize_unicode(self):
        """유니코드 텍스트"""
        ctx = self.recognizer.recognize('이철수😀가 삼성전자🏢에 입사했다.')
        self.assertIsInstance(ctx.overall_confidence, float)

    # ---- 전체 신뢰도 float 타입 일관성 ----

    def test_overall_confidence_is_float(self):
        """overall_confidence가 항상 float 타입인지 확인"""
        result = self.tracker.track_document(
            text='테스트 문서입니다.', document_id='conf_test'
        )
        self.assertIsInstance(result.overall_confidence, float)

        ctx = self.recognizer.recognize('테스트 문서입니다.')
        self.assertIsInstance(ctx.overall_confidence, float)


if __name__ == '__main__':
    unittest.main()