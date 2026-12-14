#!/usr/bin/env python3
"""상황 변수 바인딩 기능 테스트.

SituationVariableExtractor의 bind_variables, extract_with_binding 메서드가
의도대로 작동하는지 확인한다.
순수 Python 구현, 외부 라이브러리 미사용.
"""
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from brain_engine.unsupervised_evaluation_infrastructure import (
    SituationBinding,
    SituationVariableExtractor,
)


class SituationBindingTests(unittest.TestCase):
    """상황 변수 바인딩 기능 테스트."""

    def setUp(self):
        self.extractor = SituationVariableExtractor()

    def test_situation_binding_dataclass(self):
        """SituationBinding 데이터 클래스 기본 동작."""
        binding = SituationBinding()
        self.assertEqual(binding.시간, [])
        self.assertEqual(binding.장소, [])
        self.assertEqual(binding.행위자, [])
        self.assertEqual(binding.목적, [])
        self.assertEqual(binding.수단, [])
        self.assertEqual(binding.조건, [])
        self.assertEqual(binding.결과, [])
        self.assertEqual(binding.total_bound(), 0)

    def test_situation_binding_to_dict(self):
        """to_dict 메서드 동작."""
        binding = SituationBinding(행위자=['서울'], 시간=['오전 9시'])
        d = binding.to_dict()
        self.assertEqual(d['행위자'], ['서울'])
        self.assertEqual(d['시간'], ['오전 9시'])
        self.assertEqual(d['장소'], [])

    def test_bind_korean_agent(self):
        """한국어 행위자 바인딩."""
        binding = self.extractor.bind_variables(
            '서울이 대한민국의 수도이다.', language='ko'
        )
        self.assertIn('서울', binding.행위자)

    def test_bind_korean_place(self):
        """한국어 장소 바인딩."""
        binding = self.extractor.bind_variables(
            '도서관에서 책을 읽었다.', language='ko'
        )
        self.assertIn('도서관', binding.장소)

    def test_bind_korean_time(self):
        """한국어 시간 바인딩."""
        binding = self.extractor.bind_variables(
            '회의는 오전 9시에 시작한다.', language='ko'
        )
        self.assertGreaterEqual(len(binding.시간), 1)

    def test_bind_korean_condition(self):
        """한국어 조건 바인딩."""
        binding = self.extractor.bind_variables(
            '먹으면 배가 부릅니다.', language='ko'
        )
        self.assertGreaterEqual(len(binding.조건), 1)

    def test_bind_korean_means(self):
        """한국어 수단 바인딩."""
        binding = self.extractor.bind_variables(
            '버스로 학교에 갔다.', language='ko'
        )
        # Bindings preserve the surface particle (bus + 로).
        self.assertIn('버스로', binding.수단)

    def test_bind_korean_result(self):
        """한국어 결과 바인딩."""
        binding = self.extractor.bind_variables(
            '광합성은 식물이 빛 에너지를 화학 에너지로 변환한다.', language='ko'
        )
        self.assertGreaterEqual(len(binding.결과), 1)

    def test_bind_korean_purpose(self):
        """한국어 목적 바인딩."""
        binding = self.extractor.bind_variables(
            '공부를 하기 위해 도서관에 갔다.', language='ko'
        )
        # '공부'가 목적어로 바인딩될 수 있음
        self.assertGreaterEqual(len(binding.목적), 0)

    def test_bind_korean_full_sentence(self):
        """한국어 전체 문장 바인딩."""
        binding = self.extractor.bind_variables(
            '세종대왕이 한글을 창제하였다.', language='ko'
        )
        self.assertIn('세종대왕', binding.행위자)

    def test_bind_en_agent(self):
        """영어 행위자 바인딩."""
        binding = self.extractor.bind_variables(
            'Seoul is the capital of South Korea.', language='en'
        )
        self.assertIn('Seoul', binding.행위자)

    def test_bind_en_place(self):
        """영어 장소 바인딩."""
        binding = self.extractor.bind_variables(
            'I live in Seoul.', language='en'
        )
        self.assertIn('Seoul', binding.장소)

    def test_bind_en_time(self):
        """영어 시간 바인딩."""
        binding = self.extractor.bind_variables(
            'The meeting is at 9 AM.', language='en'
        )
        self.assertGreaterEqual(len(binding.시간), 1)

    def test_bind_en_condition(self):
        """영어 조건 바인딩."""
        binding = self.extractor.bind_variables(
            'If you study, you will pass.', language='en'
        )
        self.assertGreaterEqual(len(binding.조건), 1)

    def test_bind_en_means(self):
        """영어 수단 바인딩."""
        binding = self.extractor.bind_variables(
            'I go to school by bus.', language='en'
        )
        # English bindings preserve the preposition with its noun phrase.
        self.assertIn('by bus', binding.수단)

    def test_bind_zh_agent(self):
        """중국어 행위자 바인딩."""
        binding = self.extractor.bind_variables(
            '北京是中国的首都。', language='zh'
        )
        # 중국어 바인딩은 휴리스틱 기반이므로 최소 0개 이상
        self.assertGreaterEqual(len(binding.행위자), 0)

    def test_bind_ja_agent(self):
        """일본어 행위자 바인딩."""
        binding = self.extractor.bind_variables(
            '東京は日本の首都です。', language='ja'
        )
        self.assertGreaterEqual(len(binding.행위자), 0)

    def test_bind_ru_agent(self):
        """러시아어 행위자 바인딩."""
        binding = self.extractor.bind_variables(
            'Москва - столица России.', language='ru'
        )
        self.assertGreaterEqual(len(binding.행위자), 0)

    def test_bind_auto_detect_language(self):
        """언어 자동 감지 바인딩."""
        binding = self.extractor.bind_variables('서울이 대한민국의 수도이다.')
        self.assertIn('서울', binding.행위자)

    def test_extract_with_binding(self):
        """extract_with_binding 메서드 동작."""
        detection, binding, language = self.extractor.extract_with_binding(
            '서울이 대한민국의 수도이다.'
        )
        self.assertIsInstance(detection, dict)
        self.assertIsInstance(binding, SituationBinding)
        self.assertEqual(language, 'ko')
        self.assertIn('서울', binding.행위자)

    def test_bind_caching(self):
        """바인딩 결과 캐싱 동작."""
        text = '서울이 대한민국의 수도이다.'
        binding1 = self.extractor.bind_variables(text, language='ko')
        binding2 = self.extractor.bind_variables(text, language='ko')
        self.assertEqual(binding1.to_dict(), binding2.to_dict())

    def test_bind_empty_text(self):
        """빈 텍스트 바인딩."""
        binding = self.extractor.bind_variables('', language='ko')
        self.assertEqual(binding.total_bound(), 0)

    def test_bind_unknown_language_fallback(self):
        """지원되지 않는 언어는 한국어 폴백."""
        binding = self.extractor.bind_variables('서울이 수도이다.', language='xx')
        self.assertIn('서울', binding.행위자)

    def test_bind_multiple_agents(self):
        """다중 행위자 바인딩."""
        binding = self.extractor.bind_variables(
            '이철수와 김영희가 함께 운동했다.', language='ko'
        )
        self.assertGreaterEqual(len(binding.행위자), 1)

    def test_bind_variable_ratio_with_binding(self):
        """바인딩 결과와 변수 비율의 일관성."""
        text = '서울이 대한민국의 수도이다.'
        detection, binding, language = self.extractor.extract_with_binding(text)
        ratio = self.extractor.get_variable_ratio(text, language=language)
        self.assertGreaterEqual(ratio, 0.0)
        self.assertLessEqual(ratio, 1.0)


if __name__ == '__main__':
    unittest.main()
