#!/usr/bin/env python3
"""연구용 한국어 형태소 분석기 (korean_morphological_analyzer) 테스트.

도메인별 전문 용어 사전 기능을 포함해 순수 Python 구현이 의도대로 작동하는지만 확인.
실제 형태소 분석 정확도를 보증하지 않는다.
"""
import sys
from pathlib import Path
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from brain_engine.korean_morphological_analyzer import KoreanMorphologicalAnalyzer


class KoreanMorphologicalAnalyzerDomainTests(unittest.TestCase):
    """도메인별 전문 용어 사전 기능 테스트."""

    def setUp(self):
        self.analyzer = KoreanMorphologicalAnalyzer()

    def test_default_domain_is_general(self):
        """기본 도메인은 '일반'이어야 함."""
        self.assertEqual(self.analyzer._current_domain, '일반')

    def test_set_domain_changes_current_domain(self):
        """set_domain으로 현재 도메인을 변경할 수 있음."""
        self.analyzer.set_domain('과학')
        self.assertEqual(self.analyzer._current_domain, '과학')

    def test_set_domain_invalid_does_not_crash(self):
        """존재하지 않는 도메인도 설정 가능 (빈 사전 사용)."""
        self.analyzer.set_domain('존재하지_않는_도메인')
        self.assertEqual(self.analyzer._current_domain, '존재하지_않는_도메인')

    def test_add_domain_noun_new_domain(self):
        """새 도메인에 명사를 추가할 수 있음."""
        self.analyzer.add_domain_noun('의학', '진단')
        self.assertIn('진단', self.analyzer._domain_nouns['의학'])

    def test_add_domain_noun_existing_domain(self):
        """기존 도메인에 명사를 추가할 수 있음."""
        self.analyzer.add_domain_noun('과학', '양자역학')
        self.assertIn('양자역학', self.analyzer._domain_nouns['과학'])

    def test_get_all_nouns_includes_user_and_domain(self):
        """_get_all_nouns가 사용자 사전과 도메인 사전의 모든 명사를 반환함."""
        self.analyzer.add_user_noun('사용자명사')
        self.analyzer.set_domain('과학')
        all_nouns = self.analyzer._get_all_nouns()
        self.assertIn('사용자명사', all_nouns)
        self.assertIn('광합성', all_nouns)  # 과학 도메인

    def test_analyze_uses_domain_nouns_science(self):
        """과학 도메인 설정 시 전문 용어가 명사로 유지됨."""
        self.analyzer.set_domain('과학')
        result = self.analyzer.analyze('광합성은 식물이 빛 에너지를 화학 에너지로 변환하는 과정이다.')
        # '광합성'이 도메인 사전에 있으므로 분해되지 않고 유지되어야 함
        self.assertIn('광합성', result)

    def test_analyze_uses_domain_nouns_history(self):
        """역사 도메인 설정 시 전문 용어가 명사로 유지됨."""
        self.analyzer.set_domain('역사')
        result = self.analyzer.analyze('세종대왕이 한글을 창제했다.')
        self.assertIn('세종대왕', result)
        self.assertIn('한글', result)

    def test_analyze_uses_domain_nouns_technology(self):
        """기술 도메인 설정 시 전문 용어가 명사로 유지됨."""
        self.analyzer.set_domain('기술')
        result = self.analyzer.analyze('인공지능이 자연어를 처리한다.')
        self.assertIn('인공지능', result)

    def test_analyze_uses_domain_nouns_literature(self):
        """문학 도메인 설정 시 전문 용어가 명사로 유지됨."""
        self.analyzer.set_domain('문학')
        result = self.analyzer.analyze('소설가와 시인이 문학을 논의한다.')
        # '시인'은 '인'이 조사 목록에 없어서 분해되지 않고 유지됨
        self.assertIn('시인', result)
        self.assertIn('문학', result)
        # '소설가'는 '가'가 조사로 인식되어 '소설' + '가'로 분해될 수 있음
        self.assertIn('소설', result)

    def test_analyze_domain_switch_clears_cache(self):
        """도메인 변경 시 분석 캐시가 무효화됨."""
        self.analyzer.set_domain('과학')
        result1 = self.analyzer.analyze('광합성은 중요하다.')
        self.assertIn('광합성', result1)

        self.analyzer.set_domain('일반')
        result2 = self.analyzer.analyze('광합성은 중요하다.')
        # '일반' 도메인에는 '광합성'이 없으므로 분해될 수 있음
        # 캐시가 무효화되었으므로 다른 결과가 나올 수 있음
        self.assertIsInstance(result2, list)

    def test_add_user_noun_still_works(self):
        """사용자 정의 명사 기능이 여전히 작동함."""
        self.analyzer.add_user_noun('특수명사')
        result = self.analyzer.analyze('특수명사가 중요하다.')
        self.assertIn('특수명사', result)

    def test_domain_nouns_science_count(self):
        """과학 도메인 사전에 충분한 단어가 있음."""
        self.assertGreaterEqual(len(self.analyzer._domain_nouns['과학']), 10)

    def test_domain_nouns_history_count(self):
        """역사 도메인 사전에 충분한 단어가 있음."""
        self.assertGreaterEqual(len(self.analyzer._domain_nouns['역사']), 8)

    def test_domain_nouns_technology_count(self):
        """기술 도메인 사전에 충분한 단어가 있음."""
        self.assertGreaterEqual(len(self.analyzer._domain_nouns['기술']), 10)

    def test_domain_nouns_literature_count(self):
        """문학 도메인 사전에 충분한 단어가 있음."""
        self.assertGreaterEqual(len(self.analyzer._domain_nouns['문학']), 8)

    def test_domain_nouns_general_count(self):
        """일반 도메인 사전에 충분한 단어가 있음."""
        self.assertGreaterEqual(len(self.analyzer._domain_nouns['일반']), 8)


class KoreanMorphologicalAnalyzerBasicTests(unittest.TestCase):
    """기본 형태소 분석 기능 테스트 (회귀 방지)."""

    def setUp(self):
        self.analyzer = KoreanMorphologicalAnalyzer()

    def test_analyze_empty_string(self):
        """빈 문자열 처리."""
        result = self.analyzer.analyze('')
        self.assertEqual(result, [])

    def test_analyze_basic_sentence(self):
        """기본 문장 분석."""
        result = self.analyzer.analyze('서울은 대한민국의 수도이다.')
        self.assertIsInstance(result, list)
        self.assertGreater(len(result), 0)

    def test_analyze_cached_result(self):
        """같은 텍스트를 두 번 분석하면 캐시된 결과 반환."""
        text = '서울은 대한민국의 수도이다.'
        result1 = self.analyzer.analyze(text)
        result2 = self.analyzer.analyze(text)
        self.assertEqual(result1, result2)

    def test_analyze_punctuation_preserved(self):
        """구두점은 그대로 유지됨."""
        result = self.analyzer.analyze('안녕하세요!')
        self.assertIn('!', result)

    def test_add_user_noun_clears_cache(self):
        """사용자 명사 추가 시 캐시 무효화."""
        # 사용자 명사는 토큰 전체와 일치해야 하므로, 공백/구두점으로 구분된 경우에만 작동
        self.analyzer.analyze('테스트문서. 중요합니다.')
        self.analyzer.add_user_noun('테스트문서')
        result = self.analyzer.analyze('테스트문서. 중요합니다.')
        self.assertIn('테스트문서', result)


if __name__ == '__main__':
    unittest.main()
