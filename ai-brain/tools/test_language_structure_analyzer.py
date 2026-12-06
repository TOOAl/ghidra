#!/usr/bin/env python3
"""언어 구조 분석기(LanguageStructureAnalyzer) 단위 테스트.

한국어와 영어 구조 차이 분석을 검증한다.
순수 Python 기반, 외부 라이브러리 미사용.
"""

import sys
from pathlib import Path
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from brain_engine.language_structure_analyzer import (
    LanguageStructureAnalyzer,
    LanguageStructureProfile,
    StructuralFeature,
    MorphologicalAnalyzer,
    get_language_structure_analyzer,
    get_morphological_analyzer,
)


class LanguageStructureAnalyzerTests(unittest.TestCase):
    """LanguageStructureAnalyzer 클래스 테스트"""

    def setUp(self):
        self.analyzer = LanguageStructureAnalyzer()

    def test_detect_language_korean(self):
        """한국어 감지"""
        result = self.analyzer.detect_language('안녕하세요')
        self.assertEqual(result, 'ko')

    def test_detect_language_english(self):
        """영어 감지"""
        result = self.analyzer.detect_language('Hello world')
        self.assertEqual(result, 'en')

    def test_detect_language_mixed(self):
        """혼합 텍스트 (한글 포함 시 한국어로 간주)"""
        result = self.analyzer.detect_language('Hello 안녕하세요')
        self.assertEqual(result, 'ko')

    def test_analyze_korean_basic(self):
        """한국어 기본 분석"""
        feature = self.analyzer.analyze_korean('이철수가 삼성전자에 입사했다.')
        self.assertEqual(feature.language, 'ko')
        self.assertIsInstance(feature.detected_particles, list)
        self.assertGreater(len(feature.detected_particles), 0)
        self.assertIn('가', feature.detected_particles)
        self.assertIn('에', feature.detected_particles)

    def test_analyze_korean_null_subject(self):
        """한국어 주어 생략 탐지"""
        feature = self.analyzer.analyze_korean('내일 회의를 엽니다.')
        # 주어가 없고 동사 어미가 있음
        self.assertTrue(feature.null_subject_detected)

    def test_analyze_korean_honorific(self):
        """한국어 경어체 탐지"""
        feature = self.analyzer.analyze_korean('선생님께서 오셨습니다.')
        self.assertTrue(feature.honorific_detected)

    def test_analyze_korean_double_negation(self):
        """한국어 이중 부정 탐지"""
        feature = self.analyzer.analyze_korean('안 오지 않다.')
        self.assertTrue(feature.double_negation_detected)

    def test_analyze_korean_question(self):
        """한국어 의문문 탐지"""
        feature = self.analyzer.analyze_korean('누가 왔습니까?')
        self.assertEqual(feature.sentence_type, 'question')

    def test_analyze_english_basic(self):
        """영어 기본 분석"""
        feature = self.analyzer.analyze_english('He is working at Samsung.')
        self.assertEqual(feature.language, 'en')
        self.assertGreater(len(feature.detected_endings), 0)
        self.assertIn('is', feature.detected_endings)

    def test_analyze_english_articles(self):
        """영어 관사 탐지"""
        feature = self.analyzer.analyze_english('The cat is on the mat.')
        self.assertIn('the', feature.detected_endings)

    def test_analyze_auto(self):
        """자동 언어 감지 분석"""
        ko_feature = self.analyzer.analyze('안녕하세요')
        self.assertEqual(ko_feature.language, 'ko')

        en_feature = self.analyzer.analyze('Hello world')
        self.assertEqual(en_feature.language, 'en')

    def test_get_profile_korean(self):
        """한국어 프로필"""
        profile = self.analyzer.get_profile('ko')
        self.assertEqual(profile.language, 'ko')
        self.assertEqual(profile.word_order, 'SOV')
        self.assertEqual(profile.morphology, 'agglutinative')
        self.assertTrue(profile.has_case_particles)
        self.assertTrue(profile.allows_null_subject)
        self.assertTrue(profile.allows_null_object)
        self.assertTrue(profile.has_honorifics)
        self.assertGreater(profile.typology_score, 0.0)

    def test_get_profile_english(self):
        """영어 프로필"""
        profile = self.analyzer.get_profile('en')
        self.assertEqual(profile.language, 'en')
        self.assertEqual(profile.word_order, 'SVO')
        self.assertEqual(profile.morphology, 'fusional')
        self.assertTrue(profile.has_articles)
        self.assertFalse(profile.has_case_particles)
        self.assertFalse(profile.allows_null_subject)
        self.assertEqual(profile.typology_score, 0.0)

    def test_get_structural_weight(self):
        """구조적 가중치"""
        ko_weight = self.analyzer.get_structural_weight('ko')
        en_weight = self.analyzer.get_structural_weight('en')
        self.assertGreater(ko_weight, en_weight)
        self.assertGreaterEqual(ko_weight, 1.0)
        self.assertEqual(en_weight, 1.0)

    def test_singleton(self):
        """싱글톤"""
        a1 = get_language_structure_analyzer()
        a2 = get_language_structure_analyzer()
        self.assertIs(a1, a2)


class StructuralFeatureTests(unittest.TestCase):
    """StructuralFeature 데이터 클래스 테스트"""

    def test_creation(self):
        """특성 생성"""
        feature = StructuralFeature(
            text='테스트',
            language='ko',
            confidence=0.8,
        )
        self.assertEqual(feature.text, '테스트')
        self.assertEqual(feature.language, 'ko')
        self.assertEqual(feature.confidence, 0.8)


class LanguageStructureProfileTests(unittest.TestCase):
    """LanguageStructureProfile 데이터 클래스 테스트"""

    def test_creation(self):
        """프로필 생성"""
        profile = LanguageStructureProfile(
            language='ko',
            word_order='SOV',
            morphology='agglutinative',
            has_articles=False,
            has_case_particles=True,
            allows_null_subject=True,
            allows_null_object=True,
            has_honorifics=True,
            has_grammatical_gender=False,
            typology_score=0.85,
        )
        self.assertEqual(profile.typology_score, 0.85)


class MorphologicalAnalyzerTests(unittest.TestCase):
    """개선된 형태소 분석기 테스트"""

    def setUp(self):
        self.analyzer = MorphologicalAnalyzer()

    def test_extract_stem_basic_particle(self):
        """기본 조사 제거"""
        result = self.analyzer.extract_stem('삼성전자에')
        self.assertEqual(result, '삼성전자')

    def test_extract_stem_basic_ending(self):
        """기본 어미 제거"""
        result = self.analyzer.extract_stem('삼성전자이다')
        # '이다' 어미 제거
        self.assertNotEqual(result, '삼성전자이다')

    def test_extract_stem_irregular_pattern(self):
        """불규칙 활용 패턴 처리"""
        # '했었다' → '했다' (이중 종결 정규화)
        result = self.analyzer.extract_stem('했었다')
        self.assertEqual(result, '했다')

    def test_extract_stem_compound(self):
        """합성어 분할"""
        # '삼성전자'는 사전에 있는 어근
        result = self.analyzer.extract_stem('삼성전자')
        self.assertEqual(result, '삼성전자')

    def test_extract_stem_same_root_different_particles(self):
        """다른 조사でも 같은 어근"""
        stem1 = self.analyzer.extract_stem('삼성전자가')
        stem2 = self.analyzer.extract_stem('삼성전자를')
        self.assertEqual(stem1, stem2)

    def test_extract_stem_english_word(self):
        """영어 단어는 원본 반환"""
        result = self.analyzer.extract_stem('Samsung')
        self.assertEqual(result, 'Samsung')

    def test_extract_stem_empty(self):
        """빈 문자열"""
        result = self.analyzer.extract_stem('')
        self.assertEqual(result, '')

    def test_stem_similarity_same_stem(self):
        """같은 어근이면 높은 유사도"""
        def sim_fn(w1, w2):
            return 0.3  # 원본 유사도는 낮게

        result = self.analyzer.stem_similarity(
            '삼성전자가', '삼성전자를', sim_fn
        )
        # 어근이 같으면 보정되어 0.85 이상
        self.assertGreaterEqual(result, 0.85)

    def test_stem_similarity_different_stems(self):
        """다른 어근이면 원본 유사도 유지"""
        def sim_fn(w1, w2):
            return 0.5

        result = self.analyzer.stem_similarity(
            '삼성전자', '현대차', sim_fn
        )
        self.assertEqual(result, 0.5)

    def test_is_valid_stem(self):
        """어근 유효성 검증"""
        self.assertTrue(self.analyzer.is_valid_stem('삼성전자'))
        self.assertFalse(self.analyzer.is_valid_stem('가'))  # 조사만
        self.assertFalse(self.analyzer.is_valid_stem(''))  # 빈 문자열

    def test_split_compound(self):
        """합성어 분할"""
        # 내부 메서드 테스트
        from brain_engine.language_structure_analyzer import _split_compound
        result = _split_compound('삼성전자')
        # '삼성' + '전자' 분할 시도
        self.assertIsInstance(result, list)
        self.assertGreaterEqual(len(result), 1)

    def test_get_morphological_analyzer_singleton(self):
        """싱글톤"""
        a1 = get_morphological_analyzer()
        a2 = get_morphological_analyzer()
        self.assertIs(a1, a2)


if __name__ == '__main__':
    unittest.main()