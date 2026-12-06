#!/usr/bin/env python3
"""엔티티 정규화(EntityNormalizer) 단위 테스트 (P2-3).

외부 라이브러리 미사용. 순수 Python으로 구현된 엔티티 정규화 로직을 검증한다.
"""

import sys
from pathlib import Path
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from brain_engine.long_term_dependency_tracker import get_entity_normalizer


class EntityNormalizerTests(unittest.TestCase):
    """EntityNormalizer 클래스 테스트"""

    def setUp(self):
        self.normalizer = get_entity_normalizer()

    # ---- 접두사 제거 ----

    def test_remove_prefix_jusikhoesa(self):
        """'주식회사 ' 접두사 제거"""
        self.assertEqual(
            self.normalizer.normalize('주식회사 삼성전자'),
            '삼성',
        )

    def test_remove_prefix_jusikhoesa_space(self):
        """'㈜ ' 접두사 제거 (공백 포함)"""
        self.assertEqual(
            self.normalizer.normalize('㈜ 삼성전자'),
            '삼성',
        )

    def test_remove_prefix_jusikhoesa_direct(self):
        """'㈜' 접두사 제거 (공백 없음)"""
        self.assertEqual(
            self.normalizer.normalize('㈜삼성전자'),
            '삼성',
        )

    def test_remove_prefix_yuhanhoesa(self):
        """'유한회사 ' 접두사 제거"""
        self.assertEqual(
            self.normalizer.normalize('유한회사 LG전자'),
            'LG',
        )

    def test_remove_prefix_jaedanbeopin(self):
        """'재단법인 ' 접두사 제거"""
        self.assertEqual(
            self.normalizer.normalize('재단법인 아름다운재단'),
            '아름다운재단',
        )

    # ---- 접미사 제거 ----

    def test_remove_suffix_researcher(self):
        """'연구원' 접미사 처리"""
        self.assertEqual(
            self.normalizer.normalize('삼성전자 연구원'),
            '삼성',
        )

    def test_remove_suffix_center(self):
        """'연구소' 접미사 처리"""
        self.assertEqual(
            self.normalizer.normalize('삼성전자 연구소'),
            '삼성',
        )

    # ---- 약칭 매핑 ----

    def test_abbreviation_samsung_electronics(self):
        """삼성전자 → 삼성"""
        self.assertEqual(
            self.normalizer.normalize('삼성전자'),
            '삼성',
        )

    def test_abbreviation_LG_electronics(self):
        """LG전자 → LG"""
        self.assertEqual(
            self.normalizer.normalize('LG전자'),
            'LG',
        )

    def test_abbreviation_hyundai_motor(self):
        """현대자동차 → 현대자동차 (현대모비스와 별도 법인, 자체 매핑)"""
        self.assertEqual(
            self.normalizer.normalize('현대자동차'),
            '현대자동차',
        )

    def test_abbreviation_hyundai_mobis(self):
        """현대모비스 → 현대모비스 (현대자동차와 별도 법인, 자체 매핑)"""
        self.assertEqual(
            self.normalizer.normalize('현대모비스'),
            '현대모비스',
        )

    def test_abbreviation_seoul_national_university(self):
        """서울대학교 → 서울국립대학교"""
        self.assertEqual(
            self.normalizer.normalize('서울대학교'),
            '서울국립대학교',
        )

    def test_abbreviation_seoul_univ(self):
        """서울대 → 서울국립대학교"""
        self.assertEqual(
            self.normalizer.normalize('서울대'),
            '서울국립대학교',
        )

    def test_abbreviation_yonsei_university(self):
        """연세대학교 → 연세대"""
        self.assertEqual(
            self.normalizer.normalize('연세대학교'),
            '연세대',
        )

    def test_abbreviation_korea_university(self):
        """고려대학교 → 고려대"""
        self.assertEqual(
            self.normalizer.normalize('고려대학교'),
            '고려대',
        )

    def test_abbreviation_constitutional_court(self):
        """헌법재판소 → 헌법재판소"""
        self.assertEqual(
            self.normalizer.normalize('헌법재판소'),
            '헌법재판소',
        )

    def test_abbreviation_heonjae(self):
        """헌재 → 헌법재판소"""
        self.assertEqual(
            self.normalizer.normalize('헌재'),
            '헌법재판소',
        )

    def test_abbreviation_daehanminguk_heonjae(self):
        """대한민국 헌법재판소 → 헌법재판소"""
        self.assertEqual(
            self.normalizer.normalize('대한민국 헌법재판소'),
            '헌법재판소',
        )

    # ---- 동의어 그룹 ----

    def test_synonym_same_group(self):
        """동일 동의어 그룹 내 엔티티는 정규화 후 동일"""
        self.assertEqual(
            self.normalizer.normalize('국회'),
            self.normalizer.normalize('대한민국 국회'),
        )

    def test_synonym_different_group(self):
        """다른 동의어 그룹 엔티티는 정규화 후 다름"""
        self.assertNotEqual(
            self.normalizer.normalize('국회'),
            self.normalizer.normalize('대법원'),
        )

    # ---- are_same_entity ----

    def test_are_same_entity_same(self):
        """동일 엔티티는 True"""
        self.assertTrue(
            self.normalizer.are_same_entity('삼성전자', '삼성')
        )
        self.assertTrue(
            self.normalizer.are_same_entity('삼성전자', '삼성전자')
        )
        self.assertTrue(
            self.normalizer.are_same_entity('서울대학교', '서울대')
        )
        self.assertTrue(
            self.normalizer.are_same_entity('주식회사 삼성전자', '삼성전자')
        )
        self.assertTrue(
            self.normalizer.are_same_entity('대한민국 헌법재판소', '헌재')
        )

    def test_are_same_entity_different_company(self):
        """다른 회사는 False"""
        self.assertFalse(
            self.normalizer.are_same_entity('삼성', 'LG')
        )
        self.assertFalse(
            self.normalizer.are_same_entity('삼성전자', 'LG전자')
        )

    def test_are_same_entity_hyundai_motor_vs_mobis(self):
        """현대자동차와 현대모비스는 다른 법인 → False"""
        self.assertFalse(
            self.normalizer.are_same_entity('현대자동차', '현대모비스')
        )

    def test_are_same_entity_seoul_vs_korea_univ(self):
        """서울대와 고려대는 다른 대학 → False"""
        self.assertFalse(
            self.normalizer.are_same_entity('서울대학교', '고려대학교')
        )

    def test_are_same_entity_samsung_vs_LG(self):
        """삼성과 LG는 다른 회사 → False"""
        self.assertFalse(
            self.normalizer.are_same_entity('삼성', 'LG')
        )

    # ---- 빈 문자열 / 특수 문자 ----

    def test_empty_string(self):
        """빈 문자열 정규화"""
        self.assertEqual(self.normalizer.normalize(''), '')

    def test_single_character(self):
        """단일 문자"""
        result = self.normalizer.normalize('가')
        self.assertEqual(result, '가')


if __name__ == '__main__':
    unittest.main()