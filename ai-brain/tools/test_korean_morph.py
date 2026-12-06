#!/usr/bin/env python3
"""연구용 한국어 형태소 분석기 테스트.

외부 라이브러리 미사용. 휴리스틱 기반 분석이 의도대로 작동하는지만 확인.
실제 형태소 분석 정확도를 보증하지 않는다.
"""
import sys
from pathlib import Path
import unittest
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from brain_engine.korean_morph import (
    KoreanMorphAnalyzer, MorphemeToken, MorphResult,
    decompose_char, compose_char, has_jong, ends_with_jong,
    PARTICLES, PREDICATE_ENDINGS, SYNONYM_GROUPS,
)
from brain_engine.accuracy_measurement import (
    ReviewerAnnotation, ProbeOutput, AccuracyMeasurement,
)


class KoreanMorphAnalyzerTests(unittest.TestCase):
    def setUp(self):
        self.analyzer = KoreanMorphAnalyzer()

    def test_decompose_compose_roundtrip(self):
        for ch in '가나다라마바사아자차카타파하':
            cho, jung, jong = decompose_char(ch)
            recomposed = compose_char(cho, jung, jong)
            self.assertEqual(recomposed, ch)

    def test_has_jong(self):
        self.assertTrue(has_jong('갑'))  # 종성 ㄱ
        self.assertFalse(has_jong('가'))  # 종성 없음
        self.assertTrue(has_jong('밥'))  # 종성 ㅂ

    def test_ends_with_jong(self):
        self.assertTrue(ends_with_jong('가람값'))  # 종성 ㅂ
        self.assertFalse(ends_with_jong('가라'))  # 종성 없음

    def test_analyze_basic_sentence(self):
        result = self.analyzer.analyze('가람가 도서관에서 독서 모임을 열었다.')
        self.assertIsInstance(result, MorphResult)
        self.assertGreaterEqual(len(result.actor_candidates), 1)
        self.assertGreaterEqual(len(result.predicate_candidates), 1)

    def test_actor_extraction(self):
        result = self.analyzer.analyze('가람가 도서관에 갔다.')
        self.assertIn('가람', result.actor_candidates)

        result = self.analyzer.analyze('나래가 운동을 했다.')
        self.assertIn('나래', result.actor_candidates)

    def test_predicate_extraction(self):
        result = self.analyzer.analyze('운동이 열립니다.')
        self.assertGreaterEqual(len(result.predicate_candidates), 1)

        result = self.analyzer.analyze('공부가 재밌어요.')
        self.assertGreaterEqual(len(result.predicate_candidates), 1)

    def test_time_extraction(self):
        result = self.analyzer.analyze('모임은 2월 15일 열립니다.')
        surfaces = {te.surface for te in result.time_expressions}
        self.assertIn('2월 15일', surfaces)
        # 절대 날짜는 normalized가 설정되어야 함
        absolute = [te for te in result.time_expressions if te.expr_type == 'absolute_date']
        self.assertGreaterEqual(len(absolute), 1)
        self.assertEqual(absolute[0].normalized, (2, 15))

        result = self.analyzer.analyze('수업은 내일 열립니다.')
        surfaces = {te.surface for te in result.time_expressions}
        self.assertIn('내일', surfaces)

    def test_condition_extraction(self):
        result = self.analyzer.analyze('먹으면 배가 부릅니다.')
        self.assertIn('으면', result.condition_expressions)

        result = self.analyzer.analyze('경우에 따라 달라진다.')
        self.assertIn('경우', result.condition_expressions)

    def test_negation_detection(self):
        result = self.analyzer.analyze('가람가 안 온다.')
        self.assertTrue(result.negation)

        result = self.analyzer.analyze('가람가 온다.')
        self.assertFalse(result.negation)

    def test_modality_classification(self):
        result = self.analyzer.analyze('계획은 2월 1일로 잡혔습니다.')
        self.assertEqual(result.modality, 'plan')

        result = self.analyzer.analyze('소문에 따르면 내일 비가 온다.')
        self.assertEqual(result.modality, 'rumor')

        result = self.analyzer.analyze('그는 회의가 2시에 열린다고 말했다.')
        self.assertEqual(result.modality, 'report')

    def test_synonym_normalization(self):
        self.assertEqual(
            self.analyzer.normalize_kw('독서'),
            self.analyzer.normalize_kw('읽기'),
        )
        self.assertEqual(
            self.analyzer.normalize_kw('운동'),
            self.analyzer.normalize_kw('체육'),
        )
        self.assertEqual(
            self.analyzer.normalize_kw('계획'),
            self.analyzer.normalize_kw('일정'),
        )

    def test_tokenize(self):
        result = self.analyzer.analyze('가람가 도서관에 갔다.')
        self.assertGreaterEqual(len(result.tokens), 1)
        for token in result.tokens:
            self.assertIsInstance(token, MorphemeToken)
            self.assertIn(token.morph_type, ('noun', 'verb', 'adjective', 'particle', 'ending', 'time', 'unknown'))

    def test_particle_set_not_empty(self):
        self.assertGreater(len(PARTICLES), 0)
        self.assertIn('가', PARTICLES)
        self.assertIn('은', PARTICLES)
        self.assertIn('를', PARTICLES)

    def test_ending_set_not_empty(self):
        self.assertGreater(len(PREDICATE_ENDINGS), 0)
        self.assertIn('습니다', PREDICATE_ENDINGS)
        self.assertIn('다', PREDICATE_ENDINGS)


class AccuracyMeasurementTests(unittest.TestCase):
    def setUp(self):
        self.measurer = AccuracyMeasurement()

    def _make_annotation(self, item_id, gold_events=None, gold_target='e0',
                         gold_abstain=False, rights_confirmed=True):
        return ReviewerAnnotation(
            item_id=item_id,
            source_text='테스트 원문',
            question='테스트 질문',
            gold_events=gold_events or [{'event_id': 'e0', 'predicate': '열다', 'actor': '가람'}],
            gold_target_event_id=gold_target,
            gold_abstain=gold_abstain,
            reviewer_id='reviewer_001',
            reviewed_at='2026-11-20',
            rights_confirmed=rights_confirmed,
        )

    def _make_probe_output(self, item_id, events=None, target='e0', abstain=False):
        return ProbeOutput(
            item_id=item_id,
            source_text='테스트 원문',
            question='테스트 질문',
            events=events or [{'event_id': 'e0'}],
            question_target_event_id=target,
            abstain=abstain,
        )

    def test_no_rights_confirmed_items_cannot_measure(self):
        ann = self._make_annotation('item1', rights_confirmed=False)
        self.measurer.add_annotation(ann)
        result = self.measurer.measure()
        self.assertEqual(result.measured_items, 0)
        self.assertIsNone(result.event_precision)

    def test_perfect_match(self):
        ann = self._make_annotation('item1')
        probe = self._make_probe_output('item1')
        self.measurer.add_annotation(ann)
        self.measurer.add_probe_output(probe)
        result = self.measurer.measure()
        self.assertEqual(result.measured_items, 1)
        self.assertEqual(result.event_precision, 1.0)
        self.assertEqual(result.event_recall, 1.0)
        self.assertEqual(result.event_f1, 1.0)
        self.assertEqual(result.target_precision, 1.0)
        self.assertEqual(result.target_recall, 1.0)
        self.assertEqual(result.target_f1, 1.0)

    def test_false_confirmation(self):
        ann = self._make_annotation('item1', gold_abstain=True)
        probe = self._make_probe_output('item1', abstain=False)
        self.measurer.add_annotation(ann)
        self.measurer.add_probe_output(probe)
        result = self.measurer.measure()
        self.assertEqual(result.false_confirmation_rate, 1.0)

    def test_to_report(self):
        ann = self._make_annotation('item1')
        probe = self._make_probe_output('item1')
        self.measurer.add_annotation(ann)
        self.measurer.add_probe_output(probe)
        result = self.measurer.measure()
        report = self.measurer.to_report(result)
        self.assertIn('정확도 측정 보고서', report)
        self.assertIn('측정 대상', report)


# --- 추가 엣지 케이스 테스트 (P2-2) ---


class KoreanMorphEdgeCaseTests(unittest.TestCase):
    """korean_morph.py 엣지 케이스 테스트 (P2-2: 단위 테스트 보완)"""

    def setUp(self):
        self.analyzer = KoreanMorphAnalyzer()

    def test_possessive_actor_not_false_positive(self):
        """소유격 조사(의)가 붙은 명사는 행위자 후보에서 제외되어야 함"""
        result = self.analyzer.analyze('이철수의 책상입니다.')
        # '이철수'는 행위자로, '책상'은 소유의 대상이므로 행위자 후보에서 제외
        self.assertIn('이철수', result.actor_candidates)
        self.assertNotIn('책상', result.actor_candidates)

    def test_object_not_false_positive(self):
        """목적격 조사(를/을)가 붙은 명사는 행위자 후보에서 제외되어야 함"""
        result = self.analyzer.analyze('이철수가 삼성전자를 방문했다.')
        self.assertIn('이철수', result.actor_candidates)
        self.assertNotIn('삼성전자', result.actor_candidates)

    def test_multiple_actors_in_sentence(self):
        """한 문장에 여러 행위자가 있는 경우 모두 추출"""
        result = self.analyzer.analyze('이철수와 나래가 함께 운동했다.')
        self.assertIn('이철수', result.actor_candidates)
        self.assertIn('나래', result.actor_candidates)

    def test_english_actor_not_extracted(self):
        """영어 단어만으로 된 문장은 행위자 후보가 없어야 함"""
        result = self.analyzer.analyze('Apple released new product.')
        self.assertEqual(len(result.actor_candidates), 0)

    def test_empty_string(self):
        """빈 문자열 처리"""
        result = self.analyzer.analyze('')
        self.assertEqual(len(result.actor_candidates), 0)
        self.assertEqual(len(result.predicate_candidates), 0)
        self.assertFalse(result.negation)

    def test_numeric_only(self):
        """숫자만 있는 문장"""
        result = self.analyzer.analyze('12345')
        self.assertEqual(len(result.actor_candidates), 0)

    def test_special_characters_only(self):
        """특수 문자만 있는 문장"""
        result = self.analyzer.analyze('!@#$%^&*()')
        self.assertEqual(len(result.actor_candidates), 0)

    def test_negation_with_an(self):
        """'안' 부정어 감지"""
        result = self.analyzer.analyze('가람가 안 온다.')
        self.assertTrue(result.negation)

    def test_negation_with_mot(self):
        """'못' 부정어 감지"""
        result = self.analyzer.analyze('가람가 못 온다.')
        self.assertTrue(result.negation)

    def test_time_relative_expression(self):
        """상대 시간 표현"""
        result = self.analyzer.analyze('수업은 내일 열립니다.')
        surfaces = {te.surface for te in result.time_expressions}
        self.assertIn('내일', surfaces)

    def test_time_absolute_expression(self):
        """절대 시간 표현"""
        result = self.analyzer.analyze('모임은 2월 15일 열립니다.')
        surfaces = {te.surface for te in result.time_expressions}
        self.assertIn('2월 15일', surfaces)
        absolute = [te for te in result.time_expressions if te.expr_type == 'absolute_date']
        self.assertGreaterEqual(len(absolute), 1)
        self.assertEqual(absolute[0].normalized, (2, 15))

    def test_condition_expression_eumyeon(self):
        """'으면' 조건 표현"""
        result = self.analyzer.analyze('먹으면 배가 부릅니다.')
        self.assertIn('으면', result.condition_expressions)

    def test_condition_expression_gyeongu(self):
        """'경우' 조건 표현"""
        result = self.analyzer.analyze('경우에 따라 달라진다.')
        self.assertIn('경우', result.condition_expressions)

    def test_modality_plan(self):
        """계획 양태"""
        result = self.analyzer.analyze('계획은 2월 1일로 잡혔습니다.')
        self.assertEqual(result.modality, 'plan')

    def test_modality_rumor(self):
        """소문 양태"""
        result = self.analyzer.analyze('소문에 따르면 내일 비가 온다.')
        self.assertEqual(result.modality, 'rumor')

    def test_modality_report(self):
        """보고 양태"""
        result = self.analyzer.analyze('그는 회의가 2시에 열린다고 말했다.')
        self.assertEqual(result.modality, 'report')

    def test_token_types(self):
        """토큰 타입이 유효한지 확인"""
        result = self.analyzer.analyze('가람가 도서관에 갔다.')
        for token in result.tokens:
            self.assertIn(token.morph_type, ('noun', 'verb', 'adjective', 'particle', 'ending', 'time', 'unknown'))

    def test_normalize_kw_synonym(self):
        """동의어 정규화"""
        self.assertEqual(self.analyzer.normalize_kw('독서'), self.analyzer.normalize_kw('읽기'))
        self.assertEqual(self.analyzer.normalize_kw('운동'), self.analyzer.normalize_kw('체육'))

    def test_long_sentence_performance(self):
        """긴 문장 처리 성능 (타임아웃 없음)"""
        long_text = ' '.join(['이철수가 삼성전자에 입사했습니다.'] * 100)
        result = self.analyzer.analyze(long_text)
        self.assertGreaterEqual(len(result.actor_candidates), 1)
        self.assertGreaterEqual(len(result.predicate_candidates), 1)


if __name__ == '__main__':
    unittest.main()