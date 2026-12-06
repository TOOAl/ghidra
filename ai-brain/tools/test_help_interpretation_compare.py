import sys
import unittest
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from brain_engine.help_interpretation_compare import compare_help_interpretations


class InterpretationTests(unittest.TestCase):
    def test_cross_clause_result_is_not_a_direct_object(self):
        for text, phrase in (
            ('그가 도왔다면 마을의 다리는 더 빨리 완성되었을 것이다.', '마을의 다리는'),
            ('동료가 도왔다면 학교의 책장은 더 빨리 완성되었을 것이다.', '학교의 책장은')):
            r = compare_help_interpretations(text, phrase)
            self.assertEqual(r['hypotheses'][0]['status'], 'contradicted_by_clause_boundary')
            self.assertEqual(r['hypotheses'][1]['status'], 'possible_needs_bridge_evidence')
            self.assertIn('cross_clause_causal_link', r['missing_evidence'])
            self.assertFalse(r['semantic_truth_verified'])

    def test_same_clause_case_is_only_possible(self):
        text = '오래된 지도는 여행자의 길 찾기에 도움이 되었다.'
        r = compare_help_interpretations(text, '여행자의 길 찾기에')
        self.assertEqual(r['hypotheses'][0]['status'], 'possible_needs_role_check')
        self.assertEqual(r['hypotheses'][1]['status'], 'not_established_as_cross_clause_goal')
        self.assertIn('predicate_argument_attachment', r['missing_evidence'])

    def test_unsupported_sentence_requests_scope_evidence(self):
        r = compare_help_interpretations('그가 도왔다면 도서관이 완성되었다고 말했다.', '도서관이')
        self.assertEqual(r['status'], 'need_more_evidence')
        self.assertTrue(r['reason'])


if __name__ == '__main__':
    unittest.main()
