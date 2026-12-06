import sys
import unittest
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from brain_engine.automatic_help_scope import analyze_help_scope


class ScopeTests(unittest.TestCase):
    def test_three_received_sentences(self):
        cases = [
            ('오래된 지도는 여행자의 길 찾기에 도움이 되었다.', 'affirmed_surface'),
            ('도서관의 안내문을 도왔다고 말한 사람은 없었다.', 'quoted_help_not_asserted'),
            ('그가 도왔다면 마을의 다리는 더 빨리 완성되었을 것이다.', 'conditional_help_not_asserted')]
        for text, scope in cases:
            with self.subTest(text=text):
                out = analyze_help_scope(text)
                self.assertEqual(out['scope'], scope)
                self.assertIn(text[slice(*out['predicate_span'])], ('도왔다', '도움이 되었다'))
                self.assertFalse(out['semantic_truth_verified'])
        q = analyze_help_scope(cases[1][0])
        self.assertTrue(q['matrix_negation'])
        self.assertFalse(q['help_negated'])
        c = analyze_help_scope(cases[2][0])
        self.assertEqual(c['clauses'][1][0], cases[2][0].index('마을의'))

    def test_simple_help_negation_not_matrix_quotation_negation(self):
        out = analyze_help_scope('지도가 길 찾기에 도움이 되지 않았다.')
        self.assertEqual(out['scope'], 'denied_help')
        self.assertTrue(out['help_negated'])
        quoted = analyze_help_scope('그가 도왔다고 말한 사람은 없었다.')
        self.assertEqual(quoted['scope'], 'quoted_help_not_asserted')
        self.assertFalse(quoted['help_negated'])

    def test_unsupported_scopes_abstain_instead_of_asserting(self):
        for text in ('도왔다고 한다면 다리가 완성될 것이다.',
                     '그는 도왔다고 생각했지만 실제로는 아니었다.',
                     '그가 도왔다면 마을이 완성되었다고 말했다.',
                     '그는 도왔지만 지도는 도움이 되었다.'): 
            with self.subTest(text=text):
                self.assertEqual(analyze_help_scope(text)['status'], 'abstain')


if __name__ == '__main__':
    unittest.main()
