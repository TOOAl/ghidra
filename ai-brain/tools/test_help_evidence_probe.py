import sys
import unittest
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from brain_engine.help_evidence_probe import probe_help_clause


class EvidenceProbeTests(unittest.TestCase):
    def test_particle_predicate_switch_with_new_noun(self):
        for noun in ('고구려의 정책', '마을의 다리', '학교의 도서관'):
            a = probe_help_clause(noun + '이 도움이 되었다')
            b = probe_help_clause(noun + '을 도왔다')
            self.assertEqual((a['status'], a['role'], a['surface'], a['head']),
                             ('partial', 'helper', noun, noun.split()[-1]))
            self.assertEqual((b['status'], b['role']), ('partial', 'direct_target'))
            self.assertEqual(b['helper_if_unstated'], 'unknown')
            self.assertEqual(a['beneficiary'], 'unknown')
            self.assertEqual(a['evidence']['particle'], '이')
            self.assertEqual(b['evidence']['particle'], '을')

    def test_negation_is_relation_under_scope_not_historical_truth(self):
        for text, role in (('고구려의 정책이 도움이 되지 않았다', 'helper'),
                           ('고구려의 정책을 돕지 않았다', 'direct_target')):
            result = probe_help_clause(text)
            self.assertEqual((result['status'], result['role'], result['polarity']),
                             ('partial', role, 'negated'))
            self.assertEqual(result['help_actually_occurred'], 'not_verified')
            self.assertIn('않았다', result['evidence']['predicate'])

    def test_two_explicit_phrases_and_swap(self):
        a = probe_help_clause('그는 정책을 도왔다')
        b = probe_help_clause('정책은 그를 도왔다')
        self.assertEqual(a['roles']['helper']['surface'], '그')
        self.assertEqual(a['roles']['direct_target']['surface'], '정책')
        self.assertEqual(b['roles']['helper']['surface'], '정책')
        self.assertEqual(b['roles']['direct_target']['surface'], '그')
        self.assertEqual(a['evidence']['target_particle'], '을')
        self.assertEqual(probe_help_clause('마을은 다리를 돕지 않았다')['polarity'], 'negated')
        self.assertEqual(a['beneficiary'], 'unknown')

    def test_unknown_scope_abstains(self):
        for text in ('고구려의 정책이 도움이 되었을 수도 있다',
                     '그는 당시 정책을 도왔다',
                     '정책이 도움이 되었다고 말했다', '고구려의 정책은 도움이 되었다'):
            with self.subTest(text=text):
                self.assertEqual(probe_help_clause(text)['status'], 'abstain')

    def test_user_example_degree_keeps_scope(self):
        a = probe_help_clause('고구려의 정책이 많은 도움이 되었다')
        self.assertEqual((a['surface'], a['head'], a['role']), ('고구려의 정책', '정책', 'helper'))
        self.assertEqual(a['evidence']['degree'], '많은')
        self.assertEqual(a['beneficiary'], 'unknown')

    def test_unseen_simple_subject_particle(self):
        a = probe_help_clause('다리가 도움이 되었다.')
        self.assertEqual(a['surface'], '다리')
        self.assertEqual(a['evidence']['particle'], '가')
        self.assertEqual(a['span'], [0, 2])


if __name__ == '__main__':
    unittest.main()
