import sys
import unittest
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from brain_engine.help_claim_entailment import assess_help_claim
from test_help_claim_review import claim


class EntailmentTests(unittest.TestCase):
    def test_incorrect_helper_even_with_real_quote_is_rejected(self):
        text = '그는 정책을 도왔다'
        wrong = claim(text, 'helper', '정책', '정책', '도왔다')
        right = claim(text, 'helper', '그', '그', '도왔다')
        self.assertEqual(assess_help_claim(text, wrong)['decision'], 'reject_under_template')
        outcome = assess_help_claim(text, right)
        self.assertEqual(outcome['decision'], 'supported_under_template')
        self.assertFalse(outcome['semantic_truth_verified'])
        self.assertEqual(outcome['grammatical_evidence']['actor_particle'], '는')

    def test_missing_beneficiary_and_complex_sentence_ask(self):
        short = '고구려의 정책이 많은 도움이 되었다'
        self.assertEqual(assess_help_claim(short, claim(short, 'beneficiary', '고구려', '고구려', '도움이 되었다'))['decision'], 'ask_for_evidence')
        long = '그는 당시 정책을 도왔다'
        self.assertEqual(assess_help_claim(long, claim(long, 'helper', '그', '그', '도왔다'))['decision'], 'ask_for_evidence')

    def test_negative_relation_not_historical_assertion(self):
        text = '정책은 그를 돕지 않았다'
        result = assess_help_claim(text, claim(text, 'direct_target', '그', '그', '돕지 않았다'))
        self.assertEqual((result['decision'], result['polarity']), ('supported_under_template', 'negated'))
        self.assertFalse(result['semantic_truth_verified'])


if __name__ == '__main__':
    unittest.main()
