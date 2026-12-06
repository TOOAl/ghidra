import sys
import unittest
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from brain_engine.bilingual_code_task import interpret_arithmetic_request, review_request_against_code


GOOD = 'def calculate_total(price, quantity):\n    return price * quantity\n'
BAD = 'def calculate_total(price, quantity):\n    return price + quantity\n'


class BilingualTaskTests(unittest.TestCase):
    def test_two_languages_share_explicit_contract_and_reject_addition(self):
        for request in ('가격과 수량을 곱해 총액을 구해 줘.',
                        'Return the product of price and quantity.'):
            with self.subTest(request=request):
                self.assertEqual(review_request_against_code(request, GOOD)['decision'],
                                 'supported_under_ast_subset')
                self.assertEqual(review_request_against_code(request, BAD)['decision'],
                                 'contradicted_under_ast_subset')
                self.assertFalse(review_request_against_code(request, GOOD)['code_executed'])

    def test_negation_and_nonmatching_paraphrase_do_not_guess(self):
        for text in ('가격과 수량을 곱하지 말고 합해 줘.',
                     'Do not multiply price and quantity.',
                     'Please compute a total with tax included.'):
            self.assertEqual(interpret_arithmetic_request(text)['status'], 'need_clarification')
            self.assertEqual(review_request_against_code(text, GOOD)['decision'], 'need_clarification')

    def test_no_false_safety_claim(self):
        r = review_request_against_code('가격과 수량을 곱해 총액을 구해 줘.', GOOD)
        self.assertEqual(r['contract']['input_domain'], 'numeric operands only')
        self.assertFalse(r['semantic_completeness_verified'])


if __name__ == '__main__':
    unittest.main()
