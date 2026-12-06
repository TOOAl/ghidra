import sys
import unittest
from fractions import Fraction
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from brain_engine.bilingual_code_task import interpret_arithmetic_request
from brain_engine.bounded_code_execution import evaluate_numeric_product


class NumericAuditTests(unittest.TestCase):
    def setUp(self):
        self.contract = interpret_arithmetic_request('가격과 수량을 곱해 총액을 구해 줘.')['contract']
        self.good = 'def calculate_total(price, quantity):\n    return price * quantity\n'

    def test_exact_numbers_zero_negative_fraction(self):
        r = evaluate_numeric_product(self.good, self.contract,
                                     [[1200, 3], [0, 9], [-2, 4], [Fraction(1, 3), 6]])
        self.assertEqual([x['exact_product'] for x in r['observations']], ['3600', '0', '-8', '2'])
        self.assertFalse(r['executed_python'])
        self.assertFalse(r['arbitrary_python_semantics_verified'])

    def test_wrong_code_or_unsupported_inputs_are_not_executed(self):
        bad = 'def calculate_total(price, quantity):\n    print(price)\n    return price * quantity'
        self.assertEqual(evaluate_numeric_product(bad, self.contract, [[2, 3]])['status'],
                         'not_evaluated')
        for pair in ([True, 3], [2.5, 2], ['2', 3]):
            with self.assertRaises(ValueError):
                evaluate_numeric_product(self.good, self.contract, [pair])


if __name__ == '__main__':
    unittest.main()
