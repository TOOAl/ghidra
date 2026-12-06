import sys
import unittest
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from brain_engine.complete_code_review import review_printed_product


SOURCE = ('def calculate_total(price, quantity):\n'
          '    total = price * quantity\n'
          '    return total\n\n'
          'result = calculate_total(1200, 3)\n'
          'print(result)\n')


class WholeModuleTests(unittest.TestCase):
    def test_actual_workspace_example_shape(self):
        report = review_printed_product(SOURCE)
        self.assertEqual(report['decision'], 'supported_under_module_subset')
        self.assertEqual(report['predicted_printed_value'], '3600')
        self.assertFalse(report['executed_python'])
        self.assertFalse(report['general_correctness_verified'])

    def test_extra_side_effects_and_wrong_print_abstain(self):
        for src in (SOURCE + 'open("secret.txt").read()\n',
                    SOURCE.replace('print(result)', 'print(open("secret.txt").read())'),
                    SOURCE.replace('print(result)', 'print(3600)'),
                    SOURCE.replace('result = calculate_total(1200, 3)',
                                   'result = calculate_total(1200, side_effect())'),
                    SOURCE.replace('return total', 'return total + 1')):
            with self.subTest(src=src):
                self.assertEqual(review_printed_product(src)['decision'], 'abstain')

    def test_number_budget_is_bounded(self):
        src = SOURCE.replace('calculate_total(1200, 3)', 'calculate_total(1000000000000000, 3)')
        self.assertEqual(review_printed_product(src)['decision'], 'abstain')


if __name__ == '__main__':
    unittest.main()
