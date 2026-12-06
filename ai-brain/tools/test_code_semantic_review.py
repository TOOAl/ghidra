import sys
import unittest
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from brain_engine.code_semantic_review import audit_binary_return


class CodeReviewTests(unittest.TestCase):
    def audit(self, code):
        return audit_binary_return(code, function='calculate_total', left='price', right='quantity')

    def test_bilingual_intent_contract_same_ast_result(self):
        # The caller, NOT the model, supplies the same contract for Korean and English.
        source = 'def calculate_total(price, quantity):\n    return price * quantity\n'
        for intent in ('가격과 수량을 곱해 총액을 구한다',
                       'Return the product of price and quantity'):
            with self.subTest(intent=intent):
                r = self.audit(source)
                self.assertEqual(r['decision'], 'supported_under_ast_subset')
                self.assertFalse(r['executed'])
                self.assertFalse(r['general_correctness_verified'])

    def test_local_assignment_then_return_is_supported(self):
        source = 'def calculate_total(price, quantity):\n    total = price * quantity\n    return total\n'
        self.assertEqual(self.audit(source)['decision'], 'supported_under_ast_subset')
        unsafe = 'def calculate_total(price, quantity):\n    total = side_effect()\n    return total\n'
        wrong = 'def calculate_total(price, quantity):\n    total = price + quantity\n    return total\n'
        self.assertEqual(self.audit(unsafe)['decision'], 'abstain')
        self.assertEqual(self.audit(wrong)['decision'], 'contradicted_under_ast_subset')

    def test_wrong_operation_is_not_accepted(self):
        self.assertEqual(self.audit('def calculate_total(price, quantity):\n    return price + quantity\n')['decision'],
                         'contradicted_under_ast_subset')

    def test_parameter_annotation_can_execute_at_definition_time(self):
        source = "def calculate_total(price: __import__('os').system('echo unsafe'), quantity):\n    return price * quantity"
        self.assertEqual(self.audit(source)['decision'], 'abstain')

    def test_side_effect_or_complex_control_flow_abstains(self):
        for code in ('def calculate_total(price, quantity):\n    print(price)\n    return price * quantity',
                     'def calculate_total(price, quantity):\n    return price * quantity if price else 0',
                     'def calculate_total(price, quantity):\n    return run(price * quantity)',
                     'def calculate_total(price, quantity):\n    return price * quantity\ncalculate_total(3, 2)'):
            with self.subTest(code=code):
                self.assertEqual(self.audit(code)['decision'], 'abstain')


if __name__ == '__main__':
    unittest.main()
