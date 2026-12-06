import sys
import unittest
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from brain_engine.person_answer_gate import gate_person_answer


class GateTests(unittest.TestCase):
    def test_village_bridge_not_automatically_people(self):
        text = '마을은 다리를 도왔다.'
        for quote in ('마을', '다리'):
            a = text.index(quote)
            r = gate_person_answer(text, {'span': [a, a+len(quote)]})
            self.assertEqual(r['status'], 'withhold')
            self.assertFalse(r['person_verified'])

    def test_same_word_can_be_called_person_in_another_context(self):
        for name in ('계유정난', '마을'):
            text = name + '이라는 사람이 도왔다.'
            r = gate_person_answer(text, {'span': [0, len(name)]})
            self.assertEqual(r['status'], 'context_says_person')
            self.assertFalse(r['semantic_role_verified'])
            self.assertFalse(r['world_identity_verified'])

    def test_negation_quotation_and_partial_span_not_certified(self):
        for text in ('마을이라는 사람이 아니다.', '마을이라는 사람이라고 했다.'):
            self.assertEqual(gate_person_answer(text, {'span': [0, 2]})['status'], 'withhold')
        self.assertEqual(gate_person_answer('고구려라는 사람이 도왔다.', {'span': [1, 3]})['status'], 'withhold')


if __name__ == '__main__':
    unittest.main()
