import sys
import unittest
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from brain_engine.turn_provenance import attribute_turn, check_attribution


class TurnProvenanceTests(unittest.TestCase):
    def test_user_copies_assistant_and_red_ui_is_unknown(self):
        turns = [{'role': 'assistant', 'text': '두뇌가 조사·서술어·문맥을 바탕으로 판단을 보류해야 해.'},
                 {'role': 'user', 'text': '“두뇌가 조사·서술어·문맥을 바탕으로 판단을 보류해야 해.”를 진행하자.'}]
        r = attribute_turn(turns, 1, '두뇌가 조사·서술어·문맥을 바탕으로 판단을 보류해야 해.')
        self.assertEqual(r['current_sender'], 'user')
        self.assertEqual(r['quoted_origin'], 'assistant')
        self.assertEqual(r['ui_color_cause'], 'unknown')

    def test_repeated_quote_cannot_pick_origin(self):
        turns = [{'role': 'assistant', 'text': '같은 말'}, {'role': 'user', 'text': '같은 말'},
                 {'role': 'user', 'text': '같은 말이 빨갛다'}]
        self.assertEqual(attribute_turn(turns, 2, '같은 말')['quoted_origin'], 'ambiguous')

    def test_wrong_sender_refuted_without_guessing_color(self):
        turns = [{'role': 'assistant', 'text': '다시 검토하자'},
                 {'role': 'user', 'text': '“다시 검토하자”가 빨갛게 보인다'}]
        r = check_attribution(turns, 1, current_sender='assistant',
                              quoted_text='다시 검토하자', quoted_origin='assistant')
        self.assertEqual(r['decision'], 'revise')
        self.assertEqual(r['checks'], {'current_sender': 'contradicted', 'quoted_origin': 'supported'})
        self.assertEqual(r['observed']['ui_color_cause'], 'unknown')

    def test_ambiguous_origin_holds_not_refutes(self):
        turns = [{'role': 'assistant', 'text': '같은 말'}, {'role': 'user', 'text': '같은 말'},
                 {'role': 'user', 'text': '같은 말'}]
        r = check_attribution(turns, 2, quoted_text='같은 말', quoted_origin='assistant')
        self.assertEqual((r['decision'], r['checks']['quoted_origin']), ('hold', 'unknown'))

    def test_missing_metadata_or_quote_refused(self):
        with self.assertRaises(ValueError):
            attribute_turn([{'text': '안녕'}], 0)
        with self.assertRaises(ValueError):
            attribute_turn([{'role': 'user', 'text': '안녕'}], 0, '없는 말')


if __name__ == '__main__':
    unittest.main()
