#!/usr/bin/env python3
import sys
from pathlib import Path
import unittest
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from brain_engine.help_role_output_guard import guard_person_name_span


class OutputGuardTests(unittest.TestCase):
    def test_rejects_pilot_multi_clause_and_one_character_fragment(self):
        text = '이듬해인 1453년에 계유정난이 발발하여 수양대군이 정권을 잡자, 임영대군은 수양대군을 크게 도왔고 수양대군이 세조로 즉위하는데 일조하였다.'
        for span in ([12, 40], [12, 69]):
            got = guard_person_name_span(text, {'span': span})
            self.assertIsNone(got['span'])
            self.assertEqual(got['status'], 'unsupported_name_shape')
        self.assertIsNone(guard_person_name_span('보라를 도왔다.', {'span': [1, 2]})['span'])

    def test_preserves_shape_without_certifying_meaning(self):
        got = guard_person_name_span('보라가 다희를 도왔다.', {'span': [0, 2]})
        self.assertEqual(got['span'], [0, 2])
        self.assertFalse(got['semantic_validated'])
        # Same string may be an event in one context and a person's nickname
        # in another. Shape-only acceptance must never certify either reading.
        for text in ('계유정난이 발발했다.', '계유정난이 보라를 도왔다.'):
            report = guard_person_name_span(text, {'span': [0, 4]})
            self.assertEqual(report['status'], 'shape_only_accepted')
            self.assertFalse(report['semantic_validated'])

    def test_rejects_partial_name_and_verb_even_if_korean_shape_passes(self):
        for text, fragment in [('임영대군은 수양대군을 도왔다.', '임영대'),
                               ('수양대군은 임영대군에게 도움을 받았다.', '수양대'),
                               ('계유정난이 발발하자, 임영대군은 수양대군을 도왔다.', '발발하')]:
            a = text.index(fragment)
            got = guard_person_name_span(text, {'span': [a, a + len(fragment)]})
            self.assertEqual(got['status'], 'partial_word')
            self.assertIsNone(got['span'])

    def test_invalid_span_is_rejected(self):
        for span in ([0, 0], [-1, 1], [99, 100], ['0', '2']):
            self.assertEqual(guard_person_name_span('보라가 왔다.', {'span': span})['status'], 'invalid_span')


if __name__ == '__main__':
    unittest.main()
