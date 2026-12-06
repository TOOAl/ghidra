#!/usr/bin/env python3
"""Quantifier boundary and wording tests; not general semantic understanding."""
import sys
from pathlib import Path
import unittest
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from brain_engine.conditional_judgment import ConditionalJudgment
from brain_engine.availability_language import parse_availability, ingest_availability, describe_availability


class LanguageTests(unittest.TestCase):
    def setUp(self):
        self.j = ConditionalJudgment('fixture', '2030-01-04', 720, 900)

    def test_ambiguous_text_not_added_as_universal(self):
        r = ingest_availability(self.j, 'a', 'fixture', '2030-01-04', '정오~15시가 가능하다')
        self.assertEqual('needs_clarification', r['status'])
        self.assertEqual(1, len(self.j.snapshot()['history']))

    def test_explicit_whole_is_supported(self):
        ingest_availability(self.j, 'a', 'fixture', '2030-01-04', '12:00부터 15:00 직전까지 내내 시간이 됩니다.')
        self.assertEqual('supported_under_recorded_assumptions', self.j.snapshot()['current']['verdict'])
        text = describe_availability(self.j)
        self.assertIn('직전까지 내내', text['claim'])
        self.assertIn('구간 내내 가능', text['evidence'][0]['text'])

    def test_some_does_not_cover_whole(self):
        ingest_availability(self.j, 'a', 'fixture', '2030-01-04', '12:00부터 15:00 직전 사이에 가능한 시간대가 하나 이상 있습니다.')
        self.assertEqual('unsupported_not_established_false', self.j.snapshot()['current']['verdict'])
        self.assertIn('하나 이상 존재', describe_availability(self.j)['evidence'][0]['text'])

    def test_unknown_structured_quantifier_preserved(self):
        self.j.add_availability('a', 'fixture', '2030-01-04', 720,900,'ambiguous fixture',quantifier='unknown')
        self.assertTrue(describe_availability(self.j)['clarification_required'])
        self.assertEqual([], self.j.snapshot()['current']['support_evidence'])

    def test_negation_extra_clause_or_unrecognized_rephrase_not_guessed(self):
        for text in ['12:00부터 15:00 직전까지 내내 시간이 됩니다. 다만 14시에는 안 됩니다.',
                     '12:00부터 15:00 직전까지 내내 시간이 안 됩니다.', '오후에는 될 것 같아요.']:
            self.assertEqual('needs_clarification', parse_availability(text)['status'])

    def test_clock_validation(self):
        for text in ['25:00부터 26:00 직전까지 내내 시간이 됩니다.',
                     '15:00부터 12:00 직전까지 내내 시간이 됩니다.',
                     '12:60부터 15:00 직전까지 내내 시간이 됩니다.']:
            self.assertEqual('needs_clarification', parse_availability(text)['status'])

    def test_two_existential_intervals_never_become_universal(self):
        j = ConditionalJudgment('fixture','2030-01-04')
        for key,a,b in [('a',720,900),('b',900,1440)]:
            j.add_availability(key,'fixture','2030-01-04',a,b,'some slot exists',quantifier='some')
        self.assertEqual('unsupported_not_established_false',j.snapshot()['current']['verdict'])

    def test_invalid_quantifier_no_state_change(self):
        with self.assertRaises(ValueError):
            self.j.add_availability('a','fixture','2030-01-04',720,900,'fixture',quantifier='maybe-all')
        self.assertEqual(1,len(self.j.snapshot()['history']))


if __name__ == '__main__':
    unittest.main()
