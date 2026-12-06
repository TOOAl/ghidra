#!/usr/bin/env python3
"""Same pilot grammar variations, not held-out general language evaluation."""
from pathlib import Path
import sys
import unittest
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from brain_engine.email_task_interpreter import interpret_email_task, cycle_from_interpretation

SOURCE = ('Write an email to the coordinator asking whether a Friday slot is available. '
          'State that you are unavailable before noon. '
          'Do not claim that a booking has been confirmed.')


class InterpretationTests(unittest.TestCase):
    def test_source_anchored_plan(self):
        r = interpret_email_task(SOURCE)
        self.assertEqual('interpreted_within_grammar', r['status'])
        self.assertEqual(3, len(r['anchors']))
        self.assertTrue(all(a['quote'] in SOURCE for a in r['anchors']))
        self.assertEqual('planned', cycle_from_interpretation(r).snapshot()['state'])

    def test_order_independent(self):
        reverse = '. '.join(reversed(SOURCE.rstrip('.').split('. '))) + '.'
        self.assertEqual(interpret_email_task(SOURCE)['plan'], interpret_email_task(reverse)['plan'])

    def test_day_substitution_not_memorized_friday(self):
        r = interpret_email_task(SOURCE.replace('Friday', 'Monday'))
        self.assertIn('Monday', r['goal'])
        self.assertIn('Monday', r['plan'][1])

    def test_missing_restriction_blocks_plan(self):
        r = interpret_email_task(SOURCE.split('Do not')[0])
        self.assertIsNone(r['plan'])
        with self.assertRaises(ValueError):
            cycle_from_interpretation(r)

    def test_new_condition_not_silently_ignored(self):
        r = interpret_email_task(SOURCE + ' Use at most 60 words.')
        self.assertEqual('needs_context', r['status'])
        self.assertIsNone(r['plan'])
        self.assertEqual('unsupported_clause', r['unresolved'][0]['reason'])

    def test_ambiguous_time_not_guessed(self):
        r = interpret_email_task(SOURCE.replace('noon', '9'))
        self.assertEqual('needs_context', r['status'])
        self.assertEqual('time_requires_am_pm_context', r['unresolved'][0]['reason'])

    def test_conflicting_day_blocks(self):
        r = interpret_email_task(SOURCE + ' Write an email to the coordinator asking whether a Monday slot is available.')
        self.assertIsNone(r['plan'])

    def test_negation_not_lost(self):
        r = interpret_email_task(SOURCE.replace('unavailable', 'available'))
        self.assertIsNone(r['plan'])
        self.assertEqual('needs_context', r['status'])


if __name__ == '__main__':
    unittest.main()
