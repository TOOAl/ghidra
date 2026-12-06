#!/usr/bin/env python3
"""Structured interval logic tests, not natural-language understanding tests."""
from pathlib import Path
import sys
import unittest
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from brain_engine.conditional_judgment import ConditionalJudgment


class JudgmentTests(unittest.TestCase):
    def setUp(self):
        self.j = ConditionalJudgment('fixture-person', '2030-01-04')

    def add(self, key='busy', person='fixture-person', date='2030-01-04', start=840, end=900):
        self.j.add_busy(key, person, date, start, end, 'hypothetical fixture only')

    def verdict(self):
        return self.j.snapshot()['current']['verdict']

    def test_initial_not_false_or_true(self):
        self.assertEqual('unsupported_not_established_false', self.verdict())

    def test_same_scope_counterexample_revises(self):
        self.add()
        self.assertEqual('contradicted_under_recorded_assumptions', self.verdict())
        self.assertEqual('unsupported_not_established_false', self.j.snapshot()['history'][0]['verdict'])

    def test_different_person_or_date_does_not_conflict(self):
        self.add('other-person', person='other')
        self.add('other-day', date='2030-01-11')
        self.assertEqual('unsupported_not_established_false', self.verdict())

    def test_unresolved_identity_stays_unresolved(self):
        self.add(person=None)
        self.assertEqual(['busy'], self.j.snapshot()['current']['unresolved_scope'])
        self.assertEqual('unsupported_not_established_false', self.verdict())

    def test_before_noon_and_boundary_do_not_overlap(self):
        self.add(start=600, end=720)
        self.assertEqual('unsupported_not_established_false', self.verdict())

    def test_withdrawal_recomputes_without_claiming_truth(self):
        self.add()
        self.j.withdraw('busy', 'fixture corrected')
        self.assertEqual('unsupported_not_established_false', self.verdict())
        self.assertFalse(self.j.snapshot()['current']['world_truth_verified'])
        self.assertEqual(3, len(self.j.snapshot()['history']))

    def test_other_counterexample_survives_withdrawal(self):
        self.add('a')
        self.add('b')
        self.j.withdraw('a', 'one retracted')
        self.assertEqual(['b'], self.j.snapshot()['current']['conflict_evidence'])

    def test_invalid_and_duplicate_evidence_no_revision(self):
        with self.assertRaises(ValueError):
            self.add(start=900, end=840)
        self.assertEqual(1, len(self.j.snapshot()['history']))
        self.add()
        with self.assertRaises(ValueError):
            self.add()
        self.assertEqual(2, len(self.j.snapshot()['history']))

    def test_snapshot_cannot_rewrite_history(self):
        self.add()
        s = self.j.snapshot()
        s['history'][0]['verdict'] = 'true'
        self.assertEqual('unsupported_not_established_false', self.j.snapshot()['history'][0]['verdict'])


if __name__ == '__main__':
    unittest.main()
