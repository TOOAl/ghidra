#!/usr/bin/env python3
"""Delayed-result identity fixtures; IDs are correlation, not authentication."""
import sys
from pathlib import Path
import unittest
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from brain_engine.cognitive_cycle import CognitiveCycle
from brain_engine.conditional_judgment import ConditionalJudgment


class IdentityTests(unittest.TestCase):
    def setUp(self):
        self.j = ConditionalJudgment('fixture', '2030-01-04')
        self.c = CognitiveCycle('goal', ['condition'], ['step'])
        self.c.bind_judgment('availability', self.j, [0])

    def replan(self):
        self.j.add_busy('busy', 'fixture', '2030-01-04', 840, 900, 'fixture')
        self.c.replan_after_judgment_change(['recheck'], 'manual recheck')

    def test_delayed_old_result_rejected_after_new_delegation(self):
        old = self.c.delegate('worker', 'old')
        self.replan()
        new = self.c.delegate('worker', 'new')
        with self.assertRaises(ValueError):
            self.c.receive('late old result', 'worker', delegation_id=old)
        self.assertIsNone(self.c.snapshot()['result'])
        self.c.receive('new result', 'worker', delegation_id=new)
        self.assertEqual(1, self.c.snapshot()['result']['plan_revision'])

    def test_missing_id_rejected_for_linked_cycle(self):
        self.c.delegate('worker', 'task')
        with self.assertRaises(ValueError):
            self.c.receive('result', 'worker')
        self.assertEqual('delegated', self.c.snapshot()['state'])

    def test_duplicate_receipt_rejected(self):
        token = self.c.delegate('worker', 'task')
        self.c.receive('result', 'worker', delegation_id=token)
        with self.assertRaises(ValueError):
            self.c.receive('duplicate', 'worker', delegation_id=token)

    def test_new_evidence_invalidates_even_matching_id(self):
        token = self.c.delegate('worker', 'task')
        self.j.add_busy('busy', 'fixture', '2030-01-04', 840, 900, 'fixture')
        with self.assertRaises(ValueError):
            self.c.receive('stale result', 'worker', delegation_id=token)

    def test_revision_by_review_changes_id_and_revision(self):
        old = self.c.delegate('worker', 'task')
        self.c.receive('old', 'worker', delegation_id=old)
        self.c.review('revise', ['unknown'], ['fixture'], 'review')
        self.c.revise_plan(['new step'], 'reason')
        new = self.c.delegate('worker', 'task')
        self.assertNotEqual(old, new)
        self.assertEqual(1, self.c.snapshot()['plan_revision'])
        with self.assertRaises(ValueError):
            self.c.receive('old again', 'worker', delegation_id=old)

    def test_unlinked_legacy_receive_still_supported_but_explicit_wrong_id_rejected(self):
        c = CognitiveCycle('goal', ['condition'], ['step'])
        c.delegate('worker', 'task')
        with self.assertRaises(ValueError):
            c.receive('result', 'worker', delegation_id='wrong')
        c.receive('result', 'worker')
        self.assertEqual('awaiting_review', c.snapshot()['state'])


if __name__ == '__main__':
    unittest.main()
