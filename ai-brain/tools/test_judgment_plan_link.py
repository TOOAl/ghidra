#!/usr/bin/env python3
"""In-process dependency invalidation fixtures, not automatic semantic planning."""
import sys
from pathlib import Path
import unittest
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from brain_engine.cognitive_cycle import CognitiveCycle
from brain_engine.conditional_judgment import ConditionalJudgment


class LinkTests(unittest.TestCase):
    def setUp(self):
        self.j = ConditionalJudgment('fixture', '2030-01-04')
        self.c = CognitiveCycle('문의 검토', ['근거 대조'], ['사정 설명', '개인 가용성 검토', '예약 주장 검토'])
        self.c.bind_judgment('availability', self.j, [1])

    def busy(self, key='busy'):
        self.j.add_busy(key, 'fixture', '2030-01-04', 840, 900, 'fixture unavailable')

    def test_change_marks_only_declared_steps(self):
        self.busy()
        s = self.c.snapshot()
        self.assertEqual('needs_reassessment', s['state'])
        self.assertEqual([1], s['steps_needing_review'])
        self.assertEqual('planned', s['invalidated_cycles'][0]['state'])

    def test_delegate_checks_live_revision(self):
        self.busy()
        with self.assertRaises(ValueError):
            ticket = self.c.delegate('worker', 'task')

    def test_review_and_learning_blocked_after_acceptance(self):
        ticket = self.c.delegate('worker', 'task')
        self.c.receive('fixture', 'source', delegation_id=ticket)
        self.c.review('accept', ['satisfied'], ['fixture'], 'manual review')
        self.c.propose_learning('candidate', 'fixture scope')
        self.busy()
        with self.assertRaises(ValueError):
            self.c.propose_learning('another', 'scope')
        s = self.c.snapshot()
        self.assertEqual('needs_reassessment', s['learning_candidates'][0]['status'])
        self.assertEqual('accept', s['invalidated_cycles'][0]['review']['decision'])
        self.assertEqual('needs_reassessment', s['review']['validity'])
        self.assertEqual('needs_reassessment', s['result']['status'])

    def test_same_verdict_new_basis_still_invalidates(self):
        self.j.add_busy('other', 'other-person', '2030-01-04', 840, 900, 'fixture')
        self.assertEqual('needs_reassessment', self.c.snapshot()['state'])
        change = self.c.snapshot()['judgment_changes'][0]
        self.assertEqual(change['from']['verdict'], change['to']['verdict'])

    def test_withdrawal_not_automatic_reapproval(self):
        self.busy()
        self.c.snapshot()
        self.j.withdraw('busy', 'fixture retracted')
        self.assertEqual('needs_reassessment', self.c.snapshot()['state'])
        self.assertEqual(2, len(self.c.snapshot()['judgment_changes']))

    def test_reassessment_resets_result_and_retains_archive(self):
        ticket = self.c.delegate('worker', 'task')
        self.c.receive('old output', 'fixture', delegation_id=ticket)
        self.busy()
        self.c.replan_after_judgment_change(['사정', '가용성 단정 삭제', '예약 검토'], 'manual source recheck')
        s = self.c.snapshot()
        self.assertEqual('planned', s['state'])
        self.assertIsNone(s['result'])
        self.assertEqual('old output', s['invalidated_cycles'][0]['result']['output'])
        self.assertEqual([1], s['reassessments'][0]['reviewed_step_indices'])

    def test_invalid_binding_and_shape_change_rejected(self):
        with self.assertRaises(ValueError):
            self.c.bind_judgment('bad', self.j, [True])
        self.busy()
        with self.assertRaises(ValueError):
            self.c.replan_after_judgment_change(['one'], 'reason')
        self.assertEqual('needs_reassessment', self.c.snapshot()['state'])

    def test_no_change_no_duplicate_events(self):
        self.busy()
        self.c.snapshot()
        self.c.snapshot()
        self.assertEqual(1, len(self.c.snapshot()['judgment_changes']))

    def test_old_inflight_result_cannot_be_received(self):
        ticket = self.c.delegate('worker', 'task')
        self.busy()
        with self.assertRaises(ValueError):
            self.c.receive('stale output', 'worker', delegation_id=ticket)


if __name__ == '__main__':
    unittest.main()
