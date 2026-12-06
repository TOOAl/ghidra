#!/usr/bin/env python3
"""Anchor presence and identity tests, not semantic truth tests."""
from pathlib import Path
import sys
import unittest
from copy import deepcopy
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from brain_engine.cognitive_cycle import CognitiveCycle
from brain_engine.conditional_judgment import ConditionalJudgment


class GroundedTests(unittest.TestCase):
    def setUp(self):
        self.c = CognitiveCycle('문의', ['질문 유지'], ['작성', '검토'], task_source='Ask whether a Friday slot is available.')
        self.ticket = self.c.delegate('fixture', 'draft')
        self.c.receive('Could you let me know whether any Friday slots are available?', 'fixture', delegation_id=self.ticket)
        self.identity = self.c.review_identity()
        self.checks = [{'condition_index': 0, 'status': 'satisfied',
                        'source_quote': 'Ask whether', 'output_quote': 'Could you let me know',
                        'rationale': '수동 검토: 가능 여부를 문의함'}]

    def test_valid_anchors_bound_to_result(self):
        self.c.review_grounded(self.identity, 'accept', self.checks)
        r = self.c.snapshot()['review']
        self.assertTrue(r['anchor_presence_verified'])
        self.assertFalse(r['semantic_entailment_verified'])
        self.assertEqual(self.identity, r['target'])

    def test_old_review_cannot_target_new_result(self):
        self.c.review_grounded(self.identity, 'revise', self.checks)
        self.c.revise_plan(['수정', '재검토'], 'fixture reason')
        ticket = self.c.delegate('fixture', 'new')
        self.c.receive('Could you let me know about Friday?', 'fixture', delegation_id=ticket)
        with self.assertRaises(ValueError):
            self.c.review_grounded(self.identity, 'accept', self.checks)
        self.assertEqual('awaiting_review', self.c.snapshot()['state'])

    def test_modified_identity_rejected(self):
        for key, value in [('output_sha256', 'wrong'), ('plan_revision', 9), ('result_source', 'other')]:
            with self.subTest(key=key), self.assertRaises(ValueError):
                self.c.review_grounded({**self.identity, key: value}, 'accept', self.checks)
        self.assertIsNone(self.c.snapshot()['review'])

    def test_missing_quote_no_partial_review(self):
        for field in ('source_quote', 'output_quote'):
            checks = deepcopy(self.checks)
            checks[0][field] = 'not in the recorded text'
            with self.assertRaises(ValueError):
                self.c.review_grounded(self.identity, 'accept', checks)
        self.assertEqual('awaiting_review', self.c.snapshot()['state'])

    def test_unknown_condition_cannot_accept(self):
        self.checks[0]['status'] = 'unknown'
        with self.assertRaises(ValueError):
            self.c.review_grounded(self.identity, 'accept', self.checks)

    def test_legacy_review_cannot_bypass_source_bound_cycle(self):
        with self.assertRaises(ValueError):
            self.c.review('accept', ['satisfied'], ['unrelated'], 'rationale')

    def test_missing_or_reordered_checks_rejected(self):
        with self.assertRaises(ValueError):
            self.c.review_grounded(self.identity, 'accept', [])
        self.checks[0]['condition_index'] = True
        with self.assertRaises(ValueError):
            self.c.review_grounded(self.identity, 'accept', self.checks)

    def test_changed_judgment_blocks_grounded_review(self):
        j = ConditionalJudgment('fixture', '2030-01-04')
        c = CognitiveCycle('goal', ['condition'], ['step'], task_source='source')
        c.bind_judgment('availability', j, [0])
        t = c.delegate('fixture', 'draft')
        c.receive('output', 'fixture', delegation_id=t)
        identity = c.review_identity()
        j.add_busy('busy', 'fixture', '2030-01-04', 840, 900, 'fixture')
        with self.assertRaises(ValueError):
            c.review_grounded(identity, 'accept', [{'condition_index': 0, 'status': 'satisfied', 'source_quote': 'source', 'output_quote': 'output', 'rationale': 'fixture'}])
        self.assertEqual('needs_reassessment', c.snapshot()['state'])


if __name__ == '__main__':
    unittest.main()
