#!/usr/bin/env python3
"""Lifecycle fixtures only; not a natural-language or general reasoning exam."""
from pathlib import Path
import sys
import unittest
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from brain_engine.cognitive_cycle import CognitiveCycle, CycleStage


class CycleTests(unittest.TestCase):
    def cycle(self):
        return CognitiveCycle('합계를 확인한다', ['두 수 모두 포함', '합계가 5'], ['계산 위임', '독립 검산'])

    def received(self):
        c = self.cycle()
        c.delegate('calculator', '2+3')
        c.receive('5', 'fixture calculation')
        return c

    def test_requires_goal_conditions_plan(self):
        for args in [('', ['조건'], ['단계']), ('목표', [], ['단계']), ('목표', ['조건'], [])]:
            with self.assertRaises(ValueError):
                CognitiveCycle(*args)

    def test_result_is_not_judgment(self):
        c = self.received()
        self.assertEqual('awaiting_review', c.snapshot()['state'])
        self.assertEqual([], c.snapshot()['learning_candidates'])
        with self.assertRaises(ValueError):
            c.propose_learning('교훈', '조건')

    def test_unresolved_condition_blocks_accept(self):
        c = self.received()
        with self.assertRaises(ValueError):
            c.review('accept', ['satisfied', 'unknown'], ['fixture'], '미확인')
        self.assertEqual('awaiting_review', c.snapshot()['state'])

    def test_checks_and_evidence_required(self):
        c = self.received()
        for checks, evidence in [(['satisfied'], ['fixture']), (['satisfied'] * 2, [])]:
            with self.assertRaises(ValueError):
                c.review('accept', checks, evidence, '검토')

    def test_accept_proposes_candidate_not_proven_learning(self):
        c = self.received()
        c.review('accept', ['satisfied'] * 2, ['independent fixture: 2+3=5'], '조건별 검산')
        lesson = c.propose_learning('합계는 입력 전체를 포함해 검산한다', '정수 덧셈 과제')
        self.assertEqual('unvalidated_candidate', lesson['status'])
        self.assertFalse(lesson['ability_improvement_proven'])

    def test_revision_preserves_failed_experience(self):
        c = self.received()
        c.review('revise', ['satisfied', 'unknown'], ['fixture'], '추가 검산 필요')
        c.revise_plan(['다른 계산기로 검산'], '근거 보강')
        self.assertEqual('planned', c.snapshot()['state'])
        self.assertEqual('5', c.snapshot()['history'][0]['cycle']['result']['output'])
        self.assertIsNone(c.snapshot()['review'])

    def test_reject_does_not_admit_learning(self):
        c = self.received()
        c.review('reject', ['satisfied', 'violated'], ['fixture'], '오류')
        with self.assertRaises(ValueError):
            c.propose_learning('부정확한 교훈', '모든 상황')

    def test_worker_snapshot_cannot_mutate_core(self):
        c = self.received()
        s = c.snapshot()
        s['plan'].clear()
        s['state'] = 'reviewed'
        self.assertEqual('awaiting_review', c.snapshot()['state'])
        self.assertEqual(2, len(c.snapshot()['plan']))

    def test_malformed_unhashable_review_values_fail_closed(self):
        c = self.received()
        with self.assertRaises(ValueError):
            c.review([], ['satisfied', 'satisfied'], ['fixture'], 'review')
        with self.assertRaises(ValueError):
            c.review('accept', [['satisfied'], 'satisfied'], ['fixture'], 'review')
        self.assertEqual('awaiting_review', c.snapshot()['state'])

    def test_fragment_without_source_uses_content_not_undefined_name(self):
        class RecordingKnowledgeBase:
            fragment = None
            source_text = None

            def add_fragment(self, fragment, *, source_text):
                self.fragment = fragment
                self.source_text = source_text

        kb = RecordingKnowledgeBase()
        stage = CycleStage(kb, stage_type='problem')
        fragment_id = stage._add_fragment('generated fallback source')
        self.assertTrue(fragment_id.startswith('frag_'))
        self.assertEqual('generated fallback source', kb.source_text)


if __name__ == '__main__':
    unittest.main()
