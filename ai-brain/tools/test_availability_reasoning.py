#!/usr/bin/env python3
"""Quantified interval reasoning fixtures, not a general language exam."""
from pathlib import Path
import sys
import unittest
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from brain_engine.conditional_judgment import ConditionalJudgment
from brain_engine.cognitive_cycle import CognitiveCycle


class AvailabilityTests(unittest.TestCase):
    def new(self):
        return ConditionalJudgment('fixture', '2030-01-04', 720, 900)

    def add(self, j, key, start, end, available=True, person='fixture', date='2030-01-04'):
        fn = j.add_available if available else j.add_busy
        fn(key, person, date, start, end, 'hypothetical explicit interval assertion')

    def current(self, j):
        return j.snapshot()['current']

    def test_partial_does_not_prove_universal(self):
        j = self.new(); self.add(j, 'partial', 720, 780)
        self.assertEqual('unsupported_not_established_false', self.current(j)['verdict'])
        self.assertEqual([[780, 900]], self.current(j)['uncovered_intervals'])

    def test_adjacent_intervals_cover_whole_claim(self):
        j = self.new(); self.add(j, 'a', 720, 780); self.add(j, 'b', 780, 900)
        self.assertEqual('supported_under_recorded_assumptions', self.current(j)['verdict'])
        self.assertEqual([], self.current(j)['uncovered_intervals'])
        self.assertFalse(self.current(j)['world_truth_verified'])

    def test_small_gap_still_missing(self):
        j = self.new(); self.add(j, 'a', 720, 780); self.add(j, 'b', 781, 900)
        self.assertEqual([[780, 781]], self.current(j)['uncovered_intervals'])

    def test_overlap_and_order_do_not_change_coverage(self):
        j = self.new(); self.add(j, 'later', 760, 940); self.add(j, 'earlier', 700, 800)
        self.assertEqual('supported_under_recorded_assumptions', self.current(j)['verdict'])

    def test_positive_negative_overlap_exposes_inconsistency(self):
        j = self.new(); self.add(j, 'yes', 720, 900); self.add(j, 'no', 840, 900, False)
        r = self.current(j)
        self.assertEqual('inconsistent_evidence_under_recorded_assumptions', r['verdict'])
        self.assertEqual([{'available':'yes','unavailable':'no','overlap':[840,900]}], r['evidence_conflicts'])

    def test_disjoint_facts_are_not_inconsistent_but_refute_universal(self):
        j = self.new(); self.add(j, 'yes', 720, 780); self.add(j, 'no', 840, 900, False)
        self.assertEqual('contradicted_under_recorded_assumptions', self.current(j)['verdict'])
        self.assertEqual([], self.current(j)['evidence_conflicts'])

    def test_scope_mismatch_and_unknown_do_not_supply_coverage(self):
        j = self.new(); self.add(j, 'other', 720, 900, person='other', date=None)
        self.add(j, 'unknown', 720, 900, person=None)
        r = self.current(j)
        self.assertEqual(['other'], r['irrelevant_to_claim'])
        self.assertEqual(['unknown'], r['unresolved_scope'])
        self.assertEqual([[720,900]], r['uncovered_intervals'])

    def test_retraction_reopens_gap(self):
        j = self.new(); self.add(j, 'a', 720, 780); self.add(j, 'b', 780, 900)
        j.withdraw('b', 'fixture correction')
        self.assertEqual('unsupported_not_established_false', self.current(j)['verdict'])
        self.assertEqual('supported_under_recorded_assumptions', j.snapshot()['history'][-2]['verdict'])

    def test_new_support_invalidates_linked_plan(self):
        j = self.new(); c = CognitiveCycle('goal',['condition'],['step']); c.bind_judgment('availability',j,[0])
        self.add(j, 'full',720,900)
        self.assertEqual('needs_reassessment', c.snapshot()['state'])
        self.assertEqual('supported_under_recorded_assumptions', c.snapshot()['judgment_dependencies']['availability']['observed']['verdict'])

    def test_coverage_matches_discrete_minute_oracle_for_small_domain(self):
        # Different algorithm: enumerate individual minute cells, not interval merging.
        for a in range(10,14):
            for b in range(a+1,15):
                for c in range(10,14):
                    for d in range(c+1,15):
                        j = ConditionalJudgment('fixture','2030-01-04',10,14)
                        self.add(j,'a',a,b); self.add(j,'b',c,d)
                        covered = set(range(a,b)) | set(range(c,d))
                        expected = set(range(10,14)) <= covered
                        self.assertEqual(expected, self.current(j)['verdict']=='supported_under_recorded_assumptions')


if __name__ == '__main__':
    unittest.main()
