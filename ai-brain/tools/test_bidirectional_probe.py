#!/usr/bin/env python3
from pathlib import Path
import sys
import unittest
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from brain_engine.bidirectional_probe import BidirectionalProbe, forward


class ProbeTests(unittest.TestCase):
    def test_forward_rule(self):
        self.assertTrue(forward(dict(a_available=True,b_available=True,room_available=True)))
        self.assertFalse(forward(dict(a_available=True,b_available=True,room_available=False)))

    def test_negative_outcome_has_multiple_explanations(self):
        result=BidirectionalProbe().observe('event','meeting_occurs',False)
        self.assertEqual(7,result['candidate_count'])
        self.assertEqual({},result['forced_conditions_under_model'])
        self.assertFalse(result['real_cause_established'])

    def test_positive_outcome_implies_conditions_only_under_toy_rule(self):
        result=BidirectionalProbe().observe('event','meeting_occurs',True)
        self.assertEqual(1,result['candidate_count'])
        self.assertTrue(all(result['forced_conditions_under_model'].values()))
        self.assertFalse(result['real_cause_established'])

    def test_missing_observation_not_false(self):
        result=BidirectionalProbe().snapshot()
        self.assertEqual(8,result['candidate_count'])
        self.assertEqual([False,True],result['possible_outcomes_under_model'])
        with self.assertRaises(ValueError):
            BidirectionalProbe().observe('unknown','room_available',None)

    def test_question_has_discriminating_branches(self):
        result=BidirectionalProbe().observe('event','meeting_occurs',False)
        question=result['next_condition_to_check']
        self.assertEqual(7,question['false_branch_count']+question['true_branch_count'])
        self.assertEqual(4,question['worst_case_remaining'])

    def test_fresh_observation_reduces_candidates_not_certifies_cause(self):
        s=BidirectionalProbe()
        s.observe('event','meeting_occurs',False)
        result=s.observe('room','room_available',False)
        self.assertEqual(4,result['candidate_count'])
        self.assertNotIn('a_available',result['forced_conditions_under_model'])
        self.assertFalse(result['real_cause_established'])

    def test_contradiction_is_exposed_and_retraction_recomputes(self):
        s=BidirectionalProbe()
        s.observe('room1','room_available',False)
        bad=s.observe('room2','room_available',True)
        self.assertEqual(0,bad['candidate_count'])
        self.assertEqual(['room_available'],bad['conflicting_observation_fields'])
        good=s.retract('room2')
        self.assertEqual(4,good['candidate_count'])
        self.assertFalse(good['observations']['room2']['active'])

    def test_wrong_model_or_missing_condition_not_patched_with_fiction(self):
        s=BidirectionalProbe()
        for key in ('a_available','b_available','room_available'):
            s.observe(key,key,True)
        result=s.observe('event','meeting_occurs',False)
        self.assertEqual('inconsistent_under_supplied_model',result['status'])
        self.assertEqual([],result['conflicting_observation_fields'])
        self.assertIsNone(result['next_condition_to_check'])

    def test_evidence_not_silently_replaced_and_snapshots_copied(self):
        s=BidirectionalProbe()
        snap=s.observe('r','room_available',True)
        snap['observations']['r']['value']=False
        self.assertTrue(s.snapshot()['observations']['r']['value'])
        with self.assertRaises(ValueError):
            s.observe('r','room_available',False)


if __name__=='__main__':
    unittest.main()
