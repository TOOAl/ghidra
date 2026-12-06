#!/usr/bin/env python3
from pathlib import Path
import sys
import unittest
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from brain_engine.rule_space_review import RuleSpaceReview, rule_tables, STATES


class RuleSpaceTests(unittest.TestCase):
    def test_primary_tables_subset_and_deduplicated(self):
        self.assertEqual(8,len(rule_tables('conjunction')))
        self.assertEqual(256,len(rule_tables('universal')))
        self.assertTrue(set(rule_tables('conjunction'))<=set(rule_tables('expanded')))
        self.assertEqual(len(rule_tables('expanded')),len(set(rule_tables('expanded'))))

    def test_agreement_in_small_family_can_be_wrong(self):
        narrow=RuleSpaceReview('conjunction')
        wide=RuleSpaceReview('expanded')
        for model in (narrow,wide): model.observe((True,False,False),False)
        self.assertIs(narrow.predict((False,False,False))['prediction'],False)
        self.assertIsNone(wide.predict((False,False,False))['prediction'])
        # Hidden not-first-feature rule would make the actual target True.

    def test_universal_abstains_on_unseen_rows_even_with_many_observations(self):
        model=RuleSpaceReview('universal')
        for x in STATES[:-1]: model.observe(x,all(x))
        self.assertEqual(2,len(model.candidates()))
        self.assertIsNone(model.predict(STATES[-1])['prediction'])
        self.assertIs(model.predict(STATES[0])['prediction'],False)

    def test_universal_does_not_solve_contradictory_labels(self):
        model=RuleSpaceReview('universal')
        model.observe(STATES[0],True)
        model.observe(STATES[0],False)
        result=model.predict(STATES[-1])
        self.assertEqual('inconsistent_with_observations',result['status'])
        self.assertEqual(0,result['candidate_count'])

    def test_expanded_still_not_all_boolean_rules(self):
        # Three-way parity lies outside the chosen expanded family.
        model=RuleSpaceReview('expanded')
        for x in STATES: model.observe(x,sum(x)%2==1)
        self.assertEqual([],list(model.candidates()))

    def test_partial_input_is_not_filled_with_false(self):
        with self.assertRaises(ValueError):
            RuleSpaceReview().predict((None,True,False))
        with self.assertRaises(ValueError):
            rule_tables('unknown')


if __name__=='__main__':
    unittest.main()
