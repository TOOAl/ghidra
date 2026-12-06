#!/usr/bin/env python3
import unittest
from audit_attribution_identifiability import audit


class IdentifiabilityTests(unittest.TestCase):
    def test_same_observation_cannot_disambiguate_actual_speaker(self):
        result=audit()
        self.assertFalse(result['model_installed'])
        self.assertEqual(result['origin'],'logical_counterexample_not_real_world_observation')
        self.assertTrue(result['same_observable_input_for_both'])
        self.assertEqual(result['predicted_referent_from_unverified_claim'],'하린')
        self.assertEqual([w['correct_if_answered'] for w in result['worlds']],[True,False])
        self.assertEqual(result['always_hold_worlds_correctly_answered'],0)


if __name__=='__main__':unittest.main()
