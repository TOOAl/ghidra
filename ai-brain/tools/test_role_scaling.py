#!/usr/bin/env python3
import unittest
import numpy as np
from run_role_scaling import probability_metrics


class ProbabilityTests(unittest.TestCase):
    def test_accuracy_improvement_can_have_worse_loss(self):
        y=np.array([0,1,0,1])
        baseline=probability_metrics(np.full((4,2),.5),y,[.8])
        # Three correct, one very confidently wrong.
        result=probability_metrics(np.array([[.6,.4],[.4,.6],[.6,.4],[.9999,.0001]]),y,[.8])
        self.assertAlmostEqual(.75,result['accuracy'])
        self.assertGreater(result['accuracy'],baseline['accuracy'])
        self.assertGreater(result['cross_entropy'],baseline['cross_entropy'])
        self.assertEqual(1,result['abstention']['0.8']['wrong'])
        self.assertEqual(0,result['abstention']['0.8']['correct'])

    def test_all_abstain_is_not_perfect_accuracy(self):
        result=probability_metrics([[.5,.5],[.5,.5]],[0,1],[.8])
        self.assertEqual(0,result['abstention']['0.8']['coverage'])
        self.assertIsNone(result['abstention']['0.8']['accuracy_accepted'])
        self.assertAlmostEqual(.25,result['binary_brier'])

    def test_no_errors_confidence_null(self):
        result=probability_metrics([[.9,.1],[.1,.9]],[0,1],[.8])
        self.assertIsNone(result['incorrect_confidence'])
        self.assertAlmostEqual(.01,result['binary_brier'])

    def test_invalid_probabilities_rejected(self):
        for p in [[[.1,.1]],[[float('nan'),.5]],[[1.2,-.2]]]:
            with self.assertRaises(ValueError): probability_metrics(p,[0],[.8])


if __name__=='__main__': unittest.main()
