#!/usr/bin/env python3
import unittest
from run_actor_scope_trial import audit as dev
from audit_actor_scope_stress import audit as stress


class ActorScopeTrialTests(unittest.TestCase):
    def test_development_gain_and_post_result_failure_both_visible(self):
        d=dev();s=stress()
        self.assertEqual((d['total'],d['candidate_correct'],d['baseline_correct'],d['nearest_correct']),(6,6,3,3))
        self.assertEqual((s['total'],s['correct'],s['wrong_answered']),(4,2,2))
        self.assertFalse(d['model_installed']);self.assertFalse(s['model_installed'])


if __name__=='__main__':unittest.main()
