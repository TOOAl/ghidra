import sys
import unittest
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from brain_engine.language_forge_policy import review_development_axes


class LanguagePolicyTests(unittest.TestCase):
    def setUp(self):
        self.base={'total':24,'role_pair':19,'state':21,'joint':17,'null_role':0}
        self.flags={'same_cases':True,'independently_reviewed':False,
                    'unexposed':False,'rights_verified':False}

    def test_state_gain_cannot_hide_role_and_joint_regression(self):
        result=review_development_axes(self.base,{'total':24,'role_pair':14,'state':23,
                                                  'joint':11,'null_role':0},**self.flags)
        self.assertIn('role_pair_regression',result['reasons'])
        self.assertIn('joint_regression',result['reasons'])
        self.assertFalse(result['may_install_weights'])

    def test_encoder_intervention_cannot_hide_state_regression(self):
        result=review_development_axes(self.base,{'total':24,'role_pair':18,'state':7,
                                                  'joint':4,'null_role':0},**self.flags)
        self.assertIn('scope_state_regression',result['reasons'])

    def test_perfect_caller_claims_do_not_authorize(self):
        better=dict(self.base,role_pair=20,joint=18)
        result=review_development_axes(self.base,better,same_cases=True,
                independently_reviewed=True,unexposed=True,rights_verified=True)
        self.assertEqual(result['decision'],'requires_artifact_and_human_audit')
        self.assertFalse(result['may_install_weights'])

    def test_population_and_null_fail_closed(self):
        result=review_development_axes(self.base,dict(self.base,total=25),**self.flags)
        self.assertEqual(result['decision'],'blocked_incomparable_cases')
        r=review_development_axes(self.base,dict(self.base,null_role=1),**self.flags)
        self.assertIn('more_uncalibrated_nulls',r['reasons'])
        with self.assertRaises(ValueError):
            review_development_axes(self.base,dict(self.base,joint=24),**self.flags)


if __name__=='__main__':unittest.main()
