#!/usr/bin/env python3
from pathlib import Path
import sys
import unittest
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from brain_engine.help_comparison_model import HelpComparisonModel,ROLE_HEAD_KEYS,question_sensitivity,make_comparison_condition
from brain_engine.single_help_model import SingleHelpModel


def tiny(route='shared'):
    return HelpComparisonModel(role_heads=route,seed=7,embedding=1,hidden=1,head=1,helper_question='h',recipient_question='r')


class ComparisonTests(unittest.TestCase):
    def test_shared_path_exactly_matches_original(self):
        m=tiny();b=SingleHelpModel(seed=7,embedding=1,hidden=1,head=1,helper_question='h',recipient_question='r')
        la,ga=m.joint_loss_grad('ab',[0,1],[1,2],'denied');lb,gb=b.joint_loss_grad('ab',[0,1],[1,2],'denied')
        self.assertEqual(la,lb)
        for k in ga:np.testing.assert_array_equal(ga[k],gb[k])
        self.assertEqual(m.predict_components('ab')['helper'],b.predict_components('ab')['helper'])

    def test_identical_initial_heads_not_aliases_or_parameter_swapping(self):
        m=tiny('separate');before={k:v.copy() for k,v in m.params.items()}
        for k in ROLE_HEAD_KEYS:
            np.testing.assert_array_equal(m.params[k],m.params['recipient__'+k])
            self.assertFalse(np.shares_memory(m.params[k],m.params['recipient__'+k]))
        m.role_forward('ab','helper');m.role_forward('ab','recipient');m.predict_components('ab')
        for k in before:np.testing.assert_array_equal(m.params[k],before[k])
        _,g=m.role_loss_grad('ab','recipient',[1,2])
        for k in ROLE_HEAD_KEYS:np.testing.assert_array_equal(g[k],np.zeros_like(g[k]))
        self.assertTrue(any(np.any(g['recipient__'+k]) for k in ROLE_HEAD_KEYS))

    def test_separate_joint_finite_difference(self):
        m=tiny('separate');eps=1e-5
        for include in [False,True]:
            _,g=m.comparison_loss_grad('ab',[0,1],[1,2],'conditional',include_state=include)
            for key,param in m.params.items():
                indices=list(np.ndindex(param.shape)) if key!='embedding' else [(ord(c),0) for c in 'abhr']
                for ix in indices:
                    old=param[ix]
                    param[ix]=old+eps;plus=m.comparison_loss_grad('ab',[0,1],[1,2],'conditional',include_state=include)[0]
                    param[ix]=old-eps;minus=m.comparison_loss_grad('ab',[0,1],[1,2],'conditional',include_state=include)[0]
                    param[ix]=old
                    self.assertAlmostEqual((plus-minus)/(2*eps),g[key][ix],delta=2e-8)

    def test_role_only_does_not_supervise_state_and_gradients_add(self):
        m=tiny('separate')
        _,g=m.comparison_loss_grad('ab',[0,1],[1,2],'denied',include_state=False)
        _,hg=m.role_loss_grad('ab','helper',[0,1]);_,rg=m.role_loss_grad('ab','recipient',[1,2])
        for k in g:np.testing.assert_array_equal(g[k],.5*(hg[k]+rg[k]))
        self.assertTrue(np.all(g['state_w']==0));self.assertTrue(np.all(g['state_bias']==0))

    def test_parameter_capacity_and_fixed_branch_question_probe(self):
        shared=HelpComparisonModel(seed=7);separate=HelpComparisonModel(seed=7,role_heads='separate')
        self.assertEqual(sum(v.size for v in shared.params.values()),62534)
        self.assertEqual(sum(v.size for v in separate.params.values()),79241)
        m=tiny('separate');before={k:v.copy() for k,v in m.params.items()}
        for role in ['helper','recipient']:
            result=question_sensitivity(m,'ab',role)
            self.assertEqual(result['role_branch'],role);self.assertGreaterEqual(result['full_tv'],0)
        for k in before:np.testing.assert_array_equal(m.params[k],before[k])

    def test_four_conditions_have_paired_initialization_and_declared_changes(self):
        conditions={k:make_comparison_condition(k,seed=7,embedding=1,hidden=1,head=1) for k in ['C0','C1','C2','C3']}
        base=conditions['C0'][0]
        for key,(model,include_state) in conditions.items():
            self.assertEqual(include_state,key=='C0')
            self.assertEqual(model.role_heads,'separate' if key=='C3' else 'shared')
            for name in base.params:np.testing.assert_array_equal(base.params[name],model.params[name])
        self.assertEqual(conditions['C2'][0].helper_question,'H')
        self.assertEqual(conditions['C2'][0].recipient_question,'R')
        with self.assertRaises(ValueError):make_comparison_condition('C1',helper_question='changed')

    def test_invalid_route_role_and_supervision_rejected(self):
        with self.assertRaises(ValueError):HelpComparisonModel(role_heads='magic')
        m=tiny()
        with self.assertRaises(ValueError):m.role_loss_grad('ab','other',[0,1])
        with self.assertRaises(ValueError):m.role_loss_grad('ab','helper',None)
        with self.assertRaises(ValueError):m.comparison_loss_grad('ab',[0,1],[1,2],'denied',include_state=1)


if __name__=='__main__':unittest.main()
