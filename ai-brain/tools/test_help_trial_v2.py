#!/usr/bin/env python3
from pathlib import Path
import hashlib
import json
import sys
import unittest
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from brain_engine.help_comparison_model import HelpComparisonModel
from prepare_single_help_trial_v2 import build_cases


class V2DataTests(unittest.TestCase):
    def test_v2_train_has_both_orders_dev_unchanged(self):
        cases=build_cases()
        train=[c for c in cases if c['split']=='train']
        dev=[c for c in cases if c['split']=='observed_development']
        self.assertEqual(len(train),48)
        self.assertEqual(len(dev),24)
        # train must have both surfaces for every family/direction/state
        self.assertEqual(sum(1 for c in train if c['surface']==0),24)
        self.assertEqual(sum(1 for c in train if c['surface']==1),24)
        # dev texts must match v1 exactly (same 24 texts)
        v1=json.loads((Path(__file__).resolve().parents[1]/'state/language_understanding/single_help_trial01/cases.json').read_text())
        v1_dev=sorted(c['text'] for c in v1 if c['split']=='observed_development')
        v2_dev=sorted(c['text'] for c in dev)
        self.assertEqual(v1_dev,v2_dev)
        # position shortcut impossible: helper-first and helper-second both in train
        helper_first=sum(1 for c in train if c['helper'][0]<c['recipient'][0])
        self.assertEqual(helper_first,24)
        # spans valid codepoint ranges
        for c in cases:
            for role in ['helper','recipient']:
                a,b=c[role]
                self.assertTrue(0<=a<b<=len(c['text']))
                self.assertEqual(c['text'][a:b],c['text'][c['helper'][0]:c['helper'][1]] if role=='helper' else c['text'][c['recipient'][0]:c['recipient'][1]])

    def test_state_weight_scales_loss_and_gradients(self):
        m=HelpComparisonModel(role_heads='shared',seed=7,embedding=1,hidden=1,head=1,helper_question='h',recipient_question='r')
        loss1,g1=m.comparison_loss_grad('ab',[0,1],[1,2],'denied',include_state=True,state_weight=1.0)
        loss03,g03=m.comparison_loss_grad('ab',[0,1],[1,2],'denied',include_state=True,state_weight=0.3)
        loss_role,g_role=m.comparison_loss_grad('ab',[0,1],[1,2],'denied',include_state=False)
        # weighted loss = role + w*state; check linear scaling of state component
        # loss1 - loss_role should be 1.0*state, loss03-loss_role 0.3*state
        state_component=loss1-loss_role
        self.assertAlmostEqual(loss03-loss_role,0.3*state_component,delta=1e-12)
        # gradients scale similarly for state params
        for k in ['state_w','state_bias']:
            np.testing.assert_allclose(g03[k]-g_role[k],0.3*(g1[k]-g_role[k]),rtol=1e-10,atol=1e-12)
        # role-only has zero state grads
        self.assertTrue(np.all(g_role['state_w']==0))
        with self.assertRaises(ValueError):
            m.comparison_loss_grad('ab',[0,1],[1,2],'denied',include_state=True,state_weight=-1)


if __name__=='__main__':unittest.main()
