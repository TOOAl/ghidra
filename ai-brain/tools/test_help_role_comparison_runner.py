#!/usr/bin/env python3
from pathlib import Path
import subprocess
import sys
import unittest
import numpy as np
from run_help_role_comparison import TrainingView,role_pair_metrics
from brain_engine.help_comparison_model import make_comparison_condition


class ComparisonRunnerTests(unittest.TestCase):
    def test_default_is_nonexecuting(self):
        p=subprocess.run([sys.executable,str(Path(__file__).with_name('run_help_role_comparison.py'))],capture_output=True,text=True)
        self.assertEqual(p.returncode,0,p.stderr)
        self.assertIn('prepared_not_executed',p.stdout)
        self.assertIn('"max_updates": 160',p.stdout)

    def test_training_view_selects_objective_without_updates(self):
        for condition in ['C0','C1','C2','C3']:
            m,include=make_comparison_condition(condition,seed=7,embedding=1,hidden=1,head=1)
            before={k:v.copy() for k,v in m.params.items()}
            view=TrainingView(m,include)
            loss,grads=view.joint_loss_grad('ab',[0,1],[1,2],'denied')
            expected,eg=m.comparison_loss_grad('ab',[0,1],[1,2],'denied',include_state=include)
            self.assertEqual(loss,expected)
            for k in grads:
                np.testing.assert_array_equal(grads[k],eg[k]);np.testing.assert_array_equal(m.params[k],before[k])
            if not include:self.assertTrue(np.all(grads['state_bias']==0))

    def test_role_pair_metric_not_polluted_by_untrained_state(self):
        cases=[{'case_id':'one','helper':[0,1],'recipient':[1,2]}]
        section={'predictions':[{'case_id':'one','helper':[0,1],'recipient':[1,2],'state':'wrong'}]}
        self.assertEqual(role_pair_metrics(section,cases),{'role_pair_correct':1,'same_role_spans':0,'total':1})


if __name__=='__main__':unittest.main()
