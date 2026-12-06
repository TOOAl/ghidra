#!/usr/bin/env python3
from copy import deepcopy
from pathlib import Path
import subprocess
import sys
import unittest
import numpy as np
from prepare_single_help_trial import build_cases, OUTPUT
from run_single_help_trial import load_trial, run_condition, evaluate


class FakeModel:
    """Numerical plumbing fixture, not a language model."""
    def __init__(self):self.params={'embedding':np.ones(1),'f_w':np.ones(1),'head_w':np.ones(1),'state_w':np.ones(1)}
    def joint_loss_grad(self,*args):return 1.,{k:np.ones_like(v) for k,v in self.params.items()}
    def predict_components(self,text):return {'helper':{'span':[0,1]},'recipient':{'span':[1,2]},'clause_state':'affirmed'}


class TrialTests(unittest.TestCase):
    def test_generated_data_counts_targets_and_family_separation(self):
        config,cases,manifest=load_trial();self.assertEqual(cases,build_cases());self.assertEqual(len(cases),48)
        groups={}
        for c in cases:
            groups.setdefault(c['family_id'],set()).add(c['split'])
            self.assertNotEqual(c['helper'],c['recipient'])
            self.assertEqual(len(c['text'][slice(*c['helper'])]),2)
        self.assertTrue(all(len(s)==1 for s in groups.values()))
        self.assertEqual(sum(c['split']=='train' for c in cases),24)
        self.assertFalse(config['training_authorized_in_this_preparation'])

    def test_default_cli_does_not_train_or_create_run(self):
        script=Path(__file__).with_name('run_single_help_trial.py')
        p=subprocess.run([sys.executable,str(script)],capture_output=True,text=True)
        self.assertEqual(p.returncode,0,p.stderr)
        self.assertIn('validated_not_executed',p.stdout)

    def rows(self):
        return [{'case_id':s,'split':s,'surface':0,'text':'ab','helper':[0,1],'recipient':[1,2],'clause_state':'affirmed'} for s in ['train','observed_development']]

    def test_batch_budget_and_frozen_encoder_numeric_fixture(self):
        config={'seed':7,'learning_rate':.003,'updates_per_condition':1,'batch_size':2}
        for condition in ['full','frozen_encoder']:
            model=FakeModel();before=deepcopy(model.params)
            result=run_condition(model,self.rows(),condition,config,lambda:None,lambda r:None)
            self.assertEqual(result['updates_completed'],1);self.assertEqual(result['training_text_exposures'],2)
            self.assertEqual(result['status'],'complete')
            self.assertFalse(np.array_equal(model.params['head_w'],before['head_w']))
            self.assertEqual(np.array_equal(model.params['embedding'],before['embedding']),condition=='frozen_encoder')
            self.assertEqual(np.array_equal(model.params['f_w'],before['f_w']),condition=='frozen_encoder')

    def test_time_guard_stops_before_any_optimizer_step(self):
        model=FakeModel();before=deepcopy(model.params);progress=[]
        def guard():raise TimeoutError('fixture')
        with self.assertRaises(TimeoutError):run_condition(model,self.rows(),'full',{'seed':7,'learning_rate':.003,'updates_per_condition':1,'batch_size':2},guard,lambda r:progress.append(r))
        self.assertEqual(progress[0]['updates_completed'],0)
        for k in before:np.testing.assert_array_equal(before[k],model.params[k])

    def test_metrics_have_text_denominator_and_predictions(self):
        metrics=evaluate(FakeModel(),self.rows(),lambda:None)
        self.assertEqual(metrics['counts']['all']['total'],2)
        self.assertEqual(metrics['counts']['all']['joint'],2)
        self.assertEqual(metrics['counts']['all']['false_null'],0)
        self.assertEqual(len(metrics['predictions']),2)


if __name__=='__main__':unittest.main()
