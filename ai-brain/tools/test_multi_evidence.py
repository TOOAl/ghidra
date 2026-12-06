#!/usr/bin/env python3
import unittest,tempfile
from pathlib import Path
import numpy as np
from run_multi_evidence import make_cases,MultiEvidenceLearner,RoleEvidenceLearner,evaluate,check_prediction

from brain_engine.role_interaction_learner import RoleInteractionLearner


class MultiTests(unittest.TestCase):
    def test_typed_scope_duplicate_and_conflict(self):
        q={'event':'a','role':'sender','value':'A'}
        a={'id':'1','event':'a','fields':{'sender':'A'}}
        b={'id':'2','event':'a','fields':{'sender':'B'}}
        self.assertEqual('unknown',evaluate([],q)['state'])
        self.assertEqual('supported',evaluate([a,dict(a,id='3')],q)['state'])
        self.assertEqual('conflict',evaluate([a,b],q)['state'])
        self.assertEqual('supported',evaluate([a,dict(b,event='other')],q)['state'])
        self.assertEqual('blocked',check_prediction([a,b],q,'supported')['status'])
        with self.assertRaises(ValueError): evaluate([a,a],q)

    def test_generator_conflict_vs_unknown(self):
        source=[{'record_group':'가람->나래','claim':'발신자: 가람.'}]
        rows={r['condition']:r for r in make_cases(source)}
        self.assertEqual(3,rows['conflict']['label'])
        self.assertEqual(2,rows['only_other_event']['label'])
        self.assertEqual(2,rows['missing_role']['label'])
        self.assertEqual(0,rows['duplicate']['label'])

    def model(self):
        vocab=['<UNK>','a','b',':']
        base=RoleInteractionLearner(vocab,bins=2,embedding=2,hidden=3)
        return MultiEvidenceLearner(vocab,RoleEvidenceLearner(vocab,base))

    def test_four_class_gradients(self):
        model=self.model();x=model.encode([('a:b','a'),('a:b','b'),('','a'),('a:bb:a','a')]);y=np.arange(4)
        _,g=model.gradients(x,y)
        for key,param in model.params.items():
            idx=(1,0) if key=='embedding' else tuple(0 for _ in param.shape)
            old=param[idx];eps=1e-5
            param[idx]=old+eps;plus=model.gradients(x,y)[0]
            param[idx]=old-eps;minus=model.gradients(x,y)[0];param[idx]=old
            self.assertAlmostEqual((plus-minus)/(2*eps),g[key][idx],places=7)

    def test_four_class_checkpoint(self):
        model=self.model();x=model.encode([('a:b','a')])
        with tempfile.TemporaryDirectory() as tmp:
            path=Path(tmp)/'m.npz';model.save(path);other=MultiEvidenceLearner.load(path)
        np.testing.assert_array_equal(model.forward(x)[2],other.forward(x)[2])
        self.assertEqual((1,4),other.forward(x)[2].shape)


if __name__=='__main__': unittest.main()
