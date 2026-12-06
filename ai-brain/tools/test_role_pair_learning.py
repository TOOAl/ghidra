#!/usr/bin/env python3
import os
os.environ.setdefault('OPENBLAS_NUM_THREADS','1')
import unittest
import numpy as np
from run_role_pair_learning import gradients,sample_pairs,validate_pairs,RoleInteractionLearner
from brain_engine.role_pair_objective import loss_delta


class PairTests(unittest.TestCase):
    def test_ce_path_matches_existing_implementation(self):
        model=RoleInteractionLearner(['<UNK>','a','b',':'],bins=2,embedding=2,hidden=3)
        x=model.encode([('a:b','a'),('a:b','b')]);y=np.array([1,0])
        loss,g,_=gradients(model,x,y,0);old,og=model.gradients(x,y)
        self.assertAlmostEqual(old,loss)
        for k in g: np.testing.assert_allclose(g[k],og[k],atol=1e-14)

    def test_rank_gradients_numerically(self):
        model=RoleInteractionLearner(['<UNK>','a','b',':'],bins=2,embedding=2,hidden=3)
        x=model.encode([('a:b','a'),('a:b','b')]);y=np.array([1,0])
        _,g,_=gradients(model,x,y,1)
        for key,param in model.params.items():
            indices=[tuple(0 for _ in param.shape)]
            if key=='embedding': indices=[(1,0),(2,1)]
            if key=='w': indices=[(0,0),(-1,0)]
            for idx in indices:
                old=param[idx];eps=1e-5
                param[idx]=old+eps;plus=gradients(model,x,y,1)[0]
                param[idx]=old-eps;minus=gradients(model,x,y,1)[0]
                param[idx]=old
                self.assertAlmostEqual((plus-minus)/(2*eps),g[key][idx],places=7)

    def test_sampling_pairs_and_invalid_annotations(self):
        ids=sample_pairs(np.random.default_rng(7),168,64)
        np.testing.assert_array_equal(ids[1::2],ids[::2]+1)
        self.assertTrue(np.all(ids[::2]%2==0))
        for n,b in [(3,64),(4,3),(0,64)]:
            with self.assertRaises(ValueError): sample_pairs(np.random.default_rng(),n,b)
        a={'premise':'r','claim':'role: A','label':1};b={'premise':'r','claim':'role: B','label':0}
        validate_pairs([a,b])
        with self.assertRaises(ValueError): validate_pairs([a,dict(b,premise='other')])

    def test_pair_order_invariance_and_extreme_logits(self):
        logits=np.array([[2.,-1.],[-2.,1.]])
        loss,d,_=loss_delta(logits,np.array([0,1]),1)
        reversed_loss,rd,_=loss_delta(logits[::-1],np.array([1,0]),1)
        self.assertAlmostEqual(loss,reversed_loss)
        np.testing.assert_allclose(d,rd[::-1])
        loss,d,_=loss_delta(np.array([[1000.,-1000.],[-1000.,1000.]]),np.array([1,0]),1)
        self.assertTrue(np.isfinite(loss));self.assertTrue(np.isfinite(d).all())


if __name__=='__main__': unittest.main()
