#!/usr/bin/env python3
import os
os.environ.setdefault('OPENBLAS_NUM_THREADS','1')
import sys
from pathlib import Path
import tempfile
import unittest
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from brain_engine.role_interaction_learner import RoleInteractionLearner


class InteractionTests(unittest.TestCase):
    def model(self,interaction=True,bins=2):
        return RoleInteractionLearner(['<UNK>','a','b',':'],bins=bins,embedding=2,hidden=3,interaction=interaction)

    def test_gradients_including_cross_paths(self):
        pairs=[('a:b','a'),('b:a','b')];y=np.array([1,0])
        for active in (False,True):
            model=self.model(active);x=model.encode(pairs);_,g=model.gradients(x,y)
            for key,param in model.params.items():
                indices=[tuple(0 for _ in param.shape)]
                if key=='embedding': indices=[(1,0),(2,1)]
                if key=='w': indices=[(0,0),(-1,0)]
                for idx in indices:
                    old=param[idx];eps=1e-5
                    param[idx]=old+eps;plus=model.gradients(x,y)[0]
                    param[idx]=old-eps;minus=model.gradients(x,y)[0]
                    param[idx]=old
                    self.assertAlmostEqual((plus-minus)/(2*eps),g[key][idx],places=7)

    def test_control_initial_parameters_equal_and_products_zero(self):
        a=self.model(False);b=self.model(True)
        for k in a.params: np.testing.assert_array_equal(a.params[k],b.params[k])
        x=a.encode([('a:b','a')]);_,features=a.features(x)
        self.assertTrue(np.all(features[:,8:]==0))
        self.assertTrue(np.any(b.features(x)[1][:,8:]!=0))

    def test_bag_interactions_do_not_restore_lost_order(self):
        model=self.model(True,bins=1);x=model.encode([('a:b','a'),('b:a','a')])
        np.testing.assert_array_equal(*model.features(x)[1])

    def test_checkpoint_exact(self):
        model=self.model();x=model.encode([('a:b','a')])
        with tempfile.TemporaryDirectory() as tmp:
            path=Path(tmp)/'model.npz';model.save(path);loaded=RoleInteractionLearner.load(path)
        np.testing.assert_array_equal(model.forward(x)[2],loaded.forward(x)[2])
        self.assertTrue(loaded.interaction)


if __name__=='__main__': unittest.main()
