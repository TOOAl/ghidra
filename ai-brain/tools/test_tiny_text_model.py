#!/usr/bin/env python3
import os
os.environ.setdefault('OPENBLAS_NUM_THREADS','1')
import sys
from pathlib import Path
import tempfile
import unittest
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from brain_engine.tiny_text_model import TinyTextModel


class TextModelTests(unittest.TestCase):
    def setUp(self):
        self.model=TinyTextModel(['<UNK>','<BOS>','a','b','\n'],context=3,embedding=2,hidden=4)
        self.x,self.y=self.model.examples(['aba','bab'])

    def test_gradient_finite_difference_all_parameter_families(self):
        _,grads=self.model.gradients(self.x,self.y)
        for name,param in self.model.params.items():
            index=tuple(0 for _ in param.shape)
            # Embedding BOS gets used in the tiny examples.
            if name=='embedding': index=(1,0)
            old=param[index];eps=1e-5
            param[index]=old+eps;plus=self.model.gradients(self.x,self.y)[0]
            param[index]=old-eps;minus=self.model.gradients(self.x,self.y)[0]
            param[index]=old
            self.assertAlmostEqual((plus-minus)/(2*eps),grads[name][index],places=7)

    def test_checkpoint_exact_resume_including_rng(self):
        self.model.train(self.x,self.y,steps=2)
        with tempfile.TemporaryDirectory() as tmp:
            path=Path(tmp)/'model.npz';self.model.save(path)
            loaded=TinyTextModel.load(path)
        self.model.train(self.x,self.y,steps=4)
        loaded.train(self.x,self.y,steps=4)
        self.assertEqual(self.model.updates,loaded.updates)
        for key in loaded.params: np.testing.assert_array_equal(self.model.params[key],loaded.params[key])

    def test_learning_reduces_training_loss_on_fixture(self):
        before=self.model.evaluate(self.x,self.y)['mean_cross_entropy']
        self.model.train(self.x,self.y,steps=50)
        self.assertLess(self.model.evaluate(self.x,self.y)['mean_cross_entropy'],before)

    def test_audit_does_not_expand_vocabulary_or_change_weights(self):
        before={k:v.copy() for k,v in self.model.params.items()}
        x,y=self.model.examples(['z'])
        self.assertEqual(0,y[0])
        self.assertEqual(0.5,self.model.evaluate(x,y)['unknown_fraction'])
        for k in before: np.testing.assert_array_equal(before[k],self.model.params[k])
        self.assertNotIn('z',self.model.lookup)

    def test_history_never_contains_current_target(self):
        x,y=self.model.examples(['ab'])
        np.testing.assert_array_equal(x[0],[1,1,1])
        self.assertEqual(2,y[0])
        np.testing.assert_array_equal(x[1],[1,1,2])
        self.assertEqual(3,y[1])


if __name__=='__main__': unittest.main()
