#!/usr/bin/env python3
import os
os.environ.setdefault('OPENBLAS_NUM_THREADS','1')
from pathlib import Path
import tempfile
import unittest
import numpy as np
from run_role_diagnostics import collisions,AdamUpdates


class DiagnosticTests(unittest.TestCase):
    def test_conflicting_representation_accuracy_ceiling(self):
        d=collisions(['x','x','y','y'],[0,1,1,1])
        self.assertEqual(1,d['conflicting_groups'])
        self.assertEqual(0.75,d['maximum_deterministic_accuracy'])
        self.assertEqual(1,collisions(['x','y'],[0,1])['maximum_deterministic_accuracy'])

    def test_adam_first_step_closed_form(self):
        p={'w':np.array([1.,2.])};a=AdamUpdates(p,rate=.01)
        g=np.array([2.,-3.]);a.apply(p,{'w':g})
        np.testing.assert_allclose(p['w'],np.array([1.,2.])-.01*g/(abs(g)+1e-8))
        self.assertEqual(1,a.step)

    def test_optimizer_state_resume(self):
        p={'w':np.array([1.,2.])};a=AdamUpdates(p)
        a.apply(p,{'w':np.array([.3,-.1])})
        with tempfile.TemporaryDirectory() as t:
            path=Path(t)/'adam.npz';a.save(path)
            q={k:v.copy() for k,v in p.items()};b=AdamUpdates.load(path,q)
        for gradient in [np.array([-.2,.4]),np.array([.7,-.5])]:
            a.apply(p,{'w':gradient});b.apply(q,{'w':gradient})
        np.testing.assert_array_equal(p['w'],q['w'])
        self.assertEqual(a.step,b.step)


if __name__=='__main__': unittest.main()
