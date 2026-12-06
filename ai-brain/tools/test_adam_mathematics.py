#!/usr/bin/env python3
import sys,unittest,tempfile
from pathlib import Path
import numpy as np
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from brain_engine.gradient_updates import AdamUpdates


class AdamMathematicsTests(unittest.TestCase):
    def test_three_steps_match_independent_algorithm_one(self):
        params={'w':np.array([1.,-2.])};opt=AdamUpdates(params,rate=.003,beta1=.8,beta2=.95,epsilon=1e-7)
        expected=params['w'].copy();history=[]
        for t,g in enumerate([np.array([2.,-1.]),np.array([-.5,0.]),np.array([1.,3.])],1):
            history.append(g)
            # Expand moving moments directly from all previous gradients.
            m=sum((1-.8)*.8**(t-1-i)*v for i,v in enumerate(history))
            v=sum((1-.95)*.95**(t-1-i)*a*a for i,a in enumerate(history))
            expected-=.003*(m/(1-.8**t))/(np.sqrt(v/(1-.95**t))+1e-7)
            opt.apply(params,{'w':g});np.testing.assert_allclose(params['w'],expected,rtol=1e-14,atol=1e-14)
        self.assertEqual(3,opt.step)

    def test_saved_moments_resume_matches_uninterrupted(self):
        p={'w':np.array([1.,2.])};opt=AdamUpdates(p);opt.apply(p,{'w':np.array([2.,-3.])})
        with tempfile.TemporaryDirectory() as d:
            path=Path(d)/'adam.npz';opt.save(path);q={k:v.copy() for k,v in p.items()};resumed=AdamUpdates.load(path,q)
        for g in [np.array([.2,.3]),np.array([-.7,1.])]:
            opt.apply(p,{'w':g});resumed.apply(q,{'w':g})
        np.testing.assert_array_equal(p['w'],q['w']);np.testing.assert_array_equal(opt.m['w'],resumed.m['w']);np.testing.assert_array_equal(opt.v['w'],resumed.v['w']);self.assertEqual(opt.step,resumed.step)


if __name__=='__main__':unittest.main()
