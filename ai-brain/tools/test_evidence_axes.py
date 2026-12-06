#!/usr/bin/env python3
import unittest,tempfile
from pathlib import Path
import numpy as np
import test_record_set_learner as fixtures
from run_evidence_axes import EvidenceAxisLearner,RecordSetLearner,BITS


class AxisTests(unittest.TestCase):
    def model(self,arm):
        m=EvidenceAxisLearner(RecordSetLearner(fixtures.RecordSetTests().base()),arm)
        m.params['out'][:]=np.random.default_rng(123).normal(0,.2,m.params['out'].shape)
        return m

    def test_target_mapping_and_factorized_joint(self):
        np.testing.assert_array_equal(BITS,[[1,0],[0,1],[0,0],[1,1]])
        m=self.model('two_axes');x=m.encode([('a:b','a'),('','b')]);p=m.forward(x)[2]
        np.testing.assert_allclose(p.sum(axis=1),1);np.testing.assert_allclose(p[:,0]*p[:,1],p[:,2]*p[:,3],atol=1e-15)
        pooled=m.forward(x)[0];bit=np.exp(-np.logaddexp(0,-(pooled@m.params['out']+m.params['bias'])))
        np.testing.assert_allclose(p@BITS,bit)

    def test_numerical_gradients_all_objectives_and_parameters(self):
        for arm in ['four_ce','four_plus_bits','two_axes']:
            m=self.model(arm);x=m.encode([('a:b\nb:a','a'),('a:b','b'),('','a')]);y=np.array([3,1,2]);_,g=m.gradients(x,y)
            for k,param in m.params.items():
                idx=tuple(0 for _ in param.shape);old=param[idx];eps=1e-5
                param[idx]=old+eps;plus=m.gradients(x,y)[0];param[idx]=old-eps;minus=m.gradients(x,y)[0];param[idx]=old
                self.assertAlmostEqual((plus-minus)/(2*eps),g[k][idx],places=7,msg=(arm,k))

    def test_zero_initial_function_and_checkpoint(self):
        base=RecordSetLearner(fixtures.RecordSetTests().base())
        for arm in ['four_ce','four_plus_bits','two_axes']:
            m=EvidenceAxisLearner(base,arm);x=m.encode([('a:b','a')]);np.testing.assert_array_equal(m.forward(x)[2],[[.25]*4])
            with tempfile.TemporaryDirectory() as d:
                p=Path(d)/'m.npz';m.save(p);loaded=EvidenceAxisLearner.load(p)
            np.testing.assert_array_equal(m.forward(x)[2],loaded.forward(x)[2]);self.assertEqual(arm,loaded.objective)
        with self.assertRaises(ValueError):EvidenceAxisLearner(base,'bad')

    def test_extreme_logits_have_finite_loss_gradients(self):
        for arm in ['four_ce','four_plus_bits','two_axes']:
            m=self.model(arm);m.params['bias'][:]=np.array([1000.,-1000.] if arm=='two_axes' else [1000.,-1000.,500.,-500.])
            x=m.encode([('a:b','a')]);loss,g=m.gradients(x,np.array([3]));self.assertTrue(np.isfinite(loss))
            self.assertTrue(all(np.isfinite(v).all() for v in g.values()))


if __name__=='__main__':unittest.main()
