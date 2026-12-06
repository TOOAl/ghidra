#!/usr/bin/env python3
import unittest,tempfile
from pathlib import Path
import numpy as np
import test_record_set_learner as fixtures
from run_record_center_spread import RecordSetLearner,convert


class CenterSpreadTests(unittest.TestCase):
    def model(self):return RecordSetLearner(fixtures.RecordSetTests().base())

    def test_initial_function_and_encoder_gradients_equivalent(self):
        base=self.model();m=convert(base);pairs=[('a:b\nb:a','a'),('a:b','b'),('','a'),('a:b\na:b','b')];x=base.encode(pairs);y=np.array([3,1,2,0])
        np.testing.assert_allclose(base.forward(x)[2],m.forward(x)[2],atol=1e-14)
        loss,g=base.gradients(x,y);other,h=m.gradients(x,y);self.assertAlmostEqual(loss,other)
        for k in ['embedding','w','b','bias']:np.testing.assert_allclose(g[k],h[k],atol=1e-14)
        center,spread=np.split(h['out'],2)
        np.testing.assert_allclose(g['out'],np.concatenate([center-spread,center+spread]),atol=1e-14)
        np.testing.assert_array_equal(base.params['out'],self.model().params['out'])

    def test_numerical_gradients_new_coordinates(self):
        m=convert(self.model());x=m.encode([('a:b\nb:a','a'),('a:b','b'),('','a')]);y=np.array([3,1,2]);_,g=m.gradients(x,y)
        for key,param in m.params.items():
            indices=[(0,0),(len(param)-1,0)] if param.ndim==2 else [(0,)]
            for idx in indices:
                old=param[idx];eps=1e-5;param[idx]=old+eps;plus=m.gradients(x,y)[0];param[idx]=old-eps;minus=m.gradients(x,y)[0];param[idx]=old
                self.assertAlmostEqual((plus-minus)/(2*eps),g[key][idx],places=7)

    def test_save_load_and_invariance_both_modes(self):
        for m in [self.model(),convert(self.model())]:
            x=m.encode([('a:b\nb:a','a'),('b:a\na:b\na:b','a')]);p=m.forward(x)[2];np.testing.assert_array_equal(p[0],p[1])
            with tempfile.TemporaryDirectory() as d:
                path=Path(d)/'m.npz';m.save(path);loaded=RecordSetLearner.load(path)
            np.testing.assert_array_equal(p,loaded.forward(x)[2]);self.assertEqual(getattr(m,'pooling','minmax'),loaded.pooling)
        with self.assertRaises(ValueError):convert(convert(self.model()))


if __name__=='__main__':unittest.main()
