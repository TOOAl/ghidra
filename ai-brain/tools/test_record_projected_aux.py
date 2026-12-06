#!/usr/bin/env python3
import unittest
import numpy as np
from run_record_projected_aux import project_auxiliary,combine,ENCODER,HEAD


class ProjectedAuxTests(unittest.TestCase):
    def test_analytic_conflicting_projection_without_mutation(self):
        g={'w':np.array([1.,0.])};h={'w':np.array([-2.,3.])};p,d=project_auxiliary(g,h,['w'])
        np.testing.assert_array_equal(p['w'],[0,3]);self.assertTrue(d['projection_applied']);self.assertEqual(0,d['after_dot']);np.testing.assert_array_equal(h['w'],[-2,3])

    def test_aligned_and_zero_main_unchanged(self):
        for gv in [np.array([1.,0.]),np.zeros(2)]:
            h={'w':np.array([2.,3.])};p,d=project_auxiliary({'w':gv},h,['w']);np.testing.assert_array_equal(p['w'],h['w']);self.assertFalse(d['projection_applied'])
        with self.assertRaises(ValueError):project_auxiliary({'w':np.array([np.nan])},{'w':np.ones(1)},['w'])

    def test_random_block_projection_and_main_descent_constraint(self):
        rng=np.random.default_rng(7)
        for _ in range(50):
            g={k:rng.normal(size=5) for k in ENCODER+HEAD};h={k:rng.normal(size=5) for k in ENCODER+HEAD}
            p,d=project_auxiliary(g,h,ENCODER);self.assertGreaterEqual(d['after_dot'],-1e-12)
            out=combine(g,h,'aux_projected')
            self.assertGreaterEqual(sum(np.dot(g[k],out[k]) for k in ENCODER),-1e-12)
            for k in HEAD:np.testing.assert_array_equal(out['main_'+k],g[k]/2);np.testing.assert_array_equal(out['aux_'+k],h[k]/2)


if __name__=='__main__':unittest.main()
