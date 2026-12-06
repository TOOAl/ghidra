#!/usr/bin/env python3
import unittest
import numpy as np
from run_auxiliary_gradient_diagnostics import geometry,summarize


class GradientDiagnosticTests(unittest.TestCase):
    def test_directions_norms_and_no_mutation(self):
        a={'w':np.array([1.,0.]),'out':np.array([1.])};b={'w':np.array([-2.,0.]),'out':np.array([1.])}
        d=geometry(a,b,['w']);self.assertEqual(-1,d['cosine']);self.assertEqual(2,d['aux_to_main_norm'])
        self.assertEqual(1,geometry(a,b,['out'])['cosine']);np.testing.assert_array_equal(a['w'],[1,0])

    def test_zero_norm_explicitly_undefined(self):
        d=geometry({'w':np.zeros(2)},{'w':np.ones(2)},['w']);self.assertIsNone(d['cosine']);self.assertIsNone(d['aux_to_main_norm'])
        self.assertIsNone(summarize([d])['mean_cosine'])

    def test_summary_counts_batches_not_parameters(self):
        a={'w':np.array([1.])};rows=[geometry(a,{'w':np.array([x])},['w']) for x in [-2.,1.,0.]]
        s=summarize(rows);self.assertEqual(3,s['batches']);self.assertEqual(2,s['valid_cosine_batches']);self.assertEqual(1,s['negative_cosine_batches']);self.assertEqual(0,s['mean_cosine'])


if __name__=='__main__':unittest.main()
