#!/usr/bin/env python3
from types import SimpleNamespace
from pathlib import Path
import unittest
import numpy as np
from analyze_single_help_role_collapse import linearized_span_distribution, softmax, cosine, ROOT
import json


class RoleDiagnosticTests(unittest.TestCase):
    def example(self,q):
        joined=np.array([[-1.,0.,q,0.],[0.,0.,q,0.],[1.,0.,q,0.]])
        cache={'joined':joined,'pairs':[(0,1),(0,2),(1,2)]}
        model=SimpleNamespace(params={'head_w':np.array([[1.],[0.],[1.],[0.]]),
              'head_bias':np.zeros(1),'head_out':np.array([[1.,-.5]]),'head_out_bias':np.zeros(2)})
        return model,cache

    def test_linearized_additive_question_cancels_even_with_large_difference(self):
        model,a=self.example(0);_,b=self.example(4)
        np.testing.assert_allclose(linearized_span_distribution(model,a),linearized_span_distribution(model,b),rtol=0,atol=1e-15)

    def test_nonlinear_head_can_change_distribution_not_architecturally_impossible(self):
        model,a=self.example(0);_,b=self.example(4)
        def nonlinear(cache):
            logits=np.tanh(cache['joined']@model.params['head_w'])@model.params['head_out']
            return softmax(np.array([logits[i,0]+logits[j,1] for i,j in cache['pairs']]))
        self.assertGreater(.5*np.abs(nonlinear(a)-nonlinear(b)).sum(),.01)

    def test_nonnull_invariance_does_not_imply_null_invariance(self):
        a=softmax(np.array([0.,1.,-2.]));b=softmax(np.array([4.,5.,-2.]))
        self.assertNotAlmostEqual(a[-1],b[-1])
        np.testing.assert_allclose(a[:-1]/a[:-1].sum(),b[:-1]/b[:-1].sum())

    def test_cosine_zero_norm_not_assigned_fake_similarity(self):
        self.assertIsNone(cosine({'x':np.zeros(1)},{'x':np.ones(1)},['x']))
        self.assertAlmostEqual(cosine({'x':np.ones(1)},{'x':-np.ones(1)},['x']),-1.)

    def test_record_scope_and_observed_bounds(self):
        r=json.loads((ROOT/'state/language_understanding/single_help_role_diagnostic01/observations.json').read_text())
        self.assertEqual(r['new_training_runs'],0);self.assertTrue(r['parameters_unchanged'])
        rows=r['fresh_initialization_probe'];self.assertEqual(len(rows),24)
        self.assertTrue(all(row['linearized_nonnull_span_distribution_tv']<1e-12 for row in rows))
        self.assertTrue(all(0<=row['actual_nonnull_span_distribution_tv']<=1 for row in rows))


if __name__=='__main__':unittest.main()
