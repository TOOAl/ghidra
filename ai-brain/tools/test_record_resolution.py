#!/usr/bin/env python3
import unittest,json
import numpy as np
from run_record_resolution import ROOT,fresh,encode,set_keys,location_summary


class ResolutionTests(unittest.TestCase):
    def test_finer_shape_gradients_and_initial_reproducibility(self):
        vocab=['<UNK>','a','b',':','\n']
        for bins in [8,16]:
            model=fresh(vocab,7,bins);x=model.encode([('a:b\nb:a','a'),('','b')]);y=np.array([0,3])
            _,g=model.gradients(x,y)
            for key in model.params:
                self.assertEqual(model.params[key].shape,g[key].shape);self.assertTrue(np.isfinite(g[key]).all())
            idx=(0,0);param=model.params['w'];old=param[idx];eps=1e-5
            param[idx]=old+eps;plus=model.gradients(x,y)[0];param[idx]=old-eps;minus=model.gradients(x,y)[0];param[idx]=old
            self.assertAlmostEqual(g['w'][idx],(plus-minus)/(2*eps),places=7)
            a=fresh(vocab,7,bins)
            for key in model.params: np.testing.assert_array_equal(model.params[key],a.params[key])

    def test_split_overlap_absent_for_both_resolutions(self):
        cases=json.loads((ROOT/'state/text_weight_pilot/record_pair_split01/cases.json').read_text())
        vocab=['<UNK>']+sorted({c for r in cases['train'] for f in ['premise','claim'] for c in r[f]})
        for bins in [8,16]:
            model=fresh(vocab,7,bins);keys={k:set(set_keys(encode(model,v)[0])) for k,v in cases.items()}
            self.assertFalse(keys['train']&keys['development'])
        self.assertEqual(location_summary(cases['train'],8)['mean_chars_per_bin']/2,location_summary(cases['train'],16)['mean_chars_per_bin'])


if __name__=='__main__': unittest.main()
