#!/usr/bin/env python3
import unittest,tempfile
from pathlib import Path
import numpy as np
from run_role_evidence import make_cases,balanced_indices,RoleEvidenceLearner,RoleInteractionLearner


class EvidenceTests(unittest.TestCase):
    def model(self):
        vocab=['<UNK>','a','b',':']
        base=RoleInteractionLearner(vocab,bins=2,embedding=2,hidden=3)
        return RoleEvidenceLearner(vocab,base)

    def test_missing_queried_role_unknown_not_contradiction(self):
        rows=[{'record_group':'가람->나래','premise':'unused','claim':'발신자: 가람.','label':1}]
        cases={r['condition']:r for r in make_cases(rows,['가','나'])}
        self.assertEqual(0,cases['full']['label'])
        self.assertEqual(2,cases['missing_role']['label'])
        self.assertNotIn('발신자:',cases['missing_role']['premise'])
        self.assertEqual(0,cases['retained_role']['label'])
        self.assertEqual(2,cases['other_event']['label'])
        self.assertEqual(2,cases['empty']['label'])
        self.assertEqual('',cases['empty']['premise'])

    def test_balanced_sampler(self):
        y=np.array([0,0,1,2,2,2])
        ids=balanced_indices(np.random.default_rng(7),y)
        self.assertEqual([21,21,21],[int((y[ids]==c).sum()) for c in range(3)])
        with self.assertRaises(ValueError): balanced_indices(np.random.default_rng(),np.array([0,1]))

    def test_three_way_gradients(self):
        m=self.model();x=m.encode([('a:b','a'),('a:b','b'),('','a')]);y=np.array([0,1,2])
        _,g=m.gradients(x,y)
        for key,p in m.params.items():
            idx=(1,0) if key=='embedding' else tuple(0 for _ in p.shape)
            old=p[idx];eps=1e-5
            p[idx]=old+eps;plus=m.gradients(x,y)[0]
            p[idx]=old-eps;minus=m.gradients(x,y)[0];p[idx]=old
            self.assertAlmostEqual((plus-minus)/(2*eps),g[key][idx],places=7)

    def test_independent_three_way_checkpoint(self):
        m=self.model();x=m.encode([('a:b','a'),('','b')]);y=np.array([0,2]);m.train(x,y,steps=3)
        with tempfile.TemporaryDirectory() as tmp:
            p=Path(tmp)/'m.npz';m.save(p);loaded=RoleEvidenceLearner.load(p)
        np.testing.assert_array_equal(m.forward(x)[2],loaded.forward(x)[2])
        self.assertEqual((2,3),loaded.forward(x)[2].shape)
        self.assertEqual((3,3),np.array(loaded.measure(x,y)['confusion']).shape)


if __name__=='__main__': unittest.main()
