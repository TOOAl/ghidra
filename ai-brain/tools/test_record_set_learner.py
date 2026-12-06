#!/usr/bin/env python3
import unittest,tempfile
from pathlib import Path
import numpy as np
from run_record_set_pilot import RecordSetLearner,MultiEvidenceLearner,sample_schedule,take
from brain_engine.role_interaction_learner import RoleInteractionLearner
from brain_engine.role_evidence_learner import RoleEvidenceLearner


class RecordSetTests(unittest.TestCase):
    def base(self):
        vocab=['<UNK>','a','b',':','\n']
        b=RoleInteractionLearner(vocab,bins=2,embedding=2,hidden=3)
        return MultiEvidenceLearner(vocab,RoleEvidenceLearner(vocab,b))

    def test_singleton_initialization_matches_and_duplicate_order_invariance(self):
        base=self.base();model=RecordSetLearner(base)
        pairs=[('a:b','a'),('a:b\nb:a','a'),('b:a\na:b','a'),('a:b\na:b\nb:a','a')]
        np.testing.assert_allclose(base.forward(base.encode(pairs[:1]))[2],model.forward(model.encode(pairs[:1]))[2],atol=1e-14)
        p=model.forward(model.encode(pairs))[2]
        np.testing.assert_array_equal(p[1],p[2]);np.testing.assert_array_equal(p[1],p[3])
        dup=model.forward(model.encode([('a:b\na:b','a')]))[2]
        np.testing.assert_array_equal(p[:1],dup)

    def test_gradients_with_masked_empty_and_distinct_records(self):
        model=RecordSetLearner(self.base());x=model.encode([('a:b\nb:a','a'),('','b')]);y=np.array([0,3])
        _,g=model.gradients(x,y)
        for key,param in model.params.items():
            idxs=[(1,0),(2,1)] if key=='embedding' else [tuple(0 for _ in param.shape)]
            for idx in idxs:
                old=param[idx];eps=1e-5
                param[idx]=old+eps;plus=model.gradients(x,y)[0]
                param[idx]=old-eps;minus=model.gradients(x,y)[0];param[idx]=old
                self.assertAlmostEqual((plus-minus)/(2*eps),g[key][idx],places=7)
        self.assertTrue(np.isfinite(model.forward(x)[2]).all())

    def test_exact_checkpoint(self):
        model=RecordSetLearner(self.base());x=model.encode([('a:b\nb:a','a')])
        with tempfile.TemporaryDirectory() as tmp:
            path=Path(tmp)/'m.npz';model.save(path);loaded=RecordSetLearner.load(path)
        np.testing.assert_array_equal(model.forward(x)[2],loaded.forward(x)[2])
        self.assertEqual(model.updates,loaded.updates)

    def test_matched_source_and_class_sampling(self):
        new=np.repeat(np.arange(4),4);old=np.repeat(np.arange(3),4)
        a=sample_schedule(np.random.default_rng(7),new,old);b=sample_schedule(np.random.default_rng(7),new,old)
        np.testing.assert_array_equal(a,b)
        y=np.concatenate([new,old])[a]
        self.assertEqual([16]*4,[int((y==c).sum()) for c in range(4)])
        self.assertEqual(24,int((a>=len(new)).sum()))
        arr=np.arange(12).reshape(6,2)
        self.assertEqual(2,len(take((arr,arr),[0,1])))


if __name__=='__main__': unittest.main()
