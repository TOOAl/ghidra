#!/usr/bin/env python3
import unittest
from types import SimpleNamespace
import numpy as np
from run_multi_evidence_tuning import batch,sample_new


class TuningTests(unittest.TestCase):
    def setUp(self):
        self.y=np.repeat(np.arange(4),4)
        self.conditions=np.array(['duplicate','other','other','other']*4)
        self.new=(np.arange(16).reshape(-1,1),self.y)
        self.old=(np.arange(12).reshape(-1,1),np.repeat(np.arange(3),4))

    def test_total_class_budget_and_replay_source(self):
        for replay in [False,True]:
            m=SimpleNamespace(rng=np.random.default_rng(7))
            x,y,sources,ids=batch(m,self.new,self.old,self.conditions,False,replay)
            self.assertEqual(64,len(y))
            self.assertEqual([16]*4,[int((y==c).sum()) for c in range(4)])
            self.assertEqual(24 if replay else 0,sources.count('old'))
            self.assertEqual(40 if replay else 64,len(ids))

    def test_focus_exact_half_for_known_labels_only(self):
        rng=np.random.default_rng(7)
        for label in [0,1]:
            ids=sample_new(rng,self.y,self.conditions,label,16,True)
            self.assertEqual(8,int((self.conditions[ids]=='duplicate').sum()))
            self.assertTrue(np.all(self.y[ids]==label))
        with self.assertRaises(ValueError): sample_new(rng,self.y,self.conditions,0,3,True)

    def test_batch_does_not_mutate_inputs_and_same_seed_reproduces(self):
        before=self.new[0].copy()
        a=batch(SimpleNamespace(rng=np.random.default_rng(7)),self.new,self.old,self.conditions,True,True)
        b=batch(SimpleNamespace(rng=np.random.default_rng(7)),self.new,self.old,self.conditions,True,True)
        np.testing.assert_array_equal(a[0],b[0]);np.testing.assert_array_equal(a[1],b[1])
        np.testing.assert_array_equal(before,self.new[0])


if __name__=='__main__': unittest.main()
