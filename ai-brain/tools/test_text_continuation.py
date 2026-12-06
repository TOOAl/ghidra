#!/usr/bin/env python3
import os
os.environ.setdefault('OPENBLAS_NUM_THREADS','1')
import unittest
import numpy as np
from run_text_continuation import replay_batch,mixed_train,measure,TinyTextModel


class ContinuationTests(unittest.TestCase):
    def test_replay_has_equal_counts_not_whole_dataset_concatenation(self):
        old=(np.full((3,2),2),np.full(3,2))
        new=(np.full((11,2),3),np.full(11,3))
        x,y=replay_batch(np.random.default_rng(7),old,new,64)
        self.assertEqual((64,2),x.shape)
        self.assertEqual(32,int((y==2).sum()))
        self.assertEqual(32,int((y==3).sum()))
        with self.assertRaises(ValueError): replay_batch(np.random.default_rng(),old,new,3)

    def test_mixed_updates_and_no_source_array_mutation(self):
        model=TinyTextModel(['<UNK>','<BOS>','a','b','\n'],context=2,embedding=2,hidden=3)
        old=model.examples(['ab']);new=model.examples(['ba'])
        copies=[x.copy() for pair in (old,new) for x in pair]
        mixed_train(model,old,new,4,8,0.08)
        self.assertEqual(4,model.updates)
        for before,after in zip(copies,[x for pair in (old,new) for x in pair]):
            np.testing.assert_array_equal(before,after)

    def test_known_target_loss_does_not_hide_unknown_rate(self):
        model=TinyTextModel(['<UNK>','<BOS>','a','\n'],context=2,embedding=2,hidden=3)
        result=measure(model,model.examples(['za']))
        self.assertEqual(2,result['known_target_characters'])
        self.assertAlmostEqual(1/3,result['unknown_fraction'])
        self.assertTrue(np.isfinite(result['known_target_cross_entropy']))
        all_unknown=measure(model,(np.array([[1,1]]),np.array([0])))
        self.assertIsNone(all_unknown['known_target_cross_entropy'])


if __name__=='__main__': unittest.main()
