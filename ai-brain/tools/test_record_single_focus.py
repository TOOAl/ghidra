#!/usr/bin/env python3
import unittest
import numpy as np
from run_record_single_focus import sample,single_confusion


class SingleFocusTests(unittest.TestCase):
    def test_balanced_classes_and_exact_singleton_budget(self):
        y=np.repeat(np.arange(4),4);conditions=np.array(['single','event_single','duplicate','conflict']*4)
        ids=sample(np.random.default_rng(7),y,conditions,True)
        self.assertEqual([16]*4,[int((y[ids]==c).sum()) for c in range(4)])
        for c in [0,1]:
            selected=ids[y[ids]==c];self.assertEqual(8,int(np.isin(conditions[selected],['single','event_single']).sum()))
        np.testing.assert_array_equal(ids,sample(np.random.default_rng(7),y,conditions,True))

    def test_confusion_direction_denominator_and_empty(self):
        rows=[{'condition':'single','label':0},{'condition':'event_single','label':1},{'condition':'conflict','label':3}]
        d=single_confusion(rows,{'predictions':[3,0,3]})
        self.assertEqual(2,d['count']);self.assertEqual(1,d['confusion'][0][3]);self.assertEqual(1,d['confusion'][1][0]);self.assertEqual(0.5,d['false_conflict_fraction']);self.assertEqual(0,d['accuracy'])
        self.assertIsNone(single_confusion([],{'predictions':[]})['accuracy'])

    def test_missing_stratum_rejected(self):
        with self.assertRaises(ValueError):sample(np.random.default_rng(7),np.arange(4),np.array(['single']*4),True)


if __name__=='__main__':unittest.main()
