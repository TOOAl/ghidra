#!/usr/bin/env python3
import unittest
import numpy as np
from run_record_representation_diagnostics import set_keys,collision_details
from run_record_head_probe import head_step,AdamUpdates
from test_record_set_learner import RecordSetTests
from run_record_set_pilot import RecordSetLearner


class RepresentationTests(unittest.TestCase):
    def test_keys_ignore_order_duplicate_and_padding_not_claim(self):
        m=RecordSetLearner(RecordSetTests().base())
        keys=set_keys(m.encode([('a:b\nb:a','a'),('b:a\na:b\na:b','a'),('a:b\nb:a','b'),('','a')]))
        self.assertEqual(keys[0],keys[1]);self.assertNotEqual(keys[0],keys[2]);self.assertNotEqual(keys[0],keys[3])

    def test_collisions_detect_conflicting_labels_with_witness(self):
        rows=[{'premise':'a','claim':'b'},{'premise':'a','claim':'b'}]
        d=collision_details(['same','same'],[0,3],rows)
        self.assertEqual(1,d['conflicting_groups']);self.assertEqual(0.5,d['maximum_deterministic_accuracy'])
        self.assertEqual([0,1],d['conflicting_examples'][0]['indices'])

    def test_head_gradients_match_full_and_encoder_stays_frozen(self):
        m=RecordSetLearner(RecordSetTests().base());x=m.encode([('a:b\nb:a','a'),('','b')]);y=np.array([0,3])
        g=head_step(m,x,y);full=m.gradients(x,y)[1]
        for k in g: np.testing.assert_array_equal(g[k],full[k])
        frozen={k:v.copy() for k,v in m.params.items() if k not in g}
        params={k:m.params[k] for k in g};opt=AdamUpdates(params,rate=0.001);opt.apply(params,g)
        for k,v in frozen.items(): np.testing.assert_array_equal(v,m.params[k])
        self.assertEqual(1,opt.step)


if __name__=='__main__': unittest.main()
