#!/usr/bin/env python3
import unittest
import numpy as np
import test_record_set_learner as fixtures
from run_record_task_heads import RecordSetLearner,setup,combine,AdamUpdates,ENCODER,HEAD


class TaskHeadTests(unittest.TestCase):
    def model(self):return RecordSetLearner(fixtures.RecordSetTests().base())

    def test_parameter_sharing_function_and_capacity(self):
        for arm in ['shared_head','split_heads','split_detached']:
            m=self.model();a,p=setup(m,arm);x=m.encode([('a:b\nb:a','a')]);np.testing.assert_array_equal(m.forward(x)[2],a.forward(x)[2])
            for k in ENCODER:self.assertIs(m.params[k],a.params[k])
            if arm!='shared_head':
                for k in HEAD:self.assertIsNot(m.params[k],a.params[k])
                self.assertEqual(sum(v.size for v in p.values())-sum(v.size for v in m.params.values()),sum(m.params[k].size for k in HEAD))

    def test_detached_auxiliary_cannot_alter_main_with_zero_main_gradient(self):
        m=self.model();a,p=setup(m,'split_detached');before={k:v.copy() for k,v in m.params.items()};g={k:np.zeros_like(v) for k,v in m.params.items()};h={k:np.ones_like(v) for k,v in a.params.items()}
        opt=AdamUpdates(p);opt.apply(p,combine(g,h,'split_detached'))
        for k,v in before.items():np.testing.assert_array_equal(v,m.params[k])
        self.assertFalse(np.array_equal(before['out'],a.params['out']))

    def test_detached_main_matches_main_only_half_loss_multiple_updates(self):
        m=self.model();a,p=setup(m,'split_detached');reference=self.model()
        opt=AdamUpdates(p);refopt=AdamUpdates(reference.params)
        x=m.encode([('a:b','a'),('b:a\na:b','b')]);y=np.array([0,3])
        for _ in range(5):
            _,g=m.gradients(x,y);_,h=a.gradients(x,y[::-1]);_,rg=reference.gradients(x,y)
            opt.apply(p,combine(g,h,'split_detached'));refopt.apply(reference.params,{k:v/2 for k,v in rg.items()})
            for k in m.params:np.testing.assert_array_equal(m.params[k],reference.params[k])

    def test_gradients_shared_average_and_head_routing(self):
        m=self.model();g={k:np.ones_like(v)*2 for k,v in m.params.items()};h={k:np.ones_like(v)*6 for k,v in m.params.items()}
        shared=combine(g,h,'shared_head');split=combine(g,h,'split_heads');det=combine(g,h,'split_detached')
        for k in ENCODER:
            np.testing.assert_array_equal(shared[k],split[k]);np.testing.assert_array_equal(split[k],np.ones_like(g[k])*4);np.testing.assert_array_equal(det[k],g[k]/2)
        for k in HEAD:
            np.testing.assert_array_equal(split['main_'+k],g[k]/2);np.testing.assert_array_equal(split['aux_'+k],h[k]/2)
        with self.assertRaises(ValueError):setup(m,'bad')


if __name__=='__main__':unittest.main()
