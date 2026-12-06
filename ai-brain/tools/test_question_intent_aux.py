#!/usr/bin/env python3
import unittest
import numpy as np
from run_question_intent_aux import IntentAuxLearner, QuestionFocusLearner, variants, arrays


class IntentAuxTests(unittest.TestCase):
    def batch(self):
        _,rows=variants();s,q,_,y=arrays(rows)
        kinds=np.array([['purpose','reason','time','place'].index(r['kind']) for r in rows])
        return s[:8],q[:8],y[:8],kinds[:8]

    def test_combined_grad_all_parameters(self):
        s,q,y,k=self.batch();model=IntentAuxLearner(7)
        _,g,_=model.combined_grad(s,q,y,k,.5)
        for key,value in model.params.items():
            index=(0,)*value.ndim;old=value[index]
            value[index]=old+1e-5;plus=model.combined_grad(s,q,y,k,.5)[0]
            value[index]=old-1e-5;minus=model.combined_grad(s,q,y,k,.5)[0]
            value[index]=old
            self.assertAlmostEqual(g[key][index],(plus-minus)/2e-5,places=7)

    def test_zero_coefficient_exact_primary_reproduction(self):
        s,q,y,k=self.batch();a=IntentAuxLearner(11);b=QuestionFocusLearner(11)
        loss,grads,_=a.combined_grad(s,q,y,k,0.)
        base,basegrads=b.loss_grad(s,q,y)
        self.assertEqual(loss,base)
        for key in b.params:
            np.testing.assert_array_equal(a.params[key],b.params[key])
            np.testing.assert_array_equal(grads[key],basegrads[key])
        self.assertFalse(grads['intent'].any());self.assertFalse(grads['intent_bias'].any())

    def test_aux_head_not_used_to_overwrite_primary_inference(self):
        s,q,y,k=self.batch();model=IntentAuxLearner(19)
        before=model.forward(s,q)[1].copy()
        model.params['intent']*=1000
        model.params['intent_bias'][:]=[10,20,30,40]
        np.testing.assert_array_equal(before,model.forward(s,q)[1])
        self.assertEqual((8,4),model.intent_logp(q).shape)


if __name__=='__main__':unittest.main()
