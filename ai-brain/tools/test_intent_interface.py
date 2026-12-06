#!/usr/bin/env python3
import unittest
import numpy as np
from run_intent_interface import QuestionIntent, IntentInterface, variants, arrays


class InterfaceTests(unittest.TestCase):
    def batch(self):
        _,rows=variants();s,q,_,y=arrays(rows)
        return s[:8],q[:8],y[:8]

    def check_gradient(self,model,fn):
        _,grad=fn()
        for key,value in model.params.items():
            index=(0,)*value.ndim;old=value[index]
            value[index]=old+1e-5;plus=fn()[0]
            value[index]=old-1e-5;minus=fn()[0]
            value[index]=old
            self.assertAlmostEqual(grad[key][index],(plus-minus)/2e-5,places=7)

    def test_classifier_gradients(self):
        _,q,_=self.batch();model=QuestionIntent(7);y=np.repeat(np.arange(4),2)
        self.check_gradient(model,lambda:model.loss_grad(q,y))

    def test_both_scorer_gradients_and_classifier_frozen(self):
        s,q,y=self.batch();classifier=QuestionIntent(7)
        before={k:v.copy() for k,v in classifier.params.items()}
        for arm in ('frozen_question_vector','learned_intent_interface'):
            model=IntentInterface(7,arm,classifier)
            self.check_gradient(model,lambda:model.loss_grad(s,q,y))
            self.assertEqual({'sentence','b','out','adapter'},set(model.params))
        for k in before:np.testing.assert_array_equal(before[k],classifier.params[k])

    def test_semantic_probabilities_causally_connected_only_in_interface(self):
        s,q,_=self.batch();classifier=QuestionIntent(11)
        a=IntentInterface(11,'frozen_question_vector',classifier)
        b=IntentInterface(11,'learned_intent_interface',classifier)
        old_a=a.forward(s,q)[1].copy();old_b=b.forward(s,q)[1].copy()
        classifier.params['bias'][:]=[30,-30,-30,-30]
        np.testing.assert_array_equal(old_a,a.forward(s,q)[1])
        self.assertFalse(np.allclose(old_b,b.forward(s,q)[1]))


if __name__=='__main__':unittest.main()
