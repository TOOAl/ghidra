#!/usr/bin/env python3
from itertools import product
from pathlib import Path
import sys
import unittest
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from brain_engine.learned_condition_probe import ConjunctionLearner, TinyLogisticLearner


class LearningTests(unittest.TestCase):
    def partial(self):
        model=ConjunctionLearner()
        for x,y in [((True,True,True),True),((False,True,True),False),((True,False,True),False)]:
            model.observe(x,y)
        return model

    def test_not_given_exact_rule_and_preserves_ambiguity(self):
        model=self.partial()
        self.assertEqual([(0,1),(0,1,2)],model.candidates())
        self.assertIsNone(model.predict((True,True,False))['prediction'])

    def test_selects_discriminating_unseen_condition(self):
        self.assertEqual((True,True,False),self.partial().choose_query(list(product((False,True),repeat=3))))

    def test_new_data_distinguishes_rule(self):
        model=self.partial()
        model.observe((True,True,False),False)
        self.assertEqual([(0,1,2)],model.candidates())

    def test_alternative_observation_learns_alternative_rule(self):
        model=self.partial()
        model.observe((True,True,False),True)
        self.assertEqual([(0,1)],model.candidates())

    def test_backward_keeps_multiple_states_not_unique_cause(self):
        model=self.partial()
        model.observe((True,True,False),False)
        self.assertEqual(7,len(model.backward(False)))
        self.assertFalse(model.predict((False,True,True))['real_cause_established'])

    def test_incompatible_or_noisy_evidence_not_silently_fitted(self):
        model=self.partial()
        model.observe((True,True,True),False)
        self.assertEqual([],model.candidates())
        self.assertEqual('model_class_inconsistent',model.predict((True,True,True))['status'])

    def test_numeric_weights_actually_update_and_loss_decreases(self):
        model=TinyLogisticLearner()
        data=[((True,True,True),True),((True,True,False),False)]
        result=model.fit(data)
        self.assertNotEqual([0.0]*3,model.weights)
        self.assertLess(result['final_training_loss'],result['initial_training_loss'])
        self.assertGreater(model.score((True,True,True)),0.5)
        self.assertLess(model.score((True,True,False)),0.5)

    def test_unknown_not_encoded_as_false(self):
        for model in [ConjunctionLearner(),TinyLogisticLearner()]:
            with self.assertRaises(ValueError):
                (model.predict((True,None,False)) if isinstance(model,ConjunctionLearner) else model.score((True,None,False)))


if __name__=='__main__':
    unittest.main()
