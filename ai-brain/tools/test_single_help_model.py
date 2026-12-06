#!/usr/bin/env python3
from pathlib import Path
import sys
import unittest
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from brain_engine.h1a_span import H1aSpan
from brain_engine.single_help_model import SingleHelpModel


def tiny():return SingleHelpModel(seed=7,embedding=1,hidden=1,head=1,helper_question='h',recipient_question='r')


class SingleHelpModelTests(unittest.TestCase):
    def test_default_parameter_count_and_inherited_initialization(self):
        m=SingleHelpModel(seed=7);base=H1aSpan(seed=7)
        self.assertEqual(sum(v.size for v in m.params.values()),62534)
        for k,v in base.params.items():np.testing.assert_array_equal(m.params[k],v)
        self.assertTrue(all(v.dtype==np.float64 for v in m.params.values()))

    def test_all_tiny_state_gradients_finite_difference(self):
        m=tiny();eps=1e-5
        for label in m.STATES:
            loss,grads=m.state_loss_grad('ab',label)
            self.assertTrue(np.isfinite(loss))
            for key,param in m.params.items():
                for index in np.ndindex(param.shape):
                    old=param[index]
                    param[index]=old+eps;plus=m.state_loss_grad('ab',label)[0]
                    param[index]=old-eps;minus=m.state_loss_grad('ab',label)[0]
                    param[index]=old
                    self.assertAlmostEqual((plus-minus)/(2*eps),grads[key][index],delta=2e-8)

    def test_joint_gradient_reaches_roles_encoder_and_state(self):
        m=tiny();eps=1e-5
        loss,grads=m.joint_loss_grad('ab',[0,1],[1,2],'denied')
        # Check every non-embedding coordinate and the embeddings actually used.
        for key,param in m.params.items():
            indices=list(np.ndindex(param.shape)) if key!='embedding' else [(ord(c),0) for c in 'abhr']
            for index in indices:
                old=param[index]
                param[index]=old+eps;plus=m.joint_loss_grad('ab',[0,1],[1,2],'denied')[0]
                param[index]=old-eps;minus=m.joint_loss_grad('ab',[0,1],[1,2],'denied')[0]
                param[index]=old
                self.assertAlmostEqual((plus-minus)/(2*eps),grads[key][index],delta=2e-8)
        self.assertTrue(any(np.any(grads[k]) for k in ['f_w','b_w']))
        self.assertTrue(np.any(grads['state_bias']))
        self.assertTrue(np.any(grads['head_out_bias']))

    def test_forward_gradient_and_predictions_do_not_update_weights(self):
        m=tiny();before={k:v.copy() for k,v in m.params.items()}
        m.state_forward('ab');m.joint_loss_grad('ab',[0,1],[1,2],'conditional');result=m.predict_components('ab')
        for k,v in before.items():np.testing.assert_array_equal(m.params[k],v)
        self.assertFalse(result['calibrated_abstention']);self.assertFalse(result['semantic_validated'])
        self.assertIn(result['clause_state'],m.STATES)

    def test_invalid_targets_and_empty_text_rejected_without_mutation(self):
        m=tiny();before={k:v.copy() for k,v in m.params.items()}
        for state in ['unresolved','unknown',None]:
            with self.assertRaises(ValueError):m.state_loss_grad('ab',state)
        for args in [('',[0,1],[0,1],'affirmed'),('ab',None,[0,1],'affirmed'),('ab',[0,9],[0,1],'affirmed')]:
            with self.assertRaises(ValueError):m.joint_loss_grad(*args)
        with self.assertRaises(ValueError):m.state_forward('a'*257)
        for k,v in before.items():np.testing.assert_array_equal(m.params[k],v)

    def test_state_loss_does_not_use_role_heads(self):
        m=tiny();before=m.state_forward('ab')[0].copy()
        for key in ['head_w','head_out','null_w']:m.params[key].fill(100)
        np.testing.assert_array_equal(m.state_forward('ab')[0],before)
        _,grads=m.state_loss_grad('ab','affirmed')
        for key in ['head_w','head_bias','head_out','head_out_bias','null_w','null_bias']:
            np.testing.assert_array_equal(grads[key],np.zeros_like(grads[key]))

    def test_nonfinite_state_head_rejected(self):
        m=tiny();m.params['state_bias'][0]=np.inf
        with self.assertRaises(FloatingPointError):m.state_forward('ab')


if __name__=='__main__':unittest.main()
