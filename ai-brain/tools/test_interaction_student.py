#!/usr/bin/env python3
import unittest
import numpy as np
from run_interaction_student import InteractionStudent, build, encode, target


class InteractionTests(unittest.TestCase):
    def test_gradients_both_arms_all_groups(self):
        rows = build()[::35]
        x = np.array([encode([s['output'] for s in r['support']], r['query']) for r in rows])
        y = np.array([target(r['target']) for r in rows])
        for arm in ('affine_readout', 'nonlinear_readout'):
            model = InteractionStudent(7, arm)
            _, grads = model.loss_grad(x, y)
            for key, value in model.params.items():
                index = (0,) * value.ndim
                old = value[index]
                value[index] = old + 1e-5
                plus = model.loss_grad(x, y)[0]
                value[index] = old - 1e-5
                minus = model.loss_grad(x, y)[0]
                value[index] = old
                self.assertAlmostEqual(grads[key][index], (plus-minus)/2e-5, places=7)

    def test_equal_capacity_and_initial_arrays(self):
        a, b = [InteractionStudent(11, arm) for arm in ('affine_readout', 'nonlinear_readout')]
        self.assertEqual(22564, sum(x.size for x in a.params.values()))
        for key in a.params:
            np.testing.assert_array_equal(a.params[key], b.params[key])

    def test_affine_witness_logit_identity(self):
        rows = build()
        ids = [27, 28, 31, 32, 35, 36]
        x = np.array([encode([s['output'] for s in rows[i]['support']], rows[i]['query']) for i in ids])
        for seed in (7, 11, 19):
            # log probabilities have exactly the same pairwise difference as logits.
            p = InteractionStudent(seed, 'affine_readout').forward(x)[1]
            d = p[:, 1, 0] - p[:, 1, 1]
            self.assertAlmostEqual(d[0] + d[2] + d[5], d[1] + d[3] + d[4], places=12)


if __name__ == '__main__':
    unittest.main()
