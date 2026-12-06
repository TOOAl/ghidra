#!/usr/bin/env python3
import unittest
import numpy as np
from run_shared_context_student import build, encode, target, SharedContextStudent


class SharedTests(unittest.TestCase):
    def batch(self):
        rows = build()[::35]
        return (np.array([encode([s['output'] for s in r['support']], r['query']) for r in rows]),
                np.array([target(r['target']) for r in rows]))

    def test_gradients_both_routes(self):
        x, y = self.batch()
        for arm in ('shared_local', 'shared_mean_context'):
            model = SharedContextStudent(7, arm)
            _, grads = model.loss_grad(x, y)
            for key, index in [('token', (0, 0)), ('support', (0, 0)), ('b', (0,)),
                               ('mix', (0, 0)), ('out', (0, 0)), ('bias', (0,))]:
                original = model.params[key][index]
                model.params[key][index] = original + 1e-5
                plus = model.loss_grad(x, y)[0]
                model.params[key][index] = original - 1e-5
                minus = model.loss_grad(x, y)[0]
                model.params[key][index] = original
                self.assertAlmostEqual(grads[key][index], (plus - minus) / 2e-5, places=7)

    def test_same_capacity_and_initialization(self):
        a = SharedContextStudent(11, 'shared_local')
        b = SharedContextStudent(11, 'shared_mean_context')
        self.assertEqual(13924, sum(v.size for v in a.params.values()))
        for key in a.params:
            np.testing.assert_array_equal(a.params[key], b.params[key])

    def test_route_changes_computation_and_gradients(self):
        x, y = self.batch()
        a = SharedContextStudent(11, 'shared_local')
        b = SharedContextStudent(11, 'shared_mean_context')
        self.assertFalse(np.allclose(a.forward(x)[1], b.forward(x)[1]))
        for model in (a, b):
            _, grads = model.loss_grad(x, y)
            self.assertTrue(all(np.isfinite(g).all() and np.linalg.norm(g) > 0 for g in grads.values()))
        with self.assertRaises(ValueError): SharedContextStudent(7, 'invalid')


if __name__ == '__main__':
    unittest.main()
