#!/usr/bin/env python3
import unittest
import numpy as np
from run_compositional_student import make_rows, Student, encode, target


class StudentTests(unittest.TestCase):
    def test_data_and_encoding_without_query_target(self):
        rows = make_rows()
        self.assertEqual(176, len(rows))
        r = rows[0]
        x = encode([s['output'] for s in r['support']], r['query'])
        self.assertEqual((179,), x.shape)
        self.assertEqual((12,), target(r['target']).shape)
        for r in rows:
            self.assertLessEqual(len(r['target']), 12)

    def test_finite_difference_all_parameter_groups(self):
        rows = make_rows()[::40]
        x = np.array([encode([s['output'] for s in r['support']], r['query']) for r in rows])
        y = np.array([target(r['target']) for r in rows])
        model = Student(7)
        loss, grads = model.loss_grad(x, y)
        self.assertTrue(np.isfinite(loss))
        for key, index in [('w', (0, 0)), ('b', (0,)), ('out', (0, 0)), ('bias', (0,))]:
            original = model.params[key][index]
            model.params[key][index] = original + 1e-5
            plus = model.loss_grad(x, y)[0]
            model.params[key][index] = original - 1e-5
            minus = model.loss_grad(x, y)[0]
            model.params[key][index] = original
            self.assertAlmostEqual(grads[key][index], (plus - minus) / 2e-5, places=7)

    def test_fixed_and_variable_identical_initialization(self):
        a, b = Student(11), Student(11)
        for key in a.params:
            np.testing.assert_array_equal(a.params[key], b.params[key])


if __name__ == '__main__':
    unittest.main()
