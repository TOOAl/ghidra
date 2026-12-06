#!/usr/bin/env python3
import unittest
from fractions import Fraction
import numpy as np
from audit_shared_local_expressivity import constraints, verify_certificate, rational_certificate
from run_compositional_length_control import build, pool


class ExpressivityTests(unittest.TestCase):
    def fixture(self):
        rows = build()
        grammar = {'atoms': {'a': 'X', 'b': 'Y'}, 'repeat': 2, 'order': 'RL'}
        ids = [i for i in pool(rows, 'length_enriched_queries') if rows[i]['grammar'] == grammar]
        matrix, metadata = constraints(rows, ids, 1)
        return rows, matrix, metadata

    def test_explicit_six_inequalities_cancel_exactly(self):
        rows, matrix, metadata = self.fixture()
        selected = {27, 28, 31, 32, 35, 36}
        weights = [Fraction(1, 6) if m['row'] in selected and m['competitor'] == 1 - m['correct'] else Fraction(0)
                   for m in metadata]
        self.assertEqual(6, sum(bool(w) for w in weights))
        self.assertTrue(verify_certificate(matrix, weights))
        self.assertTrue(any(m['correct'] == 1 and w for m, w in zip(metadata, weights)))
        self.assertEqual(6, len({str(rows[m['row']]['query']) for m, w in zip(metadata, weights) if w}))

    def test_solver_proposal_must_pass_exact_arithmetic(self):
        _, matrix, _ = self.fixture()
        weights = rational_certificate(matrix)
        self.assertTrue(verify_certificate(matrix, weights))
        i = next(i for i, w in enumerate(weights) if Fraction(w))
        weights[i] = str(Fraction(weights[i]) + Fraction(1, 1000000))
        self.assertFalse(verify_certificate(matrix, weights))

    def test_nonnegative_normalized_nonempty_required(self):
        matrix = np.array([[1, 0], [-1, 0]])
        self.assertTrue(verify_certificate(matrix, ['1/2', '1/2']))
        self.assertFalse(verify_certificate(matrix, ['-1/2', '3/2']))
        self.assertFalse(verify_certificate(matrix, ['0', '0']))
        self.assertFalse(verify_certificate(matrix, []))

    def test_changed_equation_breaks_certificate(self):
        _, matrix, _ = self.fixture()
        weights = rational_certificate(matrix)
        matrix = matrix.copy()
        i = next(i for i, w in enumerate(weights) if Fraction(w))
        matrix[i, 0] += 1
        self.assertFalse(verify_certificate(matrix, weights))


if __name__ == '__main__':
    unittest.main()
