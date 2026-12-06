#!/usr/bin/env python3
import unittest
import numpy as np
from run_scope_encoding import build, encode_scope, tree_tokens, decode_tree_tokens, decode_prefix_tokens
from brain_engine.compositional_student import prefix


class ScopeEncodingTests(unittest.TestCase):
    def test_all_rows_roundtrip_shape_and_no_collisions(self):
        seen = {}
        rows = build()
        for row in rows:
            q = row['query']
            tokens = tree_tokens(q)
            self.assertEqual(q, decode_tree_tokens(tokens))
            self.assertEqual(q, decode_prefix_tokens(prefix(q)))
            key = tuple(tokens)
            if key in seen:
                self.assertEqual(q, seen[key])
            seen[key] = q
            support = [s['output'] for s in row['support']]
            for arm in ('prefix_slots', 'tree_slots'):
                self.assertEqual((179,), encode_scope(support, q, arm).shape)
        self.assertEqual(26, len(seen))

    def test_argument_order_and_scope_preserved(self):
        a, b = ['atom', 'a'], ['atom', 'b']
        examples = [['pair', a, b], ['pair', b, a], ['repeat', ['pair', a, b]],
                    ['pair', ['repeat', a], b]]
        self.assertEqual(4, len({tuple(tree_tokens(q)) for q in examples}))
        self.assertEqual(['repeat', 'pair', 'PAD', 'a', 'b', 'PAD', 'PAD'], tree_tokens(examples[2]))

    def test_support_encoding_unchanged(self):
        row = build()[20]
        support = [s['output'] for s in row['support']]
        x = encode_scope(support, row['query'], 'prefix_slots')
        y = encode_scope(support, row['query'], 'tree_slots')
        np.testing.assert_array_equal(x[:144], y[:144])
        self.assertEqual(x[144:].sum(), y[144:].sum())

    def test_malformed_or_overcapacity_rejected(self):
        with self.assertRaises(ValueError): tree_tokens(['pair', ['atom', 'a']])
        with self.assertRaises(ValueError): tree_tokens(['repeat', ['repeat', ['repeat', ['atom', 'a']]]])
        with self.assertRaises(ValueError): decode_tree_tokens(['a', 'b'] + ['PAD'] * 5)
        with self.assertRaises(ValueError): decode_prefix_tokens(['pair', 'a'])


if __name__ == '__main__':
    unittest.main()
