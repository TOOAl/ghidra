#!/usr/bin/env python3
import sys
import unittest
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from brain_engine.compositional_audit import candidate_space, evaluate, identify, family_signature, overlap

A = ['atom', 'a']
B = ['atom', 'b']


class AuditTests(unittest.TestCase):
    def setUp(self):
        self.gs = candidate_space()
        self.primitives = [{'input': A, 'output': ['X']}, {'input': B, 'output': ['Y']}]

    def test_ambiguous_without_repetition_evidence(self):
        result = identify(self.gs, self.primitives, ['repeat', A])
        self.assertEqual('ambiguous', result['status'])
        self.assertEqual(4, result['compatible_count'])
        self.assertEqual([['X', 'X'], ['X', 'X', 'X']], result['possible_query_outputs'])

    def test_query_identifiable_without_unique_grammar(self):
        result = identify(self.gs, self.primitives, A)
        self.assertEqual('identifiable', result['status'])
        self.assertEqual(4, result['compatible_count'])

    def test_repetition_evidence_does_not_determine_order(self):
        support = self.primitives + [{'input': ['repeat', A], 'output': ['X', 'X']}]
        self.assertEqual('ambiguous', identify(self.gs, support, ['pair', A, B])['status'])
        support += [{'input': ['pair', A, B], 'output': ['X', 'Y']}]
        result = identify(self.gs, support, ['repeat', ['pair', B, A]])
        self.assertEqual('identifiable', result['status'])
        self.assertEqual([['Y', 'X', 'Y', 'X']], result['possible_query_outputs'])

    def test_inconsistent_not_unknown_or_unique(self):
        support = self.primitives + [{'input': A, 'output': ['Y']}]
        self.assertEqual('inconsistent', identify(self.gs, support, A)['status'])
        with self.assertRaises(ValueError): identify([], [], A)

    def test_family_retains_order_and_count_not_labels(self):
        g = self.gs[0]
        renamed = dict(g, atoms={'other': 'Z'})
        self.assertEqual(family_signature(g), family_signature(renamed))
        self.assertNotEqual(family_signature(g), family_signature(dict(g, repeat=3)))
        self.assertNotEqual(family_signature(g), family_signature(dict(g, order='RL')))

    def test_disjoint_surface_can_leak_family(self):
        g = self.gs[0]
        result = overlap([{'grammar': g, 'inputs': [A]}],
                         [{'grammar': dict(g, atoms={'new': 'Z'}), 'inputs': [['atom', 'new']]}])
        self.assertEqual([], result['surface_input_overlap'])
        self.assertEqual(1, len(result['operator_family_overlap']))

    def test_hand_computed_nested_scope_and_direction(self):
        g = {'atoms': {'a': 'X', 'b': 'Y'}, 'repeat': 2, 'order': 'RL'}
        self.assertEqual(('Y', 'X', 'Y', 'X'), evaluate(g, ['repeat', ['pair', A, B]]))
        self.assertEqual(('Y', 'X', 'X'), evaluate(g, ['pair', ['repeat', A], B]))
        with self.assertRaises(ValueError): evaluate(g, ['repeat', A, B])


if __name__ == '__main__':
    unittest.main()
