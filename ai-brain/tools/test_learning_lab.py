#!/usr/bin/env python3
"""Checks for the independent learner, experiment controls and split discipline."""
import copy
import json
import math
from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from brain_engine.learning_lab import (TinyMLP, classification, context_rows, context_view,
                                      run_context, run_replay, select_buffer, replay_rows)

ROOT = Path(__file__).resolve().parent.parent


class LearningLabTests(unittest.TestCase):
    def setUp(self):
        self.config = json.loads((ROOT / 'research/pilot_protocol.json').read_text())

    def test_gradient_matches_independent_finite_difference(self):
        model = TinyMLP(2, 3, 2, 11)
        x, y, eps = [0.3, -0.8], 1, 1e-5
        gw, gv = model.gradients(x, y)
        for weights, grad in ((model.w, gw), (model.v, gv)):
            for i, row in enumerate(weights):
                for j in range(len(row)):
                    old = row[j]
                    row[j] = old + eps
                    plus = model.loss(x, y)
                    row[j] = old - eps
                    minus = model.loss(x, y)
                    row[j] = old
                    self.assertAlmostEqual(grad[i][j], (plus - minus) / (2 * eps), places=7)

    def test_model_really_learns_xor(self):
        model = TinyMLP(2, 6, 2, 4)
        rows = [([-1, -1], 0), ([-1, 1], 1), ([1, -1], 1), ([1, 1], 0)]
        before = sum(model.loss(x, y) for x, y in rows)
        for _ in range(500):
            for x, y in rows:
                model.train(x, y, 0.1)
        self.assertLess(sum(model.loss(x, y) for x, y in rows), before / 10)
        self.assertEqual([y for x, y in rows], [model.predict(x) for x, y in rows])

    def test_content_hidden_does_not_mutate_labels(self):
        rows = context_rows(2, 'train')
        baseline = copy.deepcopy(rows)
        hidden = context_view(rows, 'content_only', 3)
        shuffled = context_view(rows, 'shuffled_context', 3)
        self.assertEqual(baseline, rows)
        self.assertEqual([r['y'] for r in rows], [r['y'] for r in shuffled])
        self.assertTrue(all(r['x'][1:] == [0, 0] for r in hidden))
        self.assertNotEqual([r['x'] for r in rows], [r['x'] for r in shuffled])

    def test_entities_and_sample_ids_disjoint(self):
        train, test = context_rows(3, 'train'), context_rows(2, 'test')
        self.assertFalse({r['entity'] for r in train} & {r['entity'] for r in test})
        self.assertFalse({r['id'] for r in train} & {r['id'] for r in test})
        for task in range(3):
            a, b = replay_rows(task, 8, 11, 'train'), replay_rows(task, 8, 11, 'test')
            self.assertFalse({r['id'] for r in a} & {r['id'] for r in b})
            self.assertNotEqual([r['x'] for r in a], [r['x'] for r in b])

    def test_context_oracle_labels(self):
        rows = context_rows(1, 'test')
        self.assertEqual(36, len(rows))
        self.assertEqual({0, 1, 2, 3}, {r['y'] for r in rows})
        for r in rows:
            equal_value, known, equal_context = r['x']
            expected = 3 if not known else (2 if not equal_context else (0 if equal_value else 1))
            self.assertEqual(expected, r['y'])

    def test_equal_updates_and_no_test_data_in_buffers(self):
        cfg = copy.deepcopy(self.config)
        cfg['replay']['updates_per_phase'] = 15
        for condition in cfg['replay']['conditions']:
            result = run_replay(cfg, 11, condition)
            self.assertEqual(45, result['actual_updates'])
            self.assertTrue(all(n <= 32 for n in result['buffer_sizes']))
            self.assertEqual(0, result['replay_updates_per_phase'][0])
        candidates = replay_rows(0, 48, 11, 'train')
        import random
        for condition in ('uniform_replay', 'hard_replay'):
            selected = select_buffer(TinyMLP(5, 3, 2, 2), candidates, 8, condition, random.Random(3))
            self.assertEqual(8, len(selected))
            self.assertTrue(all(r['id'].startswith('train:') for r in selected))

    def test_deterministic_weights_and_independent_seeds(self):
        cfg = copy.deepcopy(self.config)
        cfg['context']['updates'] = 30
        a = run_context(cfg, 11, 'explicit_context')
        b = run_context(cfg, 11, 'explicit_context')
        c = run_context(cfg, 23, 'explicit_context')
        self.assertEqual(a['checkpoint'], b['checkpoint'])
        self.assertEqual(a['confusion'], b['confusion'])
        self.assertNotEqual(a['checkpoint'], c['checkpoint'])
        self.assertEqual(30, a['actual_updates'])


if __name__ == '__main__':
    unittest.main()
