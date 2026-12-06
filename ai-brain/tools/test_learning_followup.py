#!/usr/bin/env python3
"""Synthetic test review records below are NOT actual human approvals."""
import copy
import json
from pathlib import Path
import sys
import unittest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from brain_engine.learning_lab import replay_rows, run_replay
from run_learning_robustness import paired_cells
from score_natural_language_review import content_digest, score


class FollowupTests(unittest.TestCase):
    def setUp(self):
        self.data = json.loads((ROOT / 'evaluation/natural_language_review.json').read_text())
        self.predictions = {'predictions': [{'id': c['id'], 'label': c['candidate_label']} for c in self.data['cases']]}

    def fake_approvals_for_test_only(self):
        data = copy.deepcopy(self.data)
        for case in data['cases']:
            case['review'] = {'status': 'approved', 'reviewer': 'TEST_FIXTURE_NOT_A_PERSON',
                              'approved_label': case['candidate_label'], 'content_digest': content_digest(case)}
        return data

    def test_unreviewed_drafts_blocked(self):
        with self.assertRaisesRegex(ValueError, 'pending human'):
            score(self.data, self.predictions)

    def test_edited_case_requires_reapproval(self):
        data = self.fake_approvals_for_test_only()
        data['cases'][0]['a'] += ' 문항 변경'
        with self.assertRaisesRegex(ValueError, 'changed case'):
            score(data, self.predictions)

    def test_missing_duplicate_extra_invalid_predictions_blocked(self):
        data = self.fake_approvals_for_test_only()
        for kind in ('missing', 'duplicate', 'extra', 'invalid'):
            p = copy.deepcopy(self.predictions)
            if kind == 'missing':
                p['predictions'].pop()
            elif kind == 'duplicate':
                p['predictions'].append(p['predictions'][0])
            elif kind == 'extra':
                p['predictions'].append({'id': 'unknown', 'label': 'compatible'})
            else:
                p['predictions'][0]['label'] = 'guess'
            with self.subTest(kind=kind), self.assertRaises(ValueError):
                score(data, p)

    def test_confusion_and_false_contradiction(self):
        data = self.fake_approvals_for_test_only()
        p = copy.deepcopy(self.predictions)
        p['predictions'][1]['label'] = 'contradiction'
        result = score(data, p)
        self.assertEqual(7 / 8, result['accuracy'])
        self.assertEqual(1 / 6, result['false_contradiction_rate'])
        self.assertEqual(8, sum(map(sum, result['confusion'])))
        self.assertFalse(result['production_promoted'])

    def test_missing_reviewer_blocked(self):
        data = self.fake_approvals_for_test_only()
        data['cases'][0]['review']['reviewer'] = ' '
        with self.assertRaises(ValueError):
            score(data, self.predictions)

    def test_new_family_labels_independently_computed(self):
        for family in ('axis', 'diagonal', 'nonlinear'):
            rows = replay_rows(1, 30, 23, 'test', family)
            for row in rows:
                a, b = row['x'][:2]
                expected = b > 0 if family == 'axis' else (a > b if family == 'diagonal' else a*a + b*b > 0.5)
                self.assertEqual(int(expected), row['y'])
        with self.assertRaises(ValueError):
            replay_rows(0, 1, 11, 'train', 'invalid')

    def test_order_metrics_use_task_not_column_position(self):
        cfg = json.loads((ROOT / 'research/pilot_protocol.json').read_text())
        cfg['replay'].update(task_order=[2, 0, 1], updates_per_phase=20)
        r = run_replay(cfg, 11, 'uniform_replay')
        m = r['accuracy_matrix']
        self.assertEqual((m[0][2] + m[1][0] + m[2][1]) / 3, r['new_task_accuracy'])
        expected = ((max(m[0][2], m[1][2], m[2][2]) - m[2][2]) +
                    (max(m[1][0], m[2][0]) - m[2][0])) / 2
        self.assertEqual(expected, r['forgetting'])
        self.assertEqual(60, r['actual_updates'])

    def test_mean_pass_does_not_hide_seed_regression(self):
        protocol = {'families': ['axis'], 'orders': [[2,0,1]], 'seeds': [1,2],
                    'comparisons': {'accuracy_gain_required': 0, 'max_new_task_accuracy_drop': 0.05}}
        runs = []
        for seed in [1,2]:
            for arm in ['sequential','uniform_replay','hard_replay']:
                runs.append({'family': 'axis', 'order': [2,0,1], 'seed': seed, 'condition': arm,
                             'final_mean_accuracy': 0.5 if arm == 'sequential' else (0.4 if seed == 1 else 0.9),
                             'new_task_accuracy': 0.9 if arm != 'hard_replay' else 0.8, 'forgetting': 0.1})
        cells = paired_cells(runs, protocol)
        self.assertTrue(cells[0]['passes'])
        self.assertEqual(1, cells[0]['seed_regressions'])
        self.assertFalse(cells[1]['passes'])


if __name__ == '__main__':
    unittest.main()
