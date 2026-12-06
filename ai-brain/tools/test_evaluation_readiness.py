#!/usr/bin/env python3
"""Evaluation failures must not silently become good model scores."""
import hashlib
import json
from pathlib import Path
import tempfile
import unittest

import evaluate_readiness as E


class ReadinessTests(unittest.TestCase):
    def test_quota_and_nested_memory_limit(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            child = root / 'nested'
            child.mkdir()
            (root / 'memory.max').write_text('1000')
            (root / 'memory.current').write_text('400')
            (child / 'memory.max').write_text('800')
            (child / 'memory.current').write_text('700')
            (child / 'cpu.max').write_text('150000 100000')
            member = root / 'membership'
            member.write_text('0::/nested')
            limits = E.cgroup_limits(root, member)
            self.assertEqual(800, limits['memory_limit_bytes'])
            self.assertEqual(100, limits['memory_headroom_bytes'])
            self.assertEqual(1.5, limits['cpu_quota_cores'])

    def test_unknown_not_zero(self):
        with tempfile.TemporaryDirectory() as tmp:
            limits = E.cgroup_limits(Path(tmp), Path(tmp) / 'missing')
            self.assertIsNone(limits['memory_limit_bytes'])
            self.assertIsNone(limits['cpu_quota_cores'])

    def test_rules_require_context_for_conflict(self):
        case = {'a': 'Model memory is 4 GB.', 'b': 'Model memory is 8 GB.'}
        self.assertEqual('needs_context', E.predict_rule(case))
        case.update(context_a='same', context_b='same')
        self.assertEqual('contradiction', E.predict_rule(case))
        case['context_b'] = 'different'
        self.assertEqual('context_difference', E.predict_rule(case))

    def test_no_positive_predictions_has_undefined_precision(self):
        result = E.metrics([{'expected': 'contradiction', 'predicted': 'needs_context'}])
        self.assertIsNone(result['contradiction_precision'])
        self.assertEqual(0, result['contradiction_recall'])
        self.assertEqual(1, result['missed_or_deferred_contradictions'])

    def test_wrong_conflict_counts_as_false_positive(self):
        result = E.metrics([{'expected': 'compatible', 'predicted': 'contradiction'}])
        self.assertEqual(1, result['false_contradictions'])
        self.assertEqual(0, result['contradiction_precision'])

    def dataset_fixture(self, root):
        vault = root / 'vault'
        vault.mkdir()
        source = vault / 'source.md'
        source.write_text('original statement\n')
        case = {'id': '1', 'a': 'original statement', 'b': 'another statement',
                'expected': 'needs_context', 'rationale': 'fixture',
                'review': {'status': 'pending_human', 'reviewer': None},
                'source': {'path': 'source.md', 'line': 1, 'excerpt': 'original statement',
                           'sha256': hashlib.sha256(source.read_bytes()).hexdigest()}}
        dataset = root / 'dataset.json'
        dataset.write_text(json.dumps({'schema': 1, 'cases': [case]}))
        return dataset, vault, case

    def test_source_drift_is_failure(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            dataset, vault, _ = self.dataset_fixture(root)
            self.assertEqual(1, len(E.load_cases(dataset, vault)))
            (vault / 'source.md').write_text('changed statement\n')
            with self.assertRaisesRegex(ValueError, 'Source drift'):
                E.load_cases(dataset, vault)

    def test_false_human_review_without_reviewer_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            dataset, vault, case = self.dataset_fixture(root)
            case['review']['status'] = 'human_reviewed'
            dataset.write_text(json.dumps({'schema': 1, 'cases': [case]}))
            with self.assertRaisesRegex(ValueError, 'reviewer'):
                E.load_cases(dataset, vault)

    def test_pilot_separates_draft_from_human_metrics(self):
        report = E.evaluate(E.BRAIN / 'evaluation/contradiction_pilot.json')
        self.assertEqual(16, report['pending_human_cases'])
        self.assertIsNone(report['human_validated_metrics'])
        self.assertEqual({'synthetic_control', 'vault_derived'}, set(report['draft_metrics_by_kind']))
        self.assertEqual('not_run', report['local_model_benchmark']['status'])


if __name__ == '__main__':
    unittest.main()
