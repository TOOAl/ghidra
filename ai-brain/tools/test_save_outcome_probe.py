#!/usr/bin/env python3
"""Filesystem fixtures + simulated access errors; no model or power-loss test."""
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import save_outcome_probe as probe


class SaveOutcomeTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.path = Path(self.tmp.name) / '문서 with spaces.txt'
        self.expected = '같은 의미도 바이트는 다를 수 있다.\n'.encode('utf-8')

    def test_match_only_establishes_state(self):
        self.path.write_bytes(self.expected)
        result = probe.verify_file(self.path, self.expected)
        self.assertEqual('matched', result['outcome'])
        for axis in ('write_execution', 'timeliness', 'durability', 'error_reporting'):
            self.assertEqual('not_assessed', result[axis])
        self.assertFalse(result['model_evaluation'])

    def test_different_bytes_not_matched(self):
        self.path.write_bytes(b'different')
        self.assertEqual('not_matched', probe.verify_file(self.path, self.expected)['outcome'])

    def test_line_endings_are_not_silently_normalized(self):
        self.path.write_bytes(b'line\r\n')
        self.assertEqual('not_matched', probe.verify_file(self.path, b'line\n')['outcome'])

    def test_missing_target_in_known_parent(self):
        result = probe.verify_file(self.path, self.expected)
        self.assertEqual('not_matched', result['outcome'])
        self.assertEqual('target_missing_at_readback', result['observation'])

    def test_missing_parent_is_not_claimed_trusted_absence(self):
        result = probe.verify_file(self.path / 'child.txt', self.expected)
        self.assertEqual('unknown', result['outcome'])
        self.assertEqual('parent_not_verified', result['observation'])

    def test_simulated_permission_error_is_unknown(self):
        # chmod is not reliable when tests run as root; explicitly mock error.
        with patch.object(Path, 'open', side_effect=PermissionError('fixture')):
            result = probe.verify_file(self.path, self.expected)
        self.assertEqual('unknown', result['outcome'])
        self.assertEqual('PermissionError', result['error_type'])

    def test_directory_is_not_a_content_mismatch(self):
        self.path.mkdir()
        self.assertEqual('unknown', probe.verify_file(self.path, self.expected)['outcome'])

    def test_symlink_is_not_verified(self):
        target = self.path.parent / 'target.txt'
        target.write_bytes(self.expected)
        self.path.symlink_to(target)
        result = probe.verify_file(self.path, self.expected)
        self.assertEqual('unknown', result['outcome'])
        self.assertEqual('symlink_not_verified', result['observation'])

    def test_oversize_observation_bounded(self):
        self.path.write_bytes(b'x' * 10000)
        result = probe.verify_file(self.path, b'x')
        self.assertEqual('not_matched', result['outcome'])
        self.assertEqual(2, result['observed_prefix_bytes'])

    def test_expected_input_contract(self):
        for value, exception in [('text', TypeError), (b'\xff', UnicodeDecodeError),
                                 (b'x' * 65537, ValueError)]:
            with self.subTest(exception=exception), self.assertRaises(exception):
                probe.verify_file(self.path, value)

    def test_empty_file(self):
        self.path.write_bytes(b'')
        self.assertEqual('matched', probe.verify_file(self.path, b'')['outcome'])

    def test_probe_does_not_modify_existing_file(self):
        self.path.write_bytes(b'pre-existing')
        probe.verify_file(self.path, self.expected)
        self.assertEqual(b'pre-existing', self.path.read_bytes())

    def test_demo_three_real_fixtures(self):
        result = probe.run_demo()
        self.assertEqual(['matched', 'not_matched', 'not_matched'],
                         [case['outcome'] for case in result['cases']])
        self.assertTrue(result['temporary_files_removed'])
        self.assertFalse(result['model_evaluation'])


if __name__ == '__main__':
    unittest.main()
