#!/usr/bin/env python3
"""Temp filesystem tests; expiry uses a simulated clock, not real disk latency."""
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import save_policy_probe as policy


class PolicyTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        self.target = self.root / 'document.txt'
        self.target.write_bytes(b'old')

    def test_normal(self):
        r = policy.run_fixture(self.root, b'new')
        self.assertEqual('completed_in_observed_run', r['state'])
        self.assertEqual('not_observed', r['deadline'])
        self.assertEqual(0, r['automatic_retries'])
        self.assertEqual('do_not_repeat_completed_operation', r['retry_decision'])

    def test_cancel_before_start_no_journal(self):
        r = policy.run_fixture(self.root, b'new', cancel_requested=lambda e: True)
        self.assertEqual('cancelled_before_commit', r['state'])
        self.assertIsNone(r['operation'])
        self.assertFalse(list(self.root.glob('journal-*')))
        self.assertEqual(b'old', self.target.read_bytes())

    def test_cancel_at_all_precommit_checkpoints(self):
        for boundary in ('started', 'staged', 'commit_intent'):
            with self.subTest(boundary=boundary):
                r = policy.run_fixture(self.root, b'new',
                                       cancel_requested=lambda e: e == boundary)
                self.assertEqual('cancelled_before_commit', r['state'])
                self.assertFalse(r['operation']['replace_returned'])
                self.assertEqual(b'old', self.target.read_bytes())
                journal = self.root / r['operation']['journal']
                self.assertIn('CancelBeforeCommit', journal.read_text())

    def test_cancel_after_commit_does_not_rollback(self):
        r = policy.run_fixture(self.root, b'new', cancel_requested=lambda e: e == 'replaced')
        self.assertEqual('completed_in_observed_run', r['state'])
        self.assertEqual('observed_after_commit_not_rolled_back', r['cancellation'])
        self.assertEqual(b'new', self.target.read_bytes())

    def test_zero_budget_stops_before_write(self):
        r = policy.run_fixture(self.root, b'new', timeout_seconds=0, clock=lambda: 0)
        self.assertEqual('deadline_expired_before_commit', r['state'])
        self.assertFalse(list(self.root.glob('journal-*')))
        self.assertEqual(b'old', self.target.read_bytes())

    def test_expiry_before_commit_preserves_target(self):
        now = [0.0]
        def cancel(event):
            if event == 'staged':
                now[0] = 2.0
            return False
        r = policy.run_fixture(self.root, b'new', timeout_seconds=1,
                               clock=lambda: now[0], cancel_requested=cancel)
        self.assertEqual('deadline_expired_before_commit', r['state'])
        self.assertEqual(b'old', self.target.read_bytes())
        self.assertIn('DeadlineBeforeCommit',
                      (self.root / r['operation']['journal']).read_text())

    def test_expiry_after_commit_is_late_completion(self):
        now = [0.0]
        def cancel(event):
            if event == 'replaced':
                now[0] = 2.0
            return False
        r = policy.run_fixture(self.root, b'new', timeout_seconds=1,
                               clock=lambda: now[0], cancel_requested=cancel)
        self.assertEqual('completed_after_deadline', r['state'])
        self.assertEqual('expired_after_commit', r['deadline'])
        self.assertEqual(b'new', self.target.read_bytes())
        self.assertEqual('completed_in_observed_run', r['operation']['state'])

    def test_io_error_no_automatic_retry(self):
        with patch.object(policy.atomic.os, 'replace', side_effect=OSError('injected')) as replace:
            r = policy.run_fixture(self.root, b'new')
        self.assertEqual(1, replace.call_count)
        self.assertEqual('needs_attention', r['state'])
        self.assertEqual('inspect_before_any_new_attempt', r['retry_decision'])
        self.assertEqual(0, r['automatic_retries'])
        self.assertEqual(b'old', self.target.read_bytes())

    def test_policy_callback_error_is_not_clean_cancel(self):
        def broken(event):
            if event == 'staged':
                raise RuntimeError('simulated callback failure')
            return False
        r = policy.run_fixture(self.root, b'new', cancel_requested=broken)
        self.assertEqual('needs_attention', r['state'])
        self.assertEqual('RuntimeError', r['operation']['error_type'])

    def test_cancel_journal_error_needs_attention(self):
        original = policy.atomic.os.fsync
        cancel_seen = [False]
        def cancel(event):
            if event == 'staged':
                cancel_seen[0] = True
                return True
            return False
        def sync(fd):
            if cancel_seen[0]:
                raise OSError('simulated failure while recording cancellation')
            return original(fd)
        with patch.object(policy.atomic.os, 'fsync', sync):
            r = policy.run_fixture(self.root, b'new', cancel_requested=cancel)
        self.assertEqual('needs_attention', r['state'])
        self.assertIn('journal_error_type', r['operation'])
        self.assertEqual(b'old', self.target.read_bytes())

    def test_invalid_budget_before_write(self):
        for value in (-1, True, float('inf'), float('nan'), '1'):
            with self.subTest(value=value), self.assertRaises(ValueError):
                policy.run_fixture(self.root, b'new', timeout_seconds=value)
        self.assertFalse(list(self.root.glob('journal-*')))

    def test_demo(self):
        r = policy.run_demo()
        self.assertEqual(['original', 'new'], [c['observed_target'] for c in r['cases']])
        self.assertEqual(['cancelled_before_commit', 'completed_in_observed_run'],
                         [c['state'] for c in r['cases']])
        self.assertFalse(r['model_evaluation'])


if __name__ == '__main__':
    unittest.main()
