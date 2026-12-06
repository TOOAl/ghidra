#!/usr/bin/env python3
"""Temporary fixtures and explicitly injected errors, not crash recovery tests."""
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import save_lifecycle_probe as probe


class LifecycleTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.path = Path(self.tmp.name) / '문서.txt'
        self.expected = '검증\n'.encode('utf-8')

    def test_fresh_create_links_write_and_readback(self):
        r = probe.create_and_verify(self.path, self.expected)
        self.assertEqual('completed', r['state'])
        self.assertTrue(r['phase1_passed'])
        self.assertEqual('matched', r['verification']['outcome'])
        self.assertEqual(['started', 'write_started', 'write_closed',
                          'readback_finished', 'completed'],
                         [e['event'] for e in r['events']])
        self.assertEqual(list(range(5)), [e['sequence'] for e in r['events']])
        self.assertEqual('not_assessed', r['durability'])
        self.assertEqual('not_assessed', r['timeliness'])
        self.assertFalse(r['model_evaluation'])

    def test_existing_match_does_not_prove_new_write(self):
        self.path.write_bytes(self.expected)
        r = probe.create_and_verify(self.path, self.expected)
        self.assertEqual('blocked', r['state'])
        self.assertEqual('matched', r['before']['outcome'])
        self.assertFalse(r['phase1_passed'])
        self.assertIsNone(r['verification'])

    def test_existing_different_content_never_overwritten(self):
        self.path.write_bytes(b'original')
        r = probe.create_and_verify(self.path, self.expected)
        self.assertEqual('blocked', r['state'])
        self.assertEqual(b'original', self.path.read_bytes())

    def test_write_error_without_result(self):
        original = Path.open
        def denied(path, mode='r', *args, **kwargs):
            if mode == 'xb':
                raise PermissionError('simulated')
            return original(path, mode, *args, **kwargs)
        with patch.object(Path, 'open', denied):
            r = probe.create_and_verify(self.path, self.expected)
        self.assertEqual('needs_attention', r['state'])
        self.assertEqual('PermissionError', r['write_error']['type'])
        self.assertEqual('not_matched', r['verification']['outcome'])

    def test_matching_bytes_do_not_hide_write_error(self):
        original = Path.open
        def error_after_content(path, mode='r', *args, **kwargs):
            if mode == 'xb':
                # Simulated error after content became visible, not real disk failure.
                path.write_bytes(self.expected)
                raise OSError('injected completion error')
            return original(path, mode, *args, **kwargs)
        with patch.object(Path, 'open', error_after_content):
            r = probe.create_and_verify(self.path, self.expected)
        self.assertEqual('matched', r['verification']['outcome'])
        self.assertEqual('needs_attention', r['state'])
        self.assertFalse(r['phase1_passed'])
        self.assertIsNotNone(r['write_error'])

    def test_unknown_readback_is_not_success(self):
        original = Path.open
        def unreadable(path, mode='r', *args, **kwargs):
            if mode == 'rb' and path.exists():
                raise PermissionError('simulated readback error')
            return original(path, mode, *args, **kwargs)
        with patch.object(Path, 'open', unreadable):
            r = probe.create_and_verify(self.path, self.expected)
        self.assertEqual('unknown', r['verification']['outcome'])
        self.assertEqual('needs_attention', r['state'])
        self.assertFalse(r['phase1_passed'])

    def test_symlink_is_blocked(self):
        self.path.symlink_to(self.path.parent / 'missing')
        r = probe.create_and_verify(self.path, self.expected)
        self.assertEqual('blocked', r['state'])

    def test_missing_parent_blocked(self):
        r = probe.create_and_verify(self.path / 'child', self.expected)
        self.assertEqual('blocked', r['state'])

    def test_interrupt_is_recorded_not_called_rollback(self):
        original = Path.open
        def interrupted(path, mode='r', *args, **kwargs):
            if mode == 'xb':
                raise KeyboardInterrupt()
            return original(path, mode, *args, **kwargs)
        with patch.object(Path, 'open', interrupted):
            r = probe.create_and_verify(self.path, self.expected)
        self.assertEqual('interrupted', r['state'])
        self.assertFalse(r['phase1_passed'])
        self.assertIsNone(r['verification'])

    def test_invalid_expected_rejected_before_file_creation(self):
        with self.assertRaises(UnicodeDecodeError):
            probe.create_and_verify(self.path, b'\xff')
        self.assertFalse(self.path.exists())

    def test_operations_have_different_ids(self):
        a = probe.create_and_verify(self.path, self.expected)
        b = probe.create_and_verify(self.path, self.expected)
        self.assertNotEqual(a['operation_id'], b['operation_id'])

    def test_demo_is_scoped(self):
        r = probe.run_demo()
        self.assertEqual(['completed', 'blocked'], [c['state'] for c in r['cases']])
        self.assertTrue(r['temporary_files_removed'])


if __name__ == '__main__':
    unittest.main()
