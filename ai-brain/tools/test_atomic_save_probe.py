#!/usr/bin/env python3
"""Temp fixtures; process exits are not power-loss or hardware tests."""
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

import atomic_save_probe as probe


class AtomicSaveTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        self.target = self.root / 'document.txt'
        self.target.write_bytes(b'old')

    def inspect(self, receipt):
        return probe.inspect_fixture(self.root, receipt['journal'])

    def test_normal_replacement(self):
        receipt = probe.save_fixture(self.root, b'new')
        self.assertEqual('completed_in_observed_run', receipt['state'])
        self.assertEqual(b'new', self.target.read_bytes())
        self.assertEqual('recorded_complete_and_current_match', self.inspect(receipt)['state'])
        self.assertEqual('not_proven', receipt['durability'])

    def test_new_file(self):
        self.target.unlink()
        receipt = probe.save_fixture(self.root, b'new')
        self.assertEqual('completed_in_observed_run', receipt['state'])

    def test_staging_error_preserves_original(self):
        def hook(event):
            if event == 'staged':
                raise OSError('injected before commit')
        receipt = probe.save_fixture(self.root, b'new', hook)
        self.assertEqual('needs_attention', receipt['state'])
        self.assertEqual(b'old', self.target.read_bytes())
        self.assertEqual('prior', self.inspect(receipt)['target_observation'])

    def test_replace_error_preserves_original(self):
        with patch.object(probe.os, 'replace', side_effect=OSError('injected')):
            receipt = probe.save_fixture(self.root, b'new')
        self.assertFalse(receipt['replace_returned'])
        self.assertEqual(b'old', self.target.read_bytes())

    def test_post_commit_error_does_not_claim_rollback(self):
        def hook(event):
            if event == 'replaced':
                raise OSError('injected after commit')
        receipt = probe.save_fixture(self.root, b'new', hook)
        self.assertTrue(receipt['replace_returned'])
        self.assertEqual('needs_attention', receipt['state'])
        self.assertEqual(b'new', self.target.read_bytes())
        self.assertEqual('needs_review', self.inspect(receipt)['state'])

    def test_sync_unsupported_stops_before_replacement(self):
        with patch.object(probe, 'sync_directory', side_effect=OSError('unsupported')):
            receipt = probe.save_fixture(self.root, b'new')
        self.assertEqual('needs_attention', receipt['state'])
        self.assertEqual(b'old', self.target.read_bytes())

    def test_changed_target_blocks_commit(self):
        def hook(event):
            if event == 'staged':
                self.target.write_bytes(b'external')
        receipt = probe.save_fixture(self.root, b'new', hook)
        self.assertFalse(receipt['replace_returned'])
        self.assertEqual(b'external', self.target.read_bytes())

    def test_journal_sync_failure_prevents_replace(self):
        with patch.object(probe.os, 'fsync', side_effect=OSError('injected journal sync error')):
            receipt = probe.save_fixture(self.root, b'new')
        self.assertEqual('needs_attention', receipt['state'])
        self.assertIn('journal_error_type', receipt)
        self.assertFalse(receipt['replace_returned'])
        self.assertEqual(b'old', self.target.read_bytes())

    def test_journal_creation_failure_is_explicit_exception(self):
        original = Path.open
        def blocked(path, mode='r', *args, **kwargs):
            if path.name.startswith('journal-') and mode == 'xb':
                raise PermissionError('injected journal creation error')
            return original(path, mode, *args, **kwargs)
        with patch.object(Path, 'open', blocked):
            with self.assertRaises(PermissionError):
                probe.save_fixture(self.root, b'new')
        self.assertEqual(b'old', self.target.read_bytes())

    def test_target_symlink_rejected(self):
        self.target.unlink()
        self.target.symlink_to(self.root / 'elsewhere')
        with self.assertRaises(ValueError):
            probe.save_fixture(self.root, b'new')

    def test_invalid_expected_has_no_journal(self):
        with self.assertRaises(UnicodeDecodeError):
            probe.save_fixture(self.root, b'\xff')
        self.assertFalse(list(self.root.glob('journal-*')))

    def test_post_completion_corruption_visible(self):
        receipt = probe.save_fixture(self.root, b'new')
        self.target.write_bytes(b'changed')
        self.assertEqual('needs_review', self.inspect(receipt)['state'])
        self.assertEqual('other', self.inspect(receipt)['target_observation'])

    def test_truncated_journal_not_success(self):
        receipt = probe.save_fixture(self.root, b'new')
        with (self.root / receipt['journal']).open('ab') as stream:
            stream.write(b'{"partial":')
        result = self.inspect(receipt)
        self.assertTrue(result['malformed'])
        self.assertEqual('needs_review', result['state'])

    def test_read_only_inspection_and_path_guard(self):
        receipt = probe.save_fixture(self.root, b'new')
        before = {p.name: p.read_bytes() for p in self.root.iterdir()}
        self.inspect(receipt)
        self.assertEqual(before, {p.name: p.read_bytes() for p in self.root.iterdir()})
        with self.assertRaises(ValueError):
            probe.inspect_fixture(self.root, '../journal-other.jsonl')

    def rewrite_journal(self, edit):
        receipt = probe.save_fixture(self.root, b'new')
        path = self.root / receipt['journal']
        entries = [json.loads(line) for line in path.read_text().splitlines()]
        edit(entries)
        path.write_text(''.join(json.dumps(e) + '\n' for e in entries))
        return self.inspect(receipt)

    def test_missing_operation_id_is_not_complete(self):
        def edit(entries):
            for entry in entries:
                entry.pop('operation_id')
        self.assertEqual('needs_review', self.rewrite_journal(edit)['state'])

    def test_wrong_target_does_not_describe_verified_file(self):
        self.assertEqual('needs_review', self.rewrite_journal(
            lambda entries: entries[0].update(target='other.txt'))['state'])

    def test_missing_prior_hash_is_incomplete_metadata(self):
        self.assertEqual('needs_review', self.rewrite_journal(
            lambda entries: entries[0].pop('before_sha256'))['state'])

    def test_boolean_sequence_is_not_integer_sequence(self):
        self.assertEqual('needs_review', self.rewrite_journal(
            lambda entries: entries[1].update(sequence=True))['state'])

    def test_boolean_schema_is_not_supported_version(self):
        def edit(entries):
            for entry in entries:
                entry['schema'] = True
        self.assertEqual('needs_review', self.rewrite_journal(edit)['state'])

    def test_duplicate_json_keys_are_not_silently_accepted(self):
        receipt = probe.save_fixture(self.root, b'new')
        path = self.root / receipt['journal']
        raw = path.read_text()
        # The later duplicate used to win silently in json.loads.
        path.write_text(raw.replace('"sequence": 0', '"sequence": 99, "sequence": 0', 1))
        self.assertEqual('needs_review', self.inspect(receipt)['state'])

    def test_actual_process_exits_at_four_boundaries(self):
        # os._exit bypasses cleanup and exception handling; host remains running.
        for boundary, expected in [('started', b'old'), ('staged', b'old'),
                                   ('commit_intent', b'old'), ('replaced', b'new')]:
            with self.subTest(boundary=boundary), tempfile.TemporaryDirectory() as directory:
                root = Path(directory)
                (root / 'document.txt').write_bytes(b'old')
                script = (
                    'import os,sys; from atomic_save_probe import save_fixture; '
                    'save_fixture(sys.argv[1], b"new", '
                    'lambda e: os._exit(73) if e == sys.argv[2] else None)'
                )
                child = subprocess.run([sys.executable, '-c', script, directory, boundary],
                                       cwd=Path(probe.__file__).parent, timeout=10,
                                       capture_output=True)
                self.assertEqual(73, child.returncode, child.stderr)
                self.assertEqual(expected, (root / 'document.txt').read_bytes())
                journal = next(root.glob('journal-*'))
                result = probe.inspect_fixture(root, journal.name)
                self.assertEqual(boundary, result['last_event'])
                self.assertEqual('needs_review', result['state'])
                self.assertFalse(result['automatic_repair'])


if __name__ == '__main__':
    unittest.main()
