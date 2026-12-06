#!/usr/bin/env python3
"""Isolated same-host copies, no USB or cross-platform claim."""
from pathlib import Path
import json
import tempfile
import unittest
from unittest.mock import patch

import save_restore_probe as probe


class RestoreTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        self.source = self.root / '원본'
        self.dest = self.root / '복원 with spaces'
        self.expected = probe.build_fixture(self.source)

    def test_copy_and_execute_destination_modules(self):
        self.assertTrue(probe.restore_fixture(self.source, self.dest, self.expected)['matched'])
        result = probe.inspect_at_destination(self.dest, self.expected)
        self.assertEqual('fixture_checks_passed', result['state'])
        self.assertTrue(result['post_integrity']['matched'])
        self.assertTrue(probe.verify(self.source, self.expected)['matched'])

    def test_existing_destination_refused_without_overwrite(self):
        self.dest.mkdir()
        (self.dest / 'keep').write_bytes(b'keep')
        with self.assertRaises(ValueError):
            probe.restore_fixture(self.source, self.dest, self.expected)
        self.assertEqual(b'keep', (self.dest / 'keep').read_bytes())

    def test_source_changed_blocks_copy(self):
        (self.source / 'state/document.txt').write_bytes(b'changed')
        with self.assertRaises(ValueError):
            probe.restore_fixture(self.source, self.dest, self.expected)
        self.assertFalse(self.dest.exists())

    def test_destination_changed_code_blocks_execution(self):
        probe.restore_fixture(self.source, self.dest, self.expected)
        (self.dest / 'tools/atomic_save_probe.py').write_text('raise RuntimeError("must not run")')
        with patch.object(probe.subprocess, 'run') as run:
            result = probe.inspect_at_destination(self.dest, self.expected)
        run.assert_not_called()
        self.assertEqual('blocked', result['state'])
        self.assertFalse(result['executed'])

    def test_missing_file_blocks_execution(self):
        probe.restore_fixture(self.source, self.dest, self.expected)
        (self.dest / 'state/document.txt').unlink()
        self.assertFalse(probe.inspect_at_destination(self.dest, self.expected)['executed'])

    def test_extra_file_blocks_execution(self):
        probe.restore_fixture(self.source, self.dest, self.expected)
        (self.dest / 'extra').write_bytes(b'unexpected')
        self.assertFalse(probe.inspect_at_destination(self.dest, self.expected)['executed'])

    def test_symlink_source_refused(self):
        (self.source / 'link').symlink_to(self.root / 'other')
        with self.assertRaises(ValueError):
            probe.restore_fixture(self.source, self.dest, self.expected)
        self.assertFalse(self.dest.exists())

    def test_nested_destination_refused(self):
        with self.assertRaises(ValueError):
            probe.restore_fixture(self.source, self.source / 'copy', self.expected)

    def test_process_failure_not_success(self):
        probe.restore_fixture(self.source, self.dest, self.expected)
        result = probe.subprocess.CompletedProcess([], 1, '', 'injected failure')
        with patch.object(probe.subprocess, 'run', return_value=result):
            inspected = probe.inspect_at_destination(self.dest, self.expected)
        self.assertEqual('needs_attention', inspected['state'])
        self.assertEqual(1, inspected['returncode'])

    def inspect_modified_source_snapshot(self):
        # Changes are already in the source snapshot: transfer hashes can match
        # while the saved operation's evidence is incomplete or inconsistent.
        expected = probe.inventory(self.source)
        probe.restore_fixture(self.source, self.dest, expected)
        result = probe.inspect_at_destination(self.dest, expected)
        self.assertTrue(result['integrity']['matched'])
        self.assertTrue(result['post_integrity']['matched'])
        return result

    def change_policy_receipt(self, edit):
        path = self.source / 'state/policy_receipt.json'
        receipt = json.loads(path.read_text(encoding='utf-8'))
        edit(receipt)
        path.write_text(json.dumps(receipt), encoding='utf-8')

    def test_late_completion_warning_not_erased_by_copy(self):
        def edit(r):
            r['state'] = 'completed_after_deadline'
            r['deadline'] = 'expired_after_commit'
        self.change_policy_receipt(edit)
        self.assertEqual('needs_attention', self.inspect_modified_source_snapshot()['state'])

    def test_late_cancel_warning_not_erased_by_copy(self):
        self.change_policy_receipt(lambda r: r.update(
            cancellation='observed_after_commit_not_rolled_back'))
        self.assertEqual('needs_attention', self.inspect_modified_source_snapshot()['state'])

    def test_policy_operation_id_must_match_journal(self):
        self.change_policy_receipt(lambda r: r['operation'].update(operation_id='wrong-id'))
        self.assertEqual('needs_attention', self.inspect_modified_source_snapshot()['state'])

    def test_incomplete_source_journal_needs_review_even_when_hashes_match(self):
        journal = next((self.source / 'state').glob('journal-*'))
        lines = journal.read_bytes().splitlines(keepends=True)
        journal.write_bytes(b''.join(lines[:-1]))
        self.assertEqual('needs_attention', self.inspect_modified_source_snapshot()['state'])

    def test_source_target_disagrees_with_journal_even_when_hashes_match(self):
        (self.source / 'state/document.txt').write_bytes(b'internally inconsistent')
        self.assertEqual('needs_attention', self.inspect_modified_source_snapshot()['state'])

    def test_source_journal_wrong_target_not_hidden_by_matching_copy(self):
        journal = next((self.source / 'state').glob('journal-*'))
        entries = [json.loads(line) for line in journal.read_text().splitlines()]
        entries[0]['target'] = 'unrelated.txt'
        journal.write_text(''.join(json.dumps(entry) + '\n' for entry in entries))
        result = self.inspect_modified_source_snapshot()
        self.assertEqual('needs_attention', result['state'])
        self.assertTrue(result['report']['inspection']['malformed'])
        self.assertIsNone(result['report']['isolated_policy_smoke'])

    def test_timeout_surfaces(self):
        probe.restore_fixture(self.source, self.dest, self.expected)
        with patch.object(probe.subprocess, 'run',
                          side_effect=probe.subprocess.TimeoutExpired('fixture', 20)):
            with self.assertRaises(probe.subprocess.TimeoutExpired):
                probe.inspect_at_destination(self.dest, self.expected)


if __name__ == '__main__':
    unittest.main()
