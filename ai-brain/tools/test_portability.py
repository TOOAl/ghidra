#!/usr/bin/env python3
"""Independent destructive probes for transfer integrity; only temporary fixtures."""
import contextlib
import io
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import brain_portability as P


class TransferTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name) / 'source'
        self.root.mkdir()
        for rel in ('launch_brain.py', 'models/learned.gguf', 'state/learned.json',
                    'skills/skill_new.py', 'vault/00_Raw/new.md', 'specimens/new.bin'):
            p = self.root / rel
            p.parent.mkdir(parents=True, exist_ok=True)
            p.write_bytes(b'original')
        self.man = P.build_manifest(self.root)

    def problems(self):
        with contextlib.redirect_stdout(io.StringIO()):
            return P.verify_against_manifest(self.root, self.man)

    def make_symlink_or_skip(self, link, target):
        try:
            link.symlink_to(target)
        except (NotImplementedError, OSError) as exc:
            self.skipTest(f"symlinks are unavailable on this host: {exc}")

    def test_pristine(self):
        self.assertEqual([], self.problems())

    def test_missing_learned_state(self):
        (self.root / 'state/learned.json').unlink()
        self.assertTrue(any('빠짐[B]' in x for x in self.problems()))

    def test_same_size_corruption(self):
        (self.root / 'models/learned.gguf').write_bytes(b'corrupt!')
        self.assertTrue(any('손상[B]' in x for x in self.problems()))

    def test_extra_state(self):
        (self.root / 'state/extra.json').write_text('{}')
        self.assertTrue(any('초과' in x for x in self.problems()))

    def test_conservative_tiers(self):
        for rel in (
            'models/new.gguf', 'runtime/llama-server', 'specimens/user.bin',
            'state/new.db', 'state/failure_learning/failures.jsonl',
            'state/soul.json', 'skills/skill_new.py', 'vault/00_Raw/new.md',
            '.cache/isolated_model/model.safetensors',
            'research/alternative_datasets/nsmc_repo/.git/objects/pack/data.pack',
            'data/evaluation/results/run.json', 'evaluation/local_model_manifest.json',
            'vendor/offline.whl', 'ai-brain/state/feedback.json',
        ):
            self.assertEqual('B', P.classify(rel), rel)
        self.assertEqual('C', P.classify('state/wiki_index.db'))
        self.assertEqual('C', P.classify('state/brain.lock'))

    def test_nested_git_data_is_in_manifest_and_copy(self):
        rel = '.cache/isolated_model/.git/objects/pack/model.pack'
        source_file = self.root / rel
        source_file.parent.mkdir(parents=True)
        source_file.write_bytes(b'embedded repository data')
        secret_config = source_file.parents[2] / 'config'
        secret_config.write_text('[remote "origin"]\\nurl = https://example.invalid/repo.git\\n')
        manifest = P.build_manifest(self.root)
        entry = next(item for item in manifest['files'] if item['path'] == rel)
        self.assertEqual('B', entry['tier'])
        self.assertFalse(any(item['path'].endswith('/.git/config') for item in manifest['files']))

        destination = Path(self.tmp.name) / 'destination'
        with patch.object(P, 'BRAIN', self.root):
            P.copy_brain(destination)
        with contextlib.redirect_stdout(io.StringIO()):
            self.assertEqual([], P.verify_against_manifest(destination, manifest))
        self.assertEqual(b'embedded repository data', (destination / rel).read_bytes())
        self.assertFalse((destination / secret_config.relative_to(self.root)).exists())

    def test_verify_detects_regular_file_changed_to_symlink(self):
        target = Path(self.tmp.name) / 'external'
        target.write_bytes(b'original')
        source = self.root / 'launch_brain.py'
        source.unlink()
        self.make_symlink_or_skip(source, target)
        problems = self.problems()
        self.assertTrue(any('링크 형태 불일치' in item for item in problems))

    def test_ship_refuses_low_space_before_manifest_or_copy(self):
        destination = Path(self.tmp.name) / 'destination'
        with (
            patch.object(P, 'BRAIN', self.root),
            patch.object(P.shutil, 'disk_usage', return_value=SimpleNamespace(free=0)),
            patch.object(P, 'build_manifest', side_effect=AssertionError('should not hash/copy')),
            contextlib.redirect_stdout(io.StringIO()),
        ):
            self.assertEqual(1, P.cmd_ship(destination))
        self.assertFalse(destination.exists())

    def test_manifest_output_refuses_to_overwrite_existing_file(self):
        output = Path(self.tmp.name) / 'preserve.json'
        output.write_text('keep-me')
        with patch.object(P, 'build_manifest', side_effect=AssertionError('must not overwrite')):
            with contextlib.redirect_stdout(io.StringIO()):
                self.assertEqual(1, P.cmd_manifest(output))
        self.assertEqual('keep-me', output.read_text())

    def test_manifest_output_must_be_outside_source(self):
        output = self.root / 'private-manifest.json'
        with (
            patch.object(P, 'BRAIN', self.root),
            patch.object(P, 'build_manifest', side_effect=AssertionError('must not scan')),
            contextlib.redirect_stdout(io.StringIO()),
        ):
            self.assertEqual(1, P.cmd_manifest(output))
        self.assertFalse(output.exists())

    def test_manifest_output_must_be_outside_git_worktree(self):
        output = P.BRAIN.parent / '.git' / f'{Path(self.tmp.name).name}-private-manifest.json'
        self.assertFalse(output.exists())
        with patch.object(P, 'build_manifest', side_effect=AssertionError('must not scan')):
            with contextlib.redirect_stdout(io.StringIO()):
                self.assertEqual(1, P.cmd_manifest(output))
        self.assertFalse(output.exists())

    def test_missing_manifest_fails(self):
        with contextlib.redirect_stdout(io.StringIO()):
            self.assertEqual(1, P.cmd_verify(self.root, None))

    def test_nested_destination_rejected(self):
        with patch.object(P, 'BRAIN', self.root), contextlib.redirect_stdout(io.StringIO()):
            self.assertEqual(1, P.cmd_ship(self.root / 'nested'))
        self.assertFalse((self.root / 'nested').exists())

    def test_symlink_refused(self):
        self.make_symlink_or_skip(
            self.root / 'linked', self.root / 'launch_brain.py'
        )
        with patch.object(P, 'BRAIN', self.root):
            with self.assertRaises(ValueError):
                P.copy_brain(Path(self.tmp.name) / 'dest')


if __name__ == '__main__':
    unittest.main()
