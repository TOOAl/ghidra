#!/usr/bin/env python3
"""Independent destructive probes for transfer integrity; only temporary fixtures."""
import contextlib
import io
import tempfile
import unittest
from pathlib import Path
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
        for rel in ('models/new.gguf', 'runtime/llama-server', 'specimens/user.bin',
                    'state/new.db', 'skills/skill_new.py', 'vault/00_Raw/new.md'):
            self.assertEqual('B', P.classify(rel), rel)
        self.assertEqual('C', P.classify('state/wiki_index.db'))

    def test_missing_manifest_fails(self):
        with contextlib.redirect_stdout(io.StringIO()):
            self.assertEqual(1, P.cmd_verify(self.root, None))

    def test_nested_destination_rejected(self):
        with patch.object(P, 'BRAIN', self.root), contextlib.redirect_stdout(io.StringIO()):
            self.assertEqual(1, P.cmd_ship(self.root / 'nested'))
        self.assertFalse((self.root / 'nested').exists())

    def test_symlink_refused(self):
        (self.root / 'linked').symlink_to(self.root / 'launch_brain.py')
        with patch.object(P, 'BRAIN', self.root):
            with self.assertRaises(ValueError):
                P.copy_brain(Path(self.tmp.name) / 'dest')


if __name__ == '__main__':
    unittest.main()
