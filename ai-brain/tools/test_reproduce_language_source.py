#!/usr/bin/env python3
import tempfile
import unittest
from pathlib import Path
import numpy as np
from reproduce_language_source import reproduce_source
from audit_language_event_evidential_challenge import ROOT


class ReproductionTests(unittest.TestCase):
    def test_missing_ignored_snapshot_reproduces(self):
        with tempfile.TemporaryDirectory() as tmp:
            fresh=reproduce_source(Path(tmp))
            self.assertEqual(fresh.updates,400)
            self.assertTrue(np.isfinite(fresh.state_w).all())
        # On a local workspace containing a snapshot, equality is checked.
        saved_or_fresh=reproduce_source(ROOT)
        self.assertTrue(np.array_equal(fresh.state_w,saved_or_fresh.state_w))

    def test_corrupted_present_snapshot_fails(self):
        with tempfile.TemporaryDirectory() as tmp:
            p=Path(tmp)/'state/language_understanding/principle_trials/context_student_seed7_v3/student.npz'
            p.parent.mkdir(parents=True)
            p.write_bytes(b'forged')
            with self.assertRaises(ValueError):reproduce_source(Path(tmp))


if __name__=='__main__':unittest.main()
