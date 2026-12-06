#!/usr/bin/env python3
"""Contract checks for isolated scope trial and immutable authored suite."""
import hashlib
import json
import unittest
from pathlib import Path
from run_language_negation_scope_trial import ROOT, SUITE_SHA, rows, run


class NegationScopeTrialTests(unittest.TestCase):
    def test_frozen_suite_and_training_inventory(self):
        path=ROOT/'evaluation/language_negation_scope_dev_v1.json'
        self.assertEqual(hashlib.sha256(path.read_bytes()).hexdigest(),SUITE_SHA)
        self.assertEqual(len(rows()),20)
        self.assertEqual(len(json.loads(path.read_text())['cases']),10)

    def test_comparison_and_safety_on_authored_cases(self):
        report=run()
        self.assertFalse(report['model_installed'])
        control,candidate=report['token_control'],report['right_neighbor']
        self.assertEqual((control['joint_correct'],candidate['joint_correct']),(2,7))
        for group in (control,candidate):
            self.assertEqual(group['unsupported_assertions'],0)
            self.assertEqual(group['world_event_assertions'],0)
            self.assertEqual(group['wrong_given_answered'],0)
        by_id={r['id']:r for r in candidate['rows']}
        self.assertEqual(by_id['shift_exclude_self']['referent'],'준호')
        self.assertEqual(by_id['shift_exclude_listener']['referent'],'하린')
        for name in ('quote_unknown','speaker_conflict','unseen_negation_cue'):
            self.assertEqual(by_id[name]['status'],'held')


if __name__=='__main__':unittest.main()
