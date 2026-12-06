#!/usr/bin/env python3
import hashlib
import json
import unittest
from pathlib import Path
import sys
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from brain_engine.nested_event_scope import inspect_nested_events

SHA='fba39795ce4da93dd12d48462f29b356644c98af1ad61cf398c5451ff795382d'


class NestedEventTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        path=ROOT/'evaluation/nested_event_scope_dev_v1.json'
        assert hashlib.sha256(path.read_bytes()).hexdigest()==SHA
        cls.cases=json.loads(path.read_text())['cases']

    def test_question_target_changes_actor_but_not_actual_world_status(self):
        for case in self.cases:
            result=inspect_nested_events(case)
            self.assertEqual(result['status'],case['gold']['status'])
            self.assertEqual(result['surface_actor'],case['gold']['surface_actor'])
            self.assertIsNone(result['actual_person'])
            self.assertIsNone(result['actual_help_occurred'])
            if result['status']=='described_under_supplied_graph':
                self.assertEqual(result['evidence']['origin'],'author_supplied_not_verified')


if __name__=='__main__':unittest.main()
