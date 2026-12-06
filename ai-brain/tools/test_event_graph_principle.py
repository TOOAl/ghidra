#!/usr/bin/env python3
import copy
import hashlib
import json
import unittest
from pathlib import Path
import sys
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from brain_engine.event_graph_principle import inspect_graph

SHA='6b075bbe6ca6143347c0429a84ffa848560c04c02ad5867048afdf8400708730'


class EventGraphTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        path=ROOT/'evaluation/event_graph_principle_dev_v2.json'
        assert hashlib.sha256(path.read_bytes()).hexdigest()==SHA
        cls.cases={c['id']:c for c in json.loads(path.read_text())['cases']}

    def test_roles_and_epistemic_levels_not_collapsed(self):
        for name,actor in [('speech_vs_helper','선배가'),('indefinite','누군가'),
                           ('reported','선배가'),('second_event','동생이'),
                           ('negative','선배가'),('conditional','민지가')]:
            result=inspect_graph(self.cases[name])
            self.assertEqual(result['surface_mention'],actor)
            self.assertIsNone(result['actual_person'])
            self.assertIsNone(result['actual_help_occurred'])
            self.assertEqual(result['evidence']['origin'],'author_supplied_graph_not_verified')
        self.assertEqual(inspect_graph(self.cases['deictic'])['claim_bound_referent'],'하린')
        self.assertIsNone(inspect_graph(self.cases['indefinite'])['claim_bound_referent'])
        self.assertEqual(inspect_graph(self.cases['reported'])['evidence']['assertion'],'reported')

    def test_broken_graph_fails_closed(self):
        case=copy.deepcopy(self.cases['reported']);case['edges']=[]
        self.assertEqual(inspect_graph(case)['status'],'held')
        case=copy.deepcopy(self.cases['name']);case['events'][0]['actor_span']=[0,1000]
        self.assertEqual(inspect_graph(case)['status'],'held')
        case=copy.deepcopy(self.cases['name']);case['events'][0]['reference_class']=[]
        self.assertEqual(inspect_graph(case)['status'],'held')
        case=copy.deepcopy(self.cases['name']);case['events'][0]['actor_span']=[0,3]
        # A valid substring can still have a wrong semantic label; structure is not truth.
        self.assertEqual(inspect_graph(case)['status'],'described_under_supplied_graph')


if __name__=='__main__':unittest.main()
