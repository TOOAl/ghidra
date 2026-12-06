#!/usr/bin/env python3
import hashlib
import json
import unittest
from pathlib import Path
import sys
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from brain_engine.cross_language_nuance import compare_supplied_frames

SHA='93b25c27af61429acc5f72c9b564d15f064c4522c1c7c92eb86e253e0f1b97f2'


class NuanceTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        p=ROOT/'evaluation/cross_language_nuance_dev_v1.json'
        assert hashlib.sha256(p.read_bytes()).hexdigest()==SHA
        cls.cases={c['id']:c for c in json.loads(p.read_text())['cases']}

    def output(self,key):
        c=self.cases[key]
        return compare_supplied_frames(c['ko_frame'],c['en_frame'],c['python'])

    def test_tone_may_differ_without_erasing_core(self):
        r=self.output('polite_vs_neutral')
        self.assertEqual(r['decision'],'text_core_aligned')
        self.assertTrue(r['tone_differs'])
        self.assertFalse(r['semantic_completeness_verified'])
        self.assertIn('attribution',r['code_unverified_fields'])
        self.assertFalse(self.output('same_tone')['tone_differs'])

    def test_critical_meaning_differences_are_not_nuance(self):
        for name,field in [('operation_flip','operation'),('negation_flip','polarity'),
                           ('conditional_flip','condition'),('unit_flip','unit'),('reported_flip','attribution')]:
            r=self.output(name)
            self.assertEqual(r['decision'],'critical_difference')
            self.assertIn(field,r['fields'])
        self.assertEqual(self.output('unknown_source')['decision'],'held')

    def test_code_operator_and_missing_fields(self):
        self.assertEqual(self.output('code_addition')['code_operation'],'contradicted_under_ast_subset')
        c=self.cases['polite_vs_neutral']
        broken=dict(c['ko_frame']);broken.pop('condition')
        self.assertEqual(compare_supplied_frames(broken,c['en_frame'],c['python'])['decision'],'held')
        broken=dict(c['ko_frame']);broken['unit']=[]
        self.assertEqual(compare_supplied_frames(broken,c['en_frame'],c['python'])['decision'],'held')


if __name__=='__main__':unittest.main()
