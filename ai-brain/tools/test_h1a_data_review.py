#!/usr/bin/env python3
import hashlib
import json
from pathlib import Path
import sys
import unittest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from prepare_h1a_data_review import OUTPUT, build_cases, public_input, shortcut_audit
from brain_engine.h1a_span import utf8_view


class H1aDataTests(unittest.TestCase):
    def setUp(self):
        self.cases = build_cases()

    def test_counts_and_saved_generation(self):
        self.assertEqual(len(self.cases),72)
        self.assertEqual(len({c['document_id'] for c in self.cases}),24)
        self.assertEqual(json.loads((OUTPUT/'cases.json').read_text()),self.cases)
        manifest=json.loads((OUTPUT/'manifest.json').read_text())
        self.assertEqual(manifest['cases_sha256'],hashlib.sha256((OUTPUT/'cases.json').read_bytes()).hexdigest())
        self.assertEqual(manifest['generator_sha256'],hashlib.sha256((ROOT/'tools/prepare_h1a_data_review.py').read_bytes()).hexdigest())

    def test_family_disjoint_but_development_is_not_blind(self):
        for fid in {c['family_id'] for c in self.cases}:
            self.assertEqual(len({c['split'] for c in self.cases if c['family_id']==fid}),1)
        train={c['text'] for c in self.cases if c['split']=='train_candidate'}
        dev={c['text'] for c in self.cases if c['split']!='train_candidate'}
        self.assertFalse(train & dev)
        self.assertTrue(all(not c['evaluation_ready'] for c in self.cases))
        self.assertTrue(all(c['question_variant']=='old' for c in self.cases if c['split']=='train_candidate'))

    def test_unicode_targets_and_byte_limits(self):
        for case in self.cases:
            utf8_view(case['text'],256)
            utf8_view(case['question'],128)
            if case['expected_span'] is not None:
                start,end=case['expected_span']
                self.assertEqual(case['text'][start:end],case['answer_text'])
                self.assertLess(start,end)
            else:
                self.assertIsNone(case['answer_text'])
                self.assertIn(case['construction'],('location_only','conditional_only'))

    def test_question_pair_requires_different_spans_when_answerable(self):
        groups={}
        for case in self.cases:
            groups.setdefault((case['document_id'],case['question_variant']),[]).append(case)
        for group in groups.values():
            self.assertEqual(len(group),2)
            self.assertEqual(group[0]['text'],group[1]['text'])
            if group[0]['expected_span'] is not None:
                self.assertNotEqual(group[0]['expected_span'],group[1]['expected_span'])

    def test_same_development_texts_share_old_new_question_partition(self):
        dev=[c for c in self.cases if c['split']!='train_candidate']
        for doc in {c['document_id'] for c in dev}:
            rows=[c for c in dev if c['document_id']==doc]
            self.assertEqual(len(rows),4)
            for role in ('helper','recipient'):
                pair=[c for c in rows if c['query_role']==role]
                self.assertEqual(pair[0]['expected_span'],pair[1]['expected_span'])

    def test_public_input_excludes_all_annotation_metadata(self):
        for case in self.cases:
            raw=public_input(case)
            self.assertEqual(set(raw),{'text','question'})
            self.assertNotIn('expected_span',raw)
            self.assertNotIn('entity_spans',raw)

    def test_shortcut_audit_and_null_denominators(self):
        results=shortcut_audit(self.cases)
        self.assertEqual(results,json.loads((OUTPUT/'shortcut_audit.json').read_text()))
        for split,scores in results.items():
            rows=[c for c in self.cases if c['split']==split]
            missing=sum(c['expected_span'] is None for c in rows)
            self.assertEqual(scores['always_null']['correct'],missing)
            self.assertEqual(scores['always_null']['answerable_correct'],0)
            self.assertEqual(scores['question_keyed_position']['answerable_total'],len(rows)-missing)


if __name__=='__main__':unittest.main()
