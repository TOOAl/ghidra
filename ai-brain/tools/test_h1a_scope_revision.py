#!/usr/bin/env python3
import hashlib
import json
import sys
import unittest
from pathlib import Path

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from prepare_h1a_scope_revision import OUTPUT, build_cases
from prepare_h1a_data_review import public_input
from brain_engine.h1a_span import utf8_view


class ScopeRevisionTests(unittest.TestCase):
    def setUp(self):
        self.cases=build_cases()

    def test_saved_revision_and_original_hashes(self):
        self.assertEqual(len(self.cases),84)
        self.assertEqual(json.loads((OUTPUT/'cases.json').read_text()),self.cases)
        manifest=json.loads((OUTPUT/'manifest.json').read_text())
        original=ROOT/'state/language_understanding/h1a_data_review01'
        digest=hashlib.sha256((original/'cases.json').read_bytes()).hexdigest()
        self.assertEqual(digest,manifest['source_v1_sha256'])
        self.assertEqual(digest,json.loads((original/'manifest.json').read_text())['cases_sha256'])
        self.assertEqual(hashlib.sha256((OUTPUT/'cases.json').read_bytes()).hexdigest(),manifest['cases_sha256'])
        for name,sha in manifest['code_sha256'].items():
            self.assertEqual(hashlib.sha256((ROOT/name).read_bytes()).hexdigest(),sha)

    def test_conditional_scope_pairs_change_answer_not_source(self):
        pairs={}
        for case in self.cases:
            if case['construction']=='conditional_only':
                pairs.setdefault(case['parent_case_id'],[]).append(case)
        self.assertEqual(len(pairs),12)
        for pair in pairs.values():
            self.assertEqual(len(pair),2)
            asserted,assumed=sorted(pair,key=lambda c:c['question_scope'])
            self.assertEqual(asserted['question_scope'],'asserted_event')
            self.assertEqual(assumed['question_scope'],'conditional_role')
            self.assertEqual(asserted['text'],assumed['text'])
            self.assertNotEqual(asserted['question'],assumed['question'])
            self.assertIsNone(asserted['expected_span'])
            self.assertIsNotNone(assumed['expected_span'])

    def test_all_targets_character_valid_and_input_byte_limits(self):
        for case in self.cases:
            utf8_view(case['question'],128)
            utf8_view(case['text'],256)
            if case['expected_span'] is not None:
                a,b=case['expected_span']
                self.assertEqual(case['text'][a:b],case['answer_text'])
            self.assertEqual(set(public_input(case)),{'text','question'})

    def test_scope_not_cross_split_leak_and_no_independent_claim(self):
        for fid in {c['family_id'] for c in self.cases}:
            self.assertEqual(len({c['split'] for c in self.cases if c['family_id']==fid}),1)
        for split in {c['split'] for c in self.cases}:
            rows=[c for c in self.cases if c['split']==split]
            self.assertEqual(len(rows),28)
            self.assertEqual(sum(c['expected_span'] is None for c in rows),8)
        self.assertTrue(all(not c['evaluation_ready'] for c in self.cases))
        self.assertTrue(all('pending_independent' in c['review_status'] for c in self.cases))

    def test_conditional_keyword_null_shortcut_not_sufficient(self):
        rows=[c for c in self.cases if c['construction']=='conditional_only']
        self.assertEqual(len(rows),24)
        self.assertTrue(all('면' in c['text'] for c in rows))
        self.assertEqual(sum(c['expected_span'] is None for c in rows),12)
        # Half the same conditional texts now require a source span under assumed scope.
        self.assertEqual(sum(c['expected_span'] is not None for c in rows),12)

    def test_draft_still_blocks_training_and_excludes_scope_metadata(self):
        draft=json.loads((OUTPUT/'pilot_draft.json').read_text())
        self.assertEqual(draft['status'],'data_review_draft_not_training_authorization')
        self.assertEqual(draft['new_training_runs'],0)
        self.assertIn('question_scope',draft['forbidden_model_inputs'])
        self.assertIsNone(draft['adoption_thresholds'])
        self.assertEqual(draft['gates']['independent_semantic_review'],'pending')


if __name__=='__main__':unittest.main()
