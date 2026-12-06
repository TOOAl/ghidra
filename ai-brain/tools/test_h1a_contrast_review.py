#!/usr/bin/env python3
import hashlib
import json
import sys
import unittest
from collections import defaultdict
from pathlib import Path

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from brain_engine.h1a_span import utf8_view
from prepare_h1a_contrast_review import ROOT, OUTPUT, build_cases
from audit_h1a_shortcuts import predict, majority_bound


class ContrastReviewTests(unittest.TestCase):
    def setUp(self):self.cases=build_cases()

    def test_saved_counts_and_provenance(self):
        self.assertEqual(len(self.cases),128)
        self.assertEqual(len({c['document_id'] for c in self.cases}),32)
        self.assertEqual(len({c['case_id'] for c in self.cases}),128)
        self.assertEqual(json.loads((OUTPUT/'cases.json').read_text()),self.cases)
        m=json.loads((OUTPUT/'manifest.json').read_text())
        for name,sha in m['source_sha256'].items():
            self.assertEqual(hashlib.sha256((ROOT/name).read_bytes()).hexdigest(),sha)
        self.assertEqual(hashlib.sha256((OUTPUT/'cases.json').read_bytes()).hexdigest(),m['cases_sha256'])

    def test_unicode_offsets_clause_containment_and_byte_limits(self):
        for c in self.cases:
            utf8_view(c['text'],256);utf8_view(c['question'],128)
            if c['expected_span'] is None:
                self.assertIsNone(c['answer_text']);self.assertIsNone(c['evidence_clause_span'])
            else:
                a,b=c['expected_span'];x,y=c['evidence_clause_span']
                self.assertTrue(x<=a<b<=y)
                self.assertEqual(c['text'][a:b],c['answer_text'])

    def test_paraphrases_preserve_role_targets_negation_changes_support(self):
        grouped={}
        for c in self.cases:
            grouped[c['family_id'],c['construction'],c['question_scope'],c['query_role']]=c
        for c in self.cases:
            if c['construction']=='active' and c['question_scope']=='asserted_event':
                key=(c['family_id'],c['question_scope'],c['query_role'])
                for kind in ['paraphrase','passive']:
                    self.assertEqual(c['answer_text'],grouped[key[0],kind,key[1],key[2]]['answer_text'])
                self.assertIsNone(grouped[key[0],'negated',key[1],key[2]]['answer_text'])

    def test_mixed_source_requires_different_clause_not_keyword_null(self):
        pairs=defaultdict(dict)
        for c in self.cases:
            if c['construction'].startswith('mixed'):
                pairs[c['document_id'],c['query_role']][c['question_scope']]=c
        self.assertEqual(len(pairs),16)
        for pair in pairs.values():
            a,b=pair['asserted_event'],pair['conditional_role']
            self.assertIsNotNone(a['expected_span']);self.assertIsNotNone(b['expected_span'])
            self.assertNotEqual(a['answer_text'],b['answer_text'])
            self.assertGreater(a['evidence_clause_span'][0],b['evidence_clause_span'][1])

    def test_each_question_has_positive_and_null_targets(self):
        bound=majority_bound(self.cases,lambda c:c['question'],lambda c:c['expected_span'] is not None)
        self.assertEqual(bound['distinct_inputs'],4)
        self.assertEqual(bound['mixed_target_inputs'],4)

    def test_prior_template_rule_fails_on_added_positive_cases(self):
        rows=[c for c in self.cases if c['construction']=='paraphrase' and c['question_scope']=='asserted_event']
        self.assertEqual(len(rows),8)
        self.assertTrue(all(c['expected_span'] is not None for c in rows))
        self.assertTrue(all(predict(c['text'],c['question'])!=c['expected_span'] for c in rows))
        self.assertTrue(all(not c['evaluation_ready'] and not c['training_authorized'] for c in self.cases))
        self.assertEqual(len({c['split'] for c in self.cases}),1)


if __name__=='__main__':unittest.main()
