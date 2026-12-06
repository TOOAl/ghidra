#!/usr/bin/env python3
import hashlib
import json
import sys
import unittest
from collections import Counter,defaultdict
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from brain_engine.h1a_span import utf8_view
from prepare_h1a_negation_clarification import ROOT, OUTPUT, build_cases
from prepare_h1a_semantic_review import build_packet,validate_responses


class NegationClarificationTests(unittest.TestCase):
    def setUp(self):self.cases=build_cases()

    def test_counts_and_reproducibility(self):
        self.assertEqual(len(self.cases),24)
        self.assertEqual(len({c['document_id'] for c in self.cases}),4)
        self.assertEqual(len({c['case_id'] for c in self.cases}),24)
        self.assertEqual(json.loads((OUTPUT/'cases.json').read_text()),self.cases)

    def test_codepoint_targets_and_byte_limits(self):
        for c in self.cases:
            utf8_view(c['text'],256);utf8_view(c['question'],128)
            if c['expected_span'] is not None:
                a,b=c['expected_span'];x,y=c['evidence_clause_span']
                self.assertEqual(c['text'][a:b],c['answer_text'])
                self.assertTrue(x<=a<b<=y)
            else:self.assertIsNone(c['evidence_clause_span'])

    def test_negative_roles_are_answerable_not_asserted_as_real_event(self):
        rows=[c for c in self.cases if c['document_id']=='negative_only']
        for c in rows:
            self.assertEqual(c['expected_span'] is not None,c['question_scope']=='negative')
        self.assertEqual([c['answer_text'] for c in rows if c['question_scope']=='negative'],['나래','민수'])

    def test_mixed_scopes_select_distinct_occurrences(self):
        mixed=[c for c in self.cases if c['document_id']=='mixed']
        self.assertTrue(all(c['expected_span'] is not None for c in mixed))
        self.assertEqual(len({tuple(c['expected_span']) for c in mixed}),6)
        # Repeated name must be selected from its requested clause, not first mention.
        mins=[c for c in mixed if c['answer_text']=='민수']
        self.assertEqual(len(mins),2)
        self.assertNotEqual(mins[0]['expected_span'],mins[1]['expected_span'])

    def test_each_question_has_answer_and_null_but_not_independent_samples(self):
        groups=defaultdict(list)
        for c in self.cases:groups[c['question']].append(c)
        self.assertEqual(len(groups),6)
        for rows in groups.values():
            self.assertEqual(Counter(c['expected_span'] is not None for c in rows),{True:2,False:2})
        self.assertTrue(all(not c['evaluation_ready'] and not c['training_authorized'] for c in self.cases))

    def test_packet_pending_and_old_dataset_preserved(self):
        prompts,keys,responses=build_packet(self.cases)
        self.assertEqual(json.loads((OUTPUT/'prompts.json').read_text()),prompts)
        self.assertEqual(validate_responses(prompts,responses)['counts']['pending'],24)
        m=json.loads((OUTPUT/'manifest.json').read_text())
        old=ROOT/'state/language_understanding/h1a_contrast_review01/cases.json'
        self.assertEqual(hashlib.sha256(old.read_bytes()).hexdigest(),m['unchanged_original_sha256'])
        for n,h in m['source_sha256'].items():self.assertEqual(hashlib.sha256((ROOT/n).read_bytes()).hexdigest(),h)
        for n,h in m['file_sha256'].items():self.assertEqual(hashlib.sha256((OUTPUT/n).read_bytes()).hexdigest(),h)


if __name__=='__main__':unittest.main()
