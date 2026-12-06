#!/usr/bin/env python3
"""Check recorded selection provenance links, not reviewer truth or independence."""
import hashlib
import json
import unittest
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
PACKET=ROOT/'state/language_understanding/h1a_negation_clarification01'
FEEDBACK=ROOT/'state/language_understanding/h1a_user_feedback01/feedback.json'


class UserFeedbackTests(unittest.TestCase):
    def setUp(self):self.record=json.loads(FEEDBACK.read_text())

    def test_binding_and_items_match_packet(self):
        r=self.record
        self.assertEqual(r['packet_manifest_sha256'],hashlib.sha256((PACKET/'manifest.json').read_bytes()).hexdigest())
        self.assertEqual(r['packet_cases_sha256'],hashlib.sha256((PACKET/'cases.json').read_bytes()).hexdigest())
        cases={c['case_id']:c for c in json.loads((PACKET/'cases.json').read_text())}
        prompts={p['review_id']:p for p in json.loads((PACKET/'prompts.json').read_text())}
        for item in r['items']:
            c=cases[item['case_id']];p=prompts[item['review_id']]
            self.assertEqual(item['text'],c['text']);self.assertEqual(item['question'],c['question'])
            self.assertEqual((item['text'],item['question']),(p['text'],p['question']))
            chosen=next(o for o in item['presented_options'] if o['id']==item['selected_option_id'])
            self.assertEqual(chosen['label'],item['selected_answer_text'])
            self.assertTrue(item['matches_author_answer_text'])
            self.assertEqual(item['selected_answer_text'],c['answer_text'])

    def test_only_observed_choices_not_invented_review(self):
        self.assertEqual([(i['tool_question_id'],i['selected_option_id']) for i in self.record['items']],
                         [('negative_relation_subject','narae'),('mixed_positive_subject','minsu')])
        self.assertEqual(self.record['unique_items_answered'],2)
        for item in self.record['items']:
            for name in ['custom_response','user_supplied_span','user_supplied_rationale']:self.assertIsNone(item[name])
            self.assertFalse(item['naturalness_explicitly_endorsed'])
        for name in ['independence_verified','semantic_certified','evaluation_ready','training_authorized']:
            self.assertFalse(self.record[name])
        self.assertEqual(self.record['full_reviews_completed'],0)
        template=json.loads((PACKET/'responses_template.json').read_text())
        self.assertTrue(all(row['verdict']=='pending' for row in template['responses']))


if __name__=='__main__':unittest.main()
