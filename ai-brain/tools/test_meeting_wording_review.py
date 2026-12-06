#!/usr/bin/env python3
import copy
import json
from pathlib import Path
import sys
import unittest
sys.path.insert(0,str(Path(__file__).resolve().parent))
from review_meeting_wording import audit, ROOT


class WordingTests(unittest.TestCase):
    def setUp(self):
        self.cases=json.loads((ROOT/'evaluation/meeting_wording_review_inputs.json').read_text(encoding='utf-8'))

    def test_duration_only_control(self):
        self.assertEqual(self.cases[0]['text'].replace('반 시간','30분'),self.cases[1]['text'])

    def test_approximation_not_identical_duration(self):
        self.assertEqual(self.cases[1]['text'].replace('30분','30분 정도'),self.cases[2]['text'])
        self.assertEqual('duration_precision',self.cases[2]['pair'])

    def test_parser_failures_not_understanding_success(self):
        rows=audit(self.cases)['cases']
        self.assertTrue(all(row['observation']=='unresolved_not_understanding_success' for row in rows[:3]))
        self.assertEqual('parsed_in_supported_grammar',rows[3]['observation'])

    def test_no_claimed_naturalness_or_semantic_accuracy(self):
        report=audit(self.cases)
        self.assertIsNone(report['naturalness_accuracy'])
        self.assertIsNone(report['semantic_accuracy'])
        self.assertEqual(0,report['real_user_utterance_count'])
        self.assertEqual(0,report['naturalness_approved_count'])

    def test_review_not_promoted_to_approval(self):
        self.cases[1]['naturalness_review']='approved'
        with self.assertRaises(ValueError):
            audit(self.cases)

    def test_categories_not_sent_to_predictor(self):
        before=audit(self.cases)
        self.cases[1]['notes']='different draft interpretation'
        after=audit(self.cases)
        self.assertEqual(before['cases'][1]['prediction'],after['cases'][1]['prediction'])

    def test_no_mutation_or_duplicate_ids(self):
        original=copy.deepcopy(self.cases)
        audit(self.cases)
        self.assertEqual(original,self.cases)
        with self.assertRaises(ValueError):
            audit([self.cases[0],self.cases[0]])


if __name__=='__main__':
    unittest.main()
