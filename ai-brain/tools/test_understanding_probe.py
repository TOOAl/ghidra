#!/usr/bin/env python3
"""Evaluation accounting tests, not tests that prove comprehension."""
import unittest
from unittest.mock import patch
from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).resolve().parent))
from run_understanding_probe import predict, evaluate


class ProbeTests(unittest.TestCase):
    def setUp(self):
        self.cases = [{'id':'a','text':'12:00부터 15:00 직전까지 내내 시간이 됩니다.','context':''},
                      {'id':'b','text':'정오~15시가 가능하다','context':'전체 구간 언제나 가능함'}]
        self.refs = {'a':{'scope':'throughout','review':'pending_user'}, 'b':{'scope':'throughout','review':'pending_user'}}

    def test_predictor_reads_no_reference_file(self):
        with patch.object(Path, 'read_text', side_effect=AssertionError('reference access forbidden')):
            result = predict(self.cases)
        self.assertEqual(['throughout','unknown'], [p['scope'] for p in result])

    def test_abstention_not_reported_as_answerable_success(self):
        report = evaluate(self.cases, predict(self.cases), self.refs)
        self.assertEqual(2,report['answerable_under_draft_reference'])
        self.assertEqual(1,report['resolved_answerable_cases'])
        self.assertEqual(1,report['abstentions'])
        self.assertIsNone(report['human_verified_accuracy'])

    def test_current_context_inability_exposed(self):
        result = predict([self.cases[1], {**self.cases[1], 'id':'c','context':'일부만 가능'}])
        self.assertTrue(all(not p['context_used'] for p in result))
        self.assertEqual(result[0]['scope'],result[1]['scope'])

    def test_reference_changes_do_not_change_prediction(self):
        before = predict(self.cases)
        self.refs['a']['scope']='some'
        self.assertEqual(before,predict(self.cases))
        self.assertEqual(0,evaluate(self.cases,before,self.refs)['scope_matches_draft'])

    def test_mismatched_or_duplicate_ids_rejected(self):
        result = predict(self.cases)
        with self.assertRaises(ValueError):
            evaluate(self.cases,result[::-1],self.refs)
        with self.assertRaises(ValueError):
            evaluate([self.cases[0]]*2,[result[0]]*2,self.refs)

    def test_purpose_planning_learning_not_claimed_evaluated(self):
        report = evaluate(self.cases,predict(self.cases),self.refs)
        for key in ('purpose_evaluated','planning_evaluated','learning_evaluated','ability_improvement_proven'):
            self.assertFalse(report[key])


if __name__=='__main__':
    unittest.main()
