#!/usr/bin/env python3
import unittest
from run_language_attribution_learner import audit,training_rows
from brain_engine.language_attribution_learner import AttributionCueStudent
from audit_language_event_evidential_challenge import ROOT
import json


class AttributionLearnerTests(unittest.TestCase):
    def test_failed_comparison_is_visible(self):
        r=audit()
        self.assertFalse(r['model_installed'])
        self.assertEqual((r['result']['answered'],r['result']['answerable_but_held']),(0,2))
        self.assertEqual(r['report_scores']['quote_without_marks'],r['report_scores']['direct_control'])

    def test_identical_target_is_information_deficit(self):
        student=AttributionCueStudent();student.fit(training_rows())
        cases={c['id']:c for c in json.loads((ROOT/'evaluation/language_event_evidential_challenge_v1.json').read_text())['cases']}
        quoted=cases['quote_without_marks']['events'][0]['span']
        direct=cases['direct_control']['events'][0]['span']
        self.assertEqual(quoted,direct)
        self.assertNotEqual(cases['quote_without_marks']['utterance'],cases['direct_control']['utterance'])
        self.assertEqual(student.report_score(quoted),student.report_score(direct))
        self.assertEqual(len(training_rows()),16)


if __name__=='__main__':unittest.main()
