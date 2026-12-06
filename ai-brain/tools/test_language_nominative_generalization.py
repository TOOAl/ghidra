#!/usr/bin/env python3
import unittest
from run_language_nominative_generalization import audit as development
from audit_language_nominative_stress import audit as stress


class NominativeFeatureTests(unittest.TestCase):
    def test_dev_gain_and_new_unsupported_assertions_both_reported(self):
        d=development()
        self.assertFalse(d['model_installed'])
        self.assertEqual((d['word_ngram']['answered'],d['nominative_feature']['answered']),(0,7))
        self.assertEqual(d['nominative_feature']['wrong_given_answered'],0)
        s=stress()
        self.assertEqual((s['answered'],s['wrong_given_answered'],s['unsupported_assertions']),(6,4,4))
        self.assertEqual(s['world_event_assertions'],0)
        self.assertFalse(s['rows'][0]['joint_correct'])


if __name__=='__main__':unittest.main()
