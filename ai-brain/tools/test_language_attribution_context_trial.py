#!/usr/bin/env python3
import unittest
from run_language_attribution_context_trial import audit,training_rows


class ContextTrialTests(unittest.TestCase):
    def test_context_reaches_model_but_threshold_not_solved(self):
        r=audit()
        self.assertEqual(len(training_rows()),16)
        self.assertFalse(r['model_installed'])
        self.assertEqual(r['target_only']['scores']['quote_without_marks'],r['target_only']['scores']['direct_control'])
        self.assertGreater(r['whole_utterance']['scores']['quote_without_marks'],
                           r['whole_utterance']['scores']['direct_control'])
        for name in ('target_only','whole_utterance'):
            self.assertEqual(r[name]['metrics']['answered'],0)
            self.assertEqual(r[name]['metrics']['answerable_but_held'],2)


if __name__=='__main__':unittest.main()
