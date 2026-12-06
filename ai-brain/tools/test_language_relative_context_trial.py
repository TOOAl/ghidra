#!/usr/bin/env python3
import unittest
from run_language_relative_context_trial import RelativeContextClassifier,audit


class RelativeContextTests(unittest.TestCase):
    def test_relative_features_not_claimed_as_solution(self):
        r=audit()
        self.assertFalse(r['model_installed'])
        for name in ('whole_utterance','relative_target'):
            self.assertEqual(r[name]['metrics']['answered'],0)
            self.assertEqual(r[name]['metrics']['answerable_but_held'],2)
        self.assertNotEqual(r['relative_target']['scores']['quote_without_marks'],
                            r['relative_target']['scores']['direct_control'])

    def test_ambiguous_span_fails_closed(self):
        model=RelativeContextClassifier()
        with self.assertRaises(ValueError):model.vector('hello hello','hello')


if __name__=='__main__':unittest.main()
