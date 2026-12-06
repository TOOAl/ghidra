#!/usr/bin/env python3
import unittest
import numpy as np
from analyze_compositional_student_lengths import summarize


class LengthTests(unittest.TestCase):
    def test_empty_is_not_zero_accuracy(self):
        x = np.zeros((1, 12), dtype=int)
        self.assertEqual({'count': 0}, summarize(x, x, []))

    def test_padding_errors_distinct_from_content_errors(self):
        gold = np.array([[0, 1] + [2] * 10])
        prediction = gold.copy()
        prediction[0, 2] = 0
        r = summarize(prediction, gold, [0])
        self.assertEqual(0, r['exact_count'])
        self.assertEqual(1, r['gold_content_exact_count'])
        self.assertEqual(1., r['gold_content_position_accuracy'])
        self.assertEqual(0, r['nonpad_length_equal_count'])

    def test_length_match_is_not_content_correctness(self):
        gold = np.array([[0, 1] + [2] * 10])
        prediction = np.array([[1, 0] + [2] * 10])
        r = summarize(prediction, gold, [0])
        self.assertEqual(1, r['nonpad_length_equal_count'])
        self.assertEqual(0, r['gold_content_exact_count'])


if __name__ == '__main__':
    unittest.main()
