#!/usr/bin/env python3
import unittest
from illustrate_zero_error_uncertainty import zero_error_upper_limit,minimum_zero_error_answers


class UncertaintyTests(unittest.TestCase):
    def test_illustrative_binomial_bound_not_a_guarantee(self):
        self.assertAlmostEqual(zero_error_upper_limit(7),.3481636551,places=8)
        self.assertEqual(minimum_zero_error_answers(.01),299)
        self.assertLess(zero_error_upper_limit(299),.01)
        self.assertGreater(zero_error_upper_limit(298),.01)

    def test_invalid_inputs_rejected(self):
        for x in (0,True,-1,7.0):
            with self.assertRaises(ValueError):zero_error_upper_limit(x)
        with self.assertRaises(ValueError):minimum_zero_error_answers(0)


if __name__=='__main__':unittest.main()
