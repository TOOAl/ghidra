#!/usr/bin/env python3
import unittest
from audit_cross_language_frame_grounding import audit
from brain_engine.cross_language_frame_grounding import grounded_comparison


class GroundingTests(unittest.TestCase):
    def test_frozen_case_comparison(self):
        base=audit();fixed=audit(grounded_comparison)
        self.assertEqual((base['accepted'],base['unsupported_accepts']),(5,4))
        self.assertEqual((fixed['accepted'],fixed['unsupported_accepts'],fixed['answerable_held']),(1,0,0))

    def test_unsupported_or_bad_frame_is_not_assumed_equivalent(self):
        self.assertEqual(grounded_comparison({})['decision'],'held')
        self.assertEqual(grounded_comparison({'korean':'가격과 수량을 곱해 총액을 구해 주세요.\n다른 지시',
                                              'english':'Please return the product of price and quantity.'})['decision'],'held')


if __name__=='__main__':unittest.main()
