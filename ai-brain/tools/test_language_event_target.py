#!/usr/bin/env python3
import unittest
from audit_language_event_target import audit
from brain_engine.language_event_target import predict_target


class TargetTests(unittest.TestCase):
    def test_frozen_comparison(self):
        r=audit()
        self.assertFalse(r['model_installed'])
        self.assertEqual((r['whole_utterance']['joint_correct'],r['whole_utterance']['unsupported_assertions']),(1,6))
        self.assertEqual((r['explicit_target']['joint_correct'],r['explicit_target']['unsupported_assertions']),(5,0))
        self.assertEqual(r['explicit_target']['answerable_but_held'],0)

    def test_malformed_event_fails_closed_without_model_call(self):
        class FailModel:
            def predict(self,*args):
                raise AssertionError('model should not run')
        case={'utterance':'내가 동생을 도왔다.','events':[{'event_id':'e1','span':'없는 문구','attribution':'direct','source':'case'}],
              'target_event_id':'e1','claims':[]}
        self.assertEqual(predict_target(FailModel(),case)['status'],'held')


if __name__=='__main__':unittest.main()
