#!/usr/bin/env python3
import unittest
from audit_language_event_attribution import audit
from brain_engine.language_event_target import predict_target


class AttributionTests(unittest.TestCase):
    def test_frozen_authored_suite(self):
        report=audit()
        self.assertEqual((report['answered'],report['joint_correct'],report['unsupported_assertions']),(3,3,0))
        self.assertEqual(report['answerable_but_held'],0)
        rows={r['id']:r for r in report['rows']}
        for name in ('mislabeled_said','mislabeled_claimed','unseen_report'):
            self.assertEqual(rows[name]['status'],'held')
        self.assertEqual(rows['report_and_direct']['status'],'answered')

    def test_quoted_span_mislabeled_direct_is_held(self):
        class FailModel:
            def predict(self,*args):
                raise AssertionError('quoted target must not reach model')
        span='내가 아니라 네가 동생을 도왔다.'
        case={'utterance':"그는 '"+span+"'라고 말했다.",
              'events':[{'event_id':'x','span':span,'attribution':'direct','source':'unverified'}],
              'target_event_id':'x','claims':[]}
        self.assertEqual(predict_target(FailModel(),case)['status'],'held')

    def test_bad_direct_label_does_not_reach_model(self):
        class FailModel:
            def predict(self,*args):
                raise AssertionError('must abstain before inference')
        span='내가 아니라 네가 도왔다고'
        c={'utterance':span+' 소문이 돌았다.','events':[{'event_id':'x','span':span,'attribution':'direct','source':'unverified'}],
           'target_event_id':'x','claims':[]}
        self.assertEqual(predict_target(FailModel(),c)['reason'],'surface_report_conflicts_with_direct_label')


if __name__=='__main__':unittest.main()
