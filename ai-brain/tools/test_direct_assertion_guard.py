#!/usr/bin/env python3
import unittest
from audit_direct_assertion_guard import audit
from brain_engine.direct_assertion_guard import predict_direct_clause


class DirectAssertionGuardTests(unittest.TestCase):
    def test_authored_comparison_reports_coverage_cost(self):
        r=audit()
        self.assertFalse(r['model_installed'])
        expected={'prior_report':(2,0,0),'prior_target':(5,0,0),'new_author':(3,0,0)}
        for family,(answered,unsafe,held) in expected.items():
            arm=r['results'][family]['guarded']
            self.assertEqual((arm['answered'],arm['unsupported_assertions'],arm['answerable_but_held']),
                             (answered,unsafe,held))
        self.assertEqual(r['results']['prior_report']['existing']['unsupported_assertions'],8)
        self.assertEqual(r['results']['new_author']['existing']['unsupported_assertions'],5)

    def test_unlinked_or_reported_context_never_calls_model(self):
        class FailModel:
            def predict(self,*args):raise AssertionError('not safe to infer')
        span='내가 아니라 네가 동생을 도왔다.'
        c={'utterance':'그가 말했다. '+span,
           'events':[{'event_id':'x','span':span,'attribution':'direct','source':'unverified'}],
           'target_event_id':'x','claims':[]}
        self.assertEqual(predict_direct_clause(FailModel(),c)['status'],'held')


if __name__=='__main__':unittest.main()
