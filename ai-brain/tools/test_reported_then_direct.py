#!/usr/bin/env python3
import unittest
from audit_reported_then_direct import audit


class ReportThenDirectTests(unittest.TestCase):
    def test_target_after_supported_report(self):
        r=audit()
        self.assertFalse(r['model_installed'])
        self.assertEqual((r['new_cases']['answered'],r['new_cases']['joint_correct'],
                          r['new_cases']['unsupported_assertions'],r['new_cases']['answerable_but_held']),
                         (3,3,0,1))
        rows={x['id']:x for x in r['new_cases']['rows']}
        for name in ('reported_then_self','reported_then_listener','simple'):
            self.assertEqual(rows[name]['status'],'answered')
        for name in ('target_report','quoted_followup','unmarked_followup','prefix_no_event'):
            self.assertEqual(rows[name]['status'],'held')
        self.assertEqual(r['prior_families']['prior_target']['guarded']['answered'],5)


if __name__=='__main__':unittest.main()
