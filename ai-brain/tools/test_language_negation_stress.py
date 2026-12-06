#!/usr/bin/env python3
import unittest
from audit_language_negation_stress import audit


class StressTests(unittest.TestCase):
    def test_frozen_adversarial_audit(self):
        report=audit()
        before=report['candidate'];after=report['post_audit_guard']
        self.assertEqual((before['unsupported_assertions'],after['unsupported_assertions']),(4,0))
        self.assertEqual((before['joint_correct'],after['joint_correct']),(3,3))
        self.assertFalse(report['model_installed'])
        rows={r['id']:r for r in after['rows']}
        for name in ('quote_inside','quotation_then','not_confirmed_event','conflict_scope'):
            self.assertEqual(rows[name]['status'],'held')
        self.assertEqual(rows['long_distance']['status'],'answered')


if __name__=='__main__':unittest.main()
