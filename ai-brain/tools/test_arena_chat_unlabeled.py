#!/usr/bin/env python3
import unittest
from audit_arena_chat_unlabeled import audit

class UnlabeledAuditTest(unittest.TestCase):
    def test_no_unlabeled_accuracy_or_unscoped_answers(self):
        r=audit()
        self.assertIsNone(r['independent_accuracy'])
        self.assertFalse(r['question_interpreted'])
        self.assertEqual({k:(s['count'],s['held']) for k,s in r['sets'].items()},
                         {'A':(10,10),'B':(10,10)})
        self.assertEqual(sum(s['reasons'].get('trigger_not_available',0)
                             for s in r['sets'].values()),9)
        self.assertEqual(sum(s['reasons'].get('zero_or_multiple_help_triggers',0)
                             for s in r['sets'].values()),11)

if __name__=='__main__':unittest.main()
