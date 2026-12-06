#!/usr/bin/env python3
import unittest
from audit_language_clause_role_focus import audit
from brain_engine.language_event_target import predict_target


class ClauseRoleFocusTests(unittest.TestCase):
    def test_speech_subject_is_not_help_subject(self):
        baseline=audit(predict_target)
        guarded=audit()
        self.assertEqual((baseline['answered'],baseline['wrong_given_answered']),(6,4))
        self.assertEqual((guarded['answered'],guarded['wrong_given_answered'],guarded['answerable_but_held']),(2,0,6))
        by_id={r['id']:r for r in guarded['rows']}
        for name in ('single_self','single_listener'):
            self.assertEqual(by_id[name]['status'],'answered')
        for name in ('speech_self_other_help','speech_listener_other_help','fronted_time_speaker'):
            self.assertEqual(by_id[name]['status'],'held')
        self.assertTrue(all(row['world_event_assertion'] is False for row in guarded['rows']))


if __name__=='__main__':unittest.main()
