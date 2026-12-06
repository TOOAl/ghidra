#!/usr/bin/env python3
import unittest
from run_language_event_trigger_trial import audit,training_rows
from brain_engine.language_event_trigger_student import EventTriggerStudent


class EventTriggerTests(unittest.TestCase):
    def test_authored_development_and_new_verb_failure(self):
        r=audit()
        self.assertFalse(r['model_installed'])
        self.assertEqual((r['training_rows'],r['total'],r['exact']),(18,8,7))
        self.assertEqual((r['extra_triggers'],r['missing_triggers']),(0,1))
        by_id={x['id']:x for x in r['rows']}
        self.assertEqual(by_id['new_help_verb']['predicted_help'],[])
        self.assertTrue(all(x['actual_help_occurred'] is None for x in r['rows']))

    def test_untrained_or_oversized_not_accepted(self):
        m=EventTriggerStudent()
        self.assertEqual(m.predict('내가 도왔다.')['status'],'held')
        m.fit(training_rows())
        self.assertEqual(m.predict('가'*300)['status'],'held')


if __name__=='__main__':unittest.main()
