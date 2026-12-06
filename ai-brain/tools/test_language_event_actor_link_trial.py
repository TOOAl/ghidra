#!/usr/bin/env python3
import unittest
from run_language_event_actor_link_trial import audit as development
from audit_language_event_actor_nested import audit as nested


class EventActorLinkTests(unittest.TestCase):
    def test_given_trigger_success_does_not_hide_nested_errors(self):
        dev=development()
        self.assertFalse(dev['model_installed'])
        self.assertEqual((dev['given_trigger_correct'],dev['nearest_correct'],dev['end_to_end_correct']),(10,10,7))
        stress=nested()
        self.assertFalse(stress['model_installed'])
        self.assertEqual((stress['correct'],stress['wrong_answered']),(1,3))
        self.assertTrue(all(x['actual_person'] is None for x in stress['rows']))


if __name__=='__main__':unittest.main()
