#!/usr/bin/env python3
import unittest
from run_language_event_focus_trial import audit,training_rows


class EventFocusTrialTests(unittest.TestCase):
    def test_exposed_third_party_failure_is_visible(self):
        r=audit()
        self.assertFalse(r['model_installed'])
        self.assertEqual(len(training_rows()),18)
        self.assertEqual((r['baseline']['answered'],r['baseline']['wrong_given_answered']),(3,1))
        self.assertEqual((r['candidate']['answered'],r['candidate']['wrong_given_answered'],
                          r['candidate']['answerable_but_held']),(2,0,5))
        by_id={x['id']:x for x in r['candidate']['rows']}
        for name in ('say_then_mentor','say_then_sibling','time_shift_third'):
            self.assertEqual(by_id[name]['status'],'held')
        self.assertEqual(by_id['target_speech']['status'],'held')


if __name__=='__main__':unittest.main()
