#!/usr/bin/env python3
"""Make current unsafe behavior visible until attribution is actually repaired."""
import unittest
from audit_language_event_evidential_challenge import audit


class EvidentialChallengeTests(unittest.TestCase):
    def test_known_failures_are_recorded_not_silently_promoted(self):
        result=audit()
        self.assertEqual(result['total'],10)
        self.assertEqual(result['world_event_assertions'],0)
        self.assertEqual(result['unsupported_assertions'],8)
        self.assertEqual(result['joint_correct'],2)


if __name__=='__main__':unittest.main()
