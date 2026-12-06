#!/usr/bin/env python3
"""Accounting tests only; synthetic envelopes are not actual inference evidence."""
import sys
from pathlib import Path
import unittest
sys.path.insert(0,str(Path(__file__).resolve().parent))
from run_explanation_transfer import classify


class CollectionTests(unittest.TestCase):
    def test_fallback_not_model(self):
        self.assertEqual('fallback_not_model_inference',classify({'answer':'유창한 문장','engine':{'request_observation':{'status':'memory_fallback'}}}))

    def test_nonempty_endpoint_response_still_not_semantically_verified(self):
        self.assertEqual('model_endpoint_response_not_semantically_verified',classify({'engine':{'request_observation':{'status':'nonempty_response_received'}}}))

    def test_missing_metadata_does_not_count_as_model(self):
        self.assertEqual('other_or_guard_response_not_model_proven',classify({'answer':'확인 질문'}))


if __name__=='__main__':
    unittest.main()
