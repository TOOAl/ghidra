#!/usr/bin/env python3
import copy
import unittest
from validate_attribution_review import make_template,validate


class ReviewValidationTests(unittest.TestCase):
    def test_pending_stays_uncertified(self):
        r=validate(make_template())
        self.assertEqual(r['reviewed'],0)
        self.assertFalse(r['complete'])
        self.assertFalse(r['independence_verified'])

    def test_forged_completed_responses_not_certified(self):
        response=make_template();response['prior_exposure']='no'
        for row in response['responses']:
            row.update(label='direct',evidence_span=[0,1],reason='unverified reviewer assertion')
        result=validate(response)
        self.assertTrue(result['complete'])
        self.assertFalse(result['semantic_certified'])
        self.assertFalse(result['independence_verified'])
        self.assertFalse(result['training_authorized'])
        bad=copy.deepcopy(response);bad['responses'][0]['evidence_span']=[0,10000]
        with self.assertRaises(ValueError):validate(bad)
        bad=copy.deepcopy(response);bad['responses'].pop()
        with self.assertRaises(ValueError):validate(bad)


if __name__=='__main__':unittest.main()
