#!/usr/bin/env python3
import unittest
from audit_role_sensitivity import compare,swap_values,collisions


class SensitivityTests(unittest.TestCase):
    def test_constant_predictor_agrees_but_does_not_preserve_correctness(self):
        row=compare([0,0],[0,0],[0,1])
        self.assertEqual(1,row['prediction_agreement_fraction'])
        self.assertEqual(.5,row['both_correct'])
        flipped=compare([0,0],[0,0],[0,1],True)
        self.assertEqual(0,flipped['both_correct'])

    def test_correct_predictions_change_when_meaning_flips(self):
        row=compare([1,0],[0,1],[1,0],True)
        self.assertEqual(1,row['both_correct'])
        self.assertEqual(1,row['prediction_changed_fraction'])

    def test_swap_changes_identity_not_listing_order_and_flips_label(self):
        rows=[{'record_group':'가람->나래','premise':'발신자: 가람; 수신자: 나래.','claim':'발신자: 가람.','label':1}]
        changed=swap_values(rows)
        self.assertEqual('발신자: 나래; 수신자: 가람.',changed[0]['premise'])
        self.assertEqual(rows[0]['claim'],changed[0]['claim'])
        self.assertEqual(0,changed[0]['label'])
        self.assertEqual(1,rows[0]['label'])

    def test_whitespace_deletion_is_not_injective(self):
        for row in collisions():
            self.assertFalse(row['same_original'])
            self.assertTrue(row['same_after_whitespace_deletion'])


if __name__=='__main__': unittest.main()
