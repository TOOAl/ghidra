#!/usr/bin/env python3
import unittest
from stress_role_pair_learning import transform_rows


class StressTests(unittest.TestCase):
    def setUp(self):
        self.rows=[{'record_group':'가람->나래','premise':'발신자: 가람; 수신자: 나래.','claim':'발신자: 가람.','label':1}]

    def test_reversal_retains_role_identity_and_label(self):
        changed=transform_rows(self.rows,'reverse_record_field_order')
        self.assertEqual('수신자: 나래; 발신자: 가람.',changed[0]['premise'])
        self.assertEqual(self.rows[0]['claim'],changed[0]['claim'])
        self.assertEqual(1,changed[0]['label'])
        self.assertEqual('발신자: 가람; 수신자: 나래.',self.rows[0]['premise'])

    def test_spaces_only_and_unknown_transform_rejected(self):
        changed=transform_rows(self.rows,'extra_spaces_in_record_and_claim')
        for field in ['premise','claim']:
            self.assertEqual(self.rows[0][field].replace(' ',''),changed[0][field].replace(' ',''))
        with self.assertRaises(ValueError): transform_rows(self.rows,'unknown')


if __name__=='__main__': unittest.main()
