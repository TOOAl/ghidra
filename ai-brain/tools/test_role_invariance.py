#!/usr/bin/env python3
import unittest
from run_role_invariance import variant,new_name_cases,validate_pairs


class InvarianceTests(unittest.TestCase):
    def setUp(self):
        self.rows=new_name_cases(['甲','乙'])

    def test_training_variants_preserve_labels_and_groups(self):
        for kind in ['canonical','reverse','spaced','reverse_spaced','compact']:
            transformed=variant(self.rows,kind)
            validate_pairs(transformed)
            self.assertEqual([r['label'] for r in self.rows],[r['label'] for r in transformed])
            self.assertEqual([r['record_group'] for r in self.rows],[r['record_group'] for r in transformed])
        self.assertEqual('수신자: 乙; 발신자: 甲.',variant(self.rows,'reverse')[0]['premise'])

    def test_compaction_changes_only_spaces_and_does_not_mutate(self):
        for a,b in zip(self.rows,variant(self.rows,'compact')):
            self.assertEqual(a['premise'].replace(' ',''),b['premise'])
            self.assertIn(' ',a['premise'])
        with self.assertRaises(ValueError): variant(self.rows,'unknown')

    def test_new_name_case_count_and_balance(self):
        rows=new_name_cases(['甲','乙','丙'])
        self.assertEqual(3*2*4,len(rows))
        self.assertEqual(len(rows)//2,sum(r['label'] for r in rows))
        self.assertEqual(len(rows),len({(r['premise'],r['claim']) for r in rows}))
        with self.assertRaises(ValueError): new_name_cases(['甲','甲'])


if __name__=='__main__': unittest.main()
