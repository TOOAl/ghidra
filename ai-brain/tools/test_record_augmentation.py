#!/usr/bin/env python3
import unittest,json
import numpy as np
from run_record_augmentation import ROOT,transform,variant_indices


class AugmentationTests(unittest.TestCase):
    def rows(self):
        return json.loads((ROOT/'state/text_weight_pilot/multi_evidence01/cases.json').read_text())['train']

    def test_event_involution_all_classes_and_no_mutation(self):
        rows=self.rows();original=json.dumps(rows,ensure_ascii=False)
        for r in rows:
            s=transform(r,True);t=transform(s,True)
            self.assertEqual(r['premise'],t['premise']);self.assertEqual(r['claim'],t['claim'])
            self.assertEqual(r['label'],s['label'])
        self.assertEqual(original,json.dumps(rows,ensure_ascii=False))

    def test_near_claimed_role_only_and_commutation(self):
        for r in self.rows():
            if r['label']!=3: continue
            s=transform(r,near=True);a,b=s['records'];role=s['claim_fields']['role']
            self.assertEqual([role],[k for k in a['fields'] if a['fields'][k]!=b['fields'][k]])
            self.assertEqual(transform(transform(r,True),near=True),transform(r,True,True))
        with self.assertRaises(ValueError): transform(self.rows()[0],near=True)

    def test_variant_choice_budget_and_legacy_unchanged(self):
        labels=np.array([0,1,2,3,0,1,2]);ids=np.arange(7);coins=np.ones((7,2),dtype=bool)
        chosen=variant_indices(ids,4,labels,coins,True,True,7)
        np.testing.assert_array_equal(chosen,[7,8,9,24,4,5,6])
        np.testing.assert_array_equal(np.tile(labels,4)[chosen],labels)
        np.testing.assert_array_equal(variant_indices(ids,4,labels,coins,False,False,7),ids)


if __name__=='__main__': unittest.main()
