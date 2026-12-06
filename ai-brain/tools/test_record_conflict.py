#!/usr/bin/env python3
import unittest,json
import numpy as np
from run_record_conflict import probes,sample,ROOT,hard_pool,encode,RecordSetLearner


class ConflictTests(unittest.TestCase):
    def test_probe_relations_and_no_source_mutation(self):
        rows=json.loads((ROOT/'state/text_weight_pilot/multi_evidence01/cases.json').read_text())['audit']
        original=json.dumps(rows,ensure_ascii=False);p=probes(rows)
        self.assertEqual(original,json.dumps(rows,ensure_ascii=False));self.assertEqual(504,len(p))
        for row in p:
            if row['condition']=='one_role_conflict':
                a,b=row['records'];role=row['claim_fields']['role']
                self.assertEqual([role],[k for k in a['fields'] if a['fields'][k]!=b['fields'][k]])
            else: self.assertEqual('나',row['claim_fields']['event'])

    def test_sampling_budget_and_reproducibility(self):
        ny=np.repeat(np.arange(4),8);oy=np.repeat(np.arange(3),8);hard=np.array([24,25])
        for pool in [None,hard]:
            a=sample(np.random.default_rng(7),ny,oy,pool);b=sample(np.random.default_rng(7),ny,oy,pool)
            np.testing.assert_array_equal(a,b);self.assertEqual(24,int((a>=len(ny)).sum()))
            y=np.concatenate([ny,oy])[a];self.assertEqual([16]*4,[int((y==c).sum()) for c in range(4)])
            if pool is not None: self.assertTrue(np.isin(a[-8:],hard).all())

    def test_hard_pool_uses_only_train_conflicts_and_parent_loss(self):
        rows=json.loads((ROOT/'state/text_weight_pilot/multi_evidence01/cases.json').read_text())['train']
        m=RecordSetLearner.load(ROOT/'state/text_weight_pilot/record_set01/7_record_minmax.npz');x,y=encode(m,rows)
        ids=hard_pool(m,rows,x);all_ids=np.flatnonzero(y==3)
        loss=-np.log(np.maximum(m.forward(tuple(v[all_ids] for v in x))[2][:,3],1e-300))
        expected=all_ids[np.argsort(-loss,kind='stable')[:len(all_ids)//4]]
        np.testing.assert_array_equal(ids,expected);self.assertTrue((y[ids]==3).all())


if __name__=='__main__': unittest.main()
