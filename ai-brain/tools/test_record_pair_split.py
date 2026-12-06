#!/usr/bin/env python3
import json,unittest
import numpy as np
from run_record_pair_split import ROOT,split_cases,text_key,fresh,RecordSetLearner,encode,set_keys,breakdown


class PairSplitTests(unittest.TestCase):
    def cases(self):
        s=json.loads((ROOT/'state/text_weight_pilot/roles01/corpus.json').read_text())
        return split_cases(s['train']+s['audit'])

    def test_groups_and_representation_disjoint(self):
        cases,a=self.cases();self.assertFalse(set(a['pair_groups']['train'])&set(a['pair_groups']['development']))
        self.assertFalse({text_key(r) for r in cases['train']}&{text_key(r) for r in cases['development']})
        vocab=['<UNK>']+sorted({c for r in cases['train'] for f in ['premise','claim'] for c in r[f]})
        m=RecordSetLearner(fresh(vocab,7));keys={k:set(set_keys(encode(m,v)[0])) for k,v in cases.items()}
        self.assertFalse(keys['train']&keys['development'])
        for rows in cases.values(): self.assertEqual({0,1,2,3},{r['label'] for r in rows})

    def test_scratch_reproducibility_without_checkpoint(self):
        vocab=['<UNK>','a','b'];a=fresh(vocab,7);b=fresh(vocab,7)
        for k in a.params: np.testing.assert_array_equal(a.params[k],b.params[k])
        self.assertEqual(0,a.updates)

    def test_breakdown_counts_cover_each_dimension(self):
        cases,_=self.cases();rows=cases['development'];d=breakdown(rows,{'predictions':[r['label'] for r in rows]})
        for buckets in d.values():
            self.assertEqual(len(rows),sum(v['count'] for v in buckets.values()))
            self.assertTrue(all(v['accuracy']==1 for v in buckets.values()))


if __name__=='__main__': unittest.main()
