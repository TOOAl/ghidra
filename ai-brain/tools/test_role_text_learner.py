#!/usr/bin/env python3
import os
os.environ.setdefault('OPENBLAS_NUM_THREADS','1')
from pathlib import Path
import json
import tempfile
import unittest
import numpy as np
from run_role_text_pilot import make_data,ROOT,RoleTextLearner


class RoleTests(unittest.TestCase):
    def setUp(self):
        self.pairs=[('ab:cd','ab'),('cd:ab','ab'),('ab:cd','cd'),('cd:ab','cd')]
        self.y=np.array([1,0,0,1])
        self.vocab=['<UNK>']+sorted(set(''.join(a+b for a,b in self.pairs)))

    def test_bag_cannot_distinguish_role_reversal(self):
        bag=RoleTextLearner(self.vocab,bins=1)
        x=bag.encode(self.pairs)
        np.testing.assert_array_equal(x[0],x[1])
        pos=RoleTextLearner(self.vocab,bins=4)
        self.assertFalse(np.array_equal(*pos.encode(self.pairs[:2])))

    def test_parameter_gradients(self):
        model=RoleTextLearner(self.vocab,bins=2,embedding=2,hidden=3)
        x=model.encode(self.pairs);_,g=model.gradients(x,self.y)
        for key,param in model.params.items():
            idx=(2,0) if key=='embedding' else tuple(0 for _ in param.shape)
            old=param[idx];eps=1e-5
            param[idx]=old+eps;plus=model.gradients(x,self.y)[0]
            param[idx]=old-eps;minus=model.gradients(x,self.y)[0]
            param[idx]=old
            self.assertAlmostEqual((plus-minus)/(2*eps),g[key][idx],places=7)

    def test_splits_keep_all_claims_and_reverse_records_together(self):
        p=json.loads((ROOT/'evaluation/role_text_protocol.json').read_text())
        data=make_data(p)
        records=[{frozenset(r['record_group'].split('->')) for r in rows} for rows in data.values()]
        self.assertFalse(records[0]&records[1])
        for rows in data.values():
            self.assertEqual(len(rows)//2,sum(r['label'] for r in rows))
            self.assertEqual({0,1},{r['label'] for r in rows})

    def test_save_load_exact_and_no_encoding_mutation(self):
        model=RoleTextLearner(self.vocab,bins=2,embedding=2,hidden=3)
        x=model.encode(self.pairs);model.train(x,self.y,steps=5)
        with tempfile.TemporaryDirectory() as tmp:
            path=Path(tmp)/'c.npz';model.save(path);other=RoleTextLearner.load(path)
        np.testing.assert_array_equal(model.forward(x)[2],other.forward(x)[2])
        self.assertEqual(5,other.updates)
        model.train(x,self.y,steps=2);other.train(x,self.y,steps=2)
        for key in model.params: np.testing.assert_array_equal(model.params[key],other.params[key])


if __name__=='__main__': unittest.main()
