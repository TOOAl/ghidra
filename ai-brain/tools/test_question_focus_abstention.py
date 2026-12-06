#!/usr/bin/env python3
import unittest
import numpy as np
from run_question_focus_abstention import variants, arrays, NULL, QuestionFocusLearner


class AbstentionTests(unittest.TestCase):
    def test_paired_variants_candidate_count_and_only_target_replaced(self):
        docs, rows=variants()
        self.assertEqual(192,len(rows))
        for a,b in zip(rows[::2],rows[1::2]):
            self.assertFalse(a['missing']);self.assertTrue(b['missing'])
            self.assertEqual(a['question'],b['question'])
            self.assertEqual(a['document'],b['document'])
            self.assertEqual(5,len(a['sentences']));self.assertEqual(5,len(b['sentences']))
            self.assertEqual([a['target']],[i for i,(x,y) in enumerate(zip(a['sentences'],b['sentences'])) if x!=y])
            self.assertEqual(5,b['target'])
            self.assertEqual(NULL,a['null_candidate'])

    def test_question_wording_only_intervention(self):
        _,rows=variants()
        sf,qf,tqf,y=arrays(rows)
        self.assertEqual((192,6,128),sf.shape)
        np.testing.assert_array_equal(qf[:128],tqf[:128])
        self.assertFalse(np.array_equal(qf[128:],tqf[128:]))
        self.assertEqual(32,sum(r['split']=='development' and r['missing'] for r in rows))

    def test_six_candidate_gradients_with_null_target(self):
        _,rows=variants();sf,qf,_,y=arrays(rows)
        model=QuestionFocusLearner(7)
        sf,qf,y=sf[:4],qf[:4],y[:4]
        _,g=model.loss_grad(sf,qf,y)
        for key,value in model.params.items():
            index=(0,)*value.ndim;old=value[index]
            value[index]=old+1e-5;plus=model.loss_grad(sf,qf,y)[0]
            value[index]=old-1e-5;minus=model.loss_grad(sf,qf,y)[0]
            value[index]=old
            self.assertAlmostEqual(g[key][index],(plus-minus)/2e-5,places=7)


if __name__=='__main__':unittest.main()
