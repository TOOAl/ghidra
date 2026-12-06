#!/usr/bin/env python3
import json,unittest,copy
import numpy as np
from run_record_auxiliary import ROOT,make_auxiliary,draw,blend,text_key
from brain_engine.typed_evidence import evaluate,STATES


class AuxiliaryTests(unittest.TestCase):
    def test_auxiliary_labels_singletons_no_development_inputs_or_mutation(self):
        cases=json.loads((ROOT/'state/text_weight_pilot/record_pair_split01/cases.json').read_text());old=copy.deepcopy(cases)
        aux,a=make_auxiliary(cases['train'],cases['development']);self.assertEqual(old,cases);self.assertTrue(aux)
        self.assertFalse({text_key(r) for r in aux}&{text_key(r) for r in cases['development']})
        self.assertEqual({0,1,2},{r['label'] for r in aux})
        for r in aux:
            self.assertEqual(1,len(r['records']));self.assertEqual(r['label'],STATES.index(evaluate(r['records'],r['claim_fields'])['state']))
        self.assertEqual(len(aux),a['unique_auxiliary_rows'])

    def test_matching_input_filter_ignores_development_label(self):
        cases=json.loads((ROOT/'state/text_weight_pilot/record_pair_split01/cases.json').read_text());aux,_=make_auxiliary(cases['train'],[])
        excluded=copy.deepcopy(aux[0]);excluded['label']=999
        clean,account=make_auxiliary(cases['train'],[excluded]);self.assertNotIn(text_key(excluded),{text_key(r) for r in clean});self.assertGreater(account['blocked_literal_pairs'],0)

    def test_class_budget_reproducibility_and_loss_gradient_average(self):
        y=np.repeat(np.arange(4),5);a=draw(np.random.default_rng(7),y);b=draw(np.random.default_rng(7),y)
        np.testing.assert_array_equal(a,b);self.assertEqual([16]*4,[int((y[a]==c).sum()) for c in range(4)])
        g={'a':np.array([1.,3.])};h={'a':np.array([3.,5.])};np.testing.assert_array_equal(blend(g,h)['a'],[2.,4.]);np.testing.assert_array_equal(g['a'],[1.,3.])


if __name__=='__main__':unittest.main()
