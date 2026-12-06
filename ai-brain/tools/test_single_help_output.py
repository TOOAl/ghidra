#!/usr/bin/env python3
from copy import deepcopy
from pathlib import Path
import sys
import unittest
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from brain_engine.single_help_output import validate_output,to_fact_records,compare_outputs
from brain_engine.relation_interpretation_contract import diagnose_candidate


def fixture(state='denied'):
    text={'affirmed':'나래가 민수를 도왔다.','denied':'나래가 민수를 돕지 않았다.',
          'conditional':'나래가 민수를 도우면 문이 열린다.'}[state]
    def span(s):
        a=text.index(s);return {'start':a,'end':a+len(s),'quote':s}
    return text,{'helper':span('나래'),'recipient':span('민수'),'clause_state':state,'evidence':span(text)}


class SingleHelpOutputTests(unittest.TestCase):
    def test_denied_relation_retains_roles_and_bridges_as_negative(self):
        text,out=fixture();bridge=to_fact_records(text,out,record_id='h')
        result=diagnose_candidate({'source_id':'synthetic:test','text':text},bridge['records'],('help','나래','민수'),mode='unverified_candidate')
        self.assertEqual(result['judgment']['status'],'refuted')
        self.assertEqual(bridge['retained_interpretation']['helper']['quote'],'나래')
        self.assertFalse(result['semantic_validated'])

    def test_conditional_retains_roles_without_emitting_occurrence(self):
        text,out=fixture('conditional');bridge=to_fact_records(text,out,record_id='h')
        self.assertEqual(bridge['records'],[])
        self.assertTrue(bridge['validation']['complete'])
        result=diagnose_candidate({'source_id':'synthetic:test','text':text},bridge['records'],('help','나래','민수'),mode='unverified_candidate')
        self.assertEqual(result['judgment']['status'],'unknown')
        self.assertEqual(bridge['retained_interpretation'],out)

    def test_partial_roles_and_unresolved_are_not_false(self):
        text,out=fixture();out['recipient']=None
        bridge=to_fact_records(text,out,record_id='h')
        self.assertEqual(bridge['records'],[])
        self.assertEqual(bridge['retained_interpretation']['helper']['quote'],'나래')
        self.assertFalse(bridge['validation']['complete'])
        out['recipient']=deepcopy(fixture()[1]['recipient']);out['clause_state']='unresolved'
        self.assertEqual(to_fact_records(text,out,record_id='h')['records'],[])

    def test_component_scores_expose_polarity_error_hidden_by_roles(self):
        text,target=fixture();pred=deepcopy(target);pred['clause_state']='affirmed'
        score=compare_outputs(text,pred,target)
        self.assertTrue(score['components']['helper']['correct'])
        self.assertTrue(score['components']['recipient']['correct'])
        self.assertFalse(score['components']['clause_state']['correct'])
        self.assertTrue(score['joint_supervised']);self.assertFalse(score['joint_correct'])

    def test_swapped_roles_and_repeated_name_positions_not_string_only(self):
        text,target=fixture();pred=deepcopy(target)
        pred['helper'],pred['recipient']=pred['recipient'],pred['helper']
        self.assertFalse(compare_outputs(text,pred,target)['joint_correct'])
        text='나래가 민수를 도왔다. 나래가 쉬었다.'
        _,target=fixture('affirmed');pred=deepcopy(target)
        # Broad evidence is structurally legal, but exact target position still matters.
        pred['evidence']={'start':0,'end':len(text),'quote':text}
        a=text.rindex('나래');pred['helper']={'start':a,'end':a+2,'quote':'나래'}
        self.assertFalse(compare_outputs(text,pred,target)['components']['helper']['correct'])

    def test_missing_targets_not_rewarded_and_outputs_copied(self):
        text,out=fixture();out['helper']=None;out['clause_state']='unresolved'
        score=compare_outputs(text,out,out)
        self.assertFalse(score['joint_supervised']);self.assertFalse(score['joint_correct'])
        self.assertFalse(score['components']['helper']['supervised'])
        bridge=to_fact_records(text,out,record_id='h');bridge['retained_interpretation']['recipient']['quote']='changed'
        self.assertEqual(out['recipient']['quote'],'민수')

    def test_bad_schema_and_inconsistent_evidence_rejected(self):
        text,out=fixture()
        for mutation in ['state','extra','quote','missing_evidence']:
            bad=deepcopy(out)
            if mutation=='state':bad['clause_state']='false_world_fact'
            elif mutation=='extra':bad['expected']='refuted'
            elif mutation=='quote':bad['helper']['quote']='수아'
            else:bad['evidence']=None
            with self.assertRaises(ValueError):validate_output(text,bad)
        abstain={'helper':None,'recipient':None,'clause_state':'unresolved','evidence':None}
        self.assertFalse(validate_output(text,abstain)['complete'])


if __name__=='__main__':unittest.main()
