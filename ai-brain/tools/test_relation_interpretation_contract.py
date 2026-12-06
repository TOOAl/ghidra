#!/usr/bin/env python3
from copy import deepcopy
from pathlib import Path
import sys
import unittest
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from brain_engine.relation_interpretation_contract import diagnose_candidate


def fixture(text='나래가 민수를 돕지 않았다.'):
    def span(quote):
        a=text.index(quote);return {'start':a,'end':a+len(quote),'quote':quote}
    document={'source_id':'synthetic:contract-test','text':text}
    record={'id':'r1','kind':'asserted_negative','evidence':span(text),
            'relation':{'predicate':'help','arguments':{'helper':span('나래'),'recipient':span('민수')}}}
    return document,[record]


class RelationContractTests(unittest.TestCase):
    def run_candidate(self,d,records,query=('help','나래','민수')):
        return diagnose_candidate(d,records,query,mode='unverified_candidate')

    def test_negative_roles_remain_present_but_occurrence_refuted(self):
        d,records=fixture();original=deepcopy(records)
        result=self.run_candidate(d,records)
        self.assertEqual(result['judgment']['status'],'refuted')
        self.assertEqual(result['judgment']['negative_witness'],['r1'])
        self.assertEqual(result['evidence_links']['r1']['evidence']['quote'],d['text'])
        self.assertEqual(records,original)
        self.assertFalse(result['semantic_validated']);self.assertFalse(result['training_authorized'])

    def test_swapped_roles_pass_structure_but_break_answer(self):
        d,records=fixture();args=records[0]['relation']['arguments']
        args['helper'],args['recipient']=args['recipient'],args['helper']
        result=self.run_candidate(d,records)
        self.assertTrue(result['structural_validation_passed'])
        self.assertEqual(result['judgment']['status'],'unknown')
        self.assertEqual(self.run_candidate(d,records,('help','민수','나래'))['judgment']['status'],'refuted')
        self.assertFalse(result['semantic_validated'])

    def test_missed_negation_passes_structure_but_reverses_judgment(self):
        d,records=fixture();records[0]['kind']='asserted_positive'
        result=self.run_candidate(d,records)
        self.assertTrue(result['structural_validation_passed'])
        self.assertEqual(result['judgment']['status'],'supported')
        self.assertFalse(result['semantic_validated'])

    def test_bad_quote_boolean_offset_and_outside_argument_rejected(self):
        for mode in ['quote','bool','outside']:
            d,records=fixture()
            if mode=='quote':records[0]['relation']['arguments']['helper']['quote']='수아'
            elif mode=='bool':records[0]['evidence']['start']=False
            else:records[0]['evidence']={'start':0,'end':2,'quote':'나래'}
            with self.assertRaises(ValueError):self.run_candidate(d,records)

    def test_metadata_unknown_scope_and_duplicate_ids_rejected(self):
        for mode in ['extra','kind','duplicate','role']:
            d,records=fixture()
            if mode=='extra':records[0]['expected']='refuted'
            elif mode=='kind':records[0]['kind']='maybe'
            elif mode=='duplicate':records.append(deepcopy(records[0]))
            else:records[0]['relation']['arguments']['agent']=records[0]['relation']['arguments'].pop('helper')
            with self.assertRaises(ValueError):self.run_candidate(d,records)

    def test_conditional_and_consequent_do_not_support_antecedent(self):
        text='나래가 민수를 도우면 문이 열린다. 문이 열렸다.'
        d,records=fixture(text)
        rule=records[0];relation=rule.pop('relation');rule['kind']='conditional'
        rule['premise']=relation
        a=text.index('문');obj={'start':a,'end':a+1,'quote':'문'}
        rule['conclusion']={'predicate':'open','arguments':{'object':obj}}
        end=text.index('.')+1
        rule['evidence']={'start':0,'end':end,'quote':text[:end]}
        a=text.rindex('문');last={'start':a,'end':a+1,'quote':'문'}
        records.append({'id':'door','kind':'asserted_positive',
                        'evidence':{'start':a,'end':len(text),'quote':text[a:]},
                        'relation':{'predicate':'open','arguments':{'object':last}}})
        result=self.run_candidate(d,records)
        self.assertEqual(result['judgment']['status'],'unknown')
        self.assertEqual(self.run_candidate(d,records,('open','문'))['judgment']['status'],'supported')

    def test_provenance_modes_never_certify_and_outputs_are_copies(self):
        d,records=fixture()
        for mode in ['oracle_annotation','unverified_candidate']:
            result=diagnose_candidate(d,records,('help','나래','민수'),mode=mode)
            self.assertFalse(result['semantic_validated'])
            self.assertFalse(result['judgment']['world_truth_verified'])
            self.assertEqual(result['candidate_provenance'],mode)
            result['evidence_links']['r1']['evidence']['quote']='changed'
            self.assertEqual(records[0]['evidence']['quote'],d['text'])
        with self.assertRaises(ValueError):diagnose_candidate(d,records,('help','나래','민수'),mode='raw_text')


if __name__=='__main__':unittest.main()
