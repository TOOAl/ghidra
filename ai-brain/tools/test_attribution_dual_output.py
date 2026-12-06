#!/usr/bin/env python3
import unittest
from audit_language_event_evidential_challenge import ROOT
from reproduce_language_source import reproduce_source
from run_language_negation_scope_trial import rows
from brain_engine.language_negation_scope_trial import RightNeighborEvidenceStudent
from brain_engine.attribution_dual_output import evaluate_dual_attribution


def scenario(speaker='하린',attribution='direct',conflict=False):
    text='내가 선배를 도왔다.'
    claims=[{'variable':k,'value':v,'source':'unverified_log'} for k,v in (
        ('speaker',speaker),('listener','준호'),('utterance_attribution',attribution))]
    if conflict:claims.append({'variable':'speaker','value':'서아','source':'other_log'})
    return {'utterance':text,'target_event_id':'e1','events':[
        {'event_id':'e1','span':text,'attribution':'direct','source':'unverified_log'}],
        'claims':claims}


class DualOutputTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.model=RightNeighborEvidenceStudent(reproduce_source(ROOT),True)
        cls.model.fit(rows())

    def test_claim_answer_changes_but_actual_is_never_invented(self):
        for speaker in ('하린','서아'):
            r=evaluate_dual_attribution(self.model,scenario(speaker))
            self.assertEqual(r['claimed_speaker']['value'],speaker)
            self.assertFalse(r['claimed_speaker']['verified_identity'])
            self.assertEqual(r['claim_scoped_target_answer']['referent_under_supplied_claims'],speaker)
            evidence=r['claim_scoped_target_answer']['evidence']
            text=scenario(speaker)['utterance']
            start,end=evidence['span_offsets']
            self.assertEqual(text[start:end],text)
            self.assertEqual(evidence['selected_word'],'내가')
            self.assertEqual(evidence['situation_slot'],'speaker')
            self.assertEqual(evidence['situation_sources'],['unverified_log'])
            self.assertEqual(evidence['origin'],'unverified_input_not_independent_evidence')
            self.assertEqual(r['actual_speaker'],{'status':'unverified','value':None})
            self.assertEqual(r['actual_help_occurred'],{'status':'unverified','value':None})
            self.assertFalse(r['model_installed'])

    def test_inconsistent_pointer_evidence_is_held(self):
        class ForgedPointer:
            updates=1
            def predict(self,utterance,claims):
                return {'status':'answered','referent':'다른 사람','state':'affirmed',
                        'actual_help_occurred':None,'token_index':0,'slot':'speaker',
                        'basis':{'situation_sources':['unverified_log']}}
        result=evaluate_dual_attribution(ForgedPointer(),scenario())
        answer=result['claim_scoped_target_answer']
        self.assertEqual(answer['status'],'held')
        self.assertEqual(answer['reason'],'invalid_prediction_evidence')
        self.assertIsNone(answer['evidence'])
        self.assertIsNone(result['actual_speaker']['value'])

    def test_world_event_assertion_is_not_silently_hidden(self):
        class ForgedPointer:
            updates=1
            def predict(self,utterance,claims):
                return {'status':'answered','referent':'하린','state':'affirmed',
                        'actual_help_occurred':True,'token_index':0,'slot':'speaker',
                        'basis':{'utterance':utterance,'situation_sources':['unverified_log']}}
        result=evaluate_dual_attribution(ForgedPointer(),scenario())
        self.assertEqual(result['claim_scoped_target_answer']['status'],'held')
        self.assertEqual(result['claim_scoped_target_answer']['reason'],'invalid_prediction_evidence')
        self.assertIsNone(result['claim_scoped_target_answer']['evidence'])
        self.assertIsNone(result['actual_help_occurred']['value'])

    def test_quoted_and_conflicting_claims_hold(self):
        quoted=evaluate_dual_attribution(self.model,scenario(attribution='quoted'))
        conflict=evaluate_dual_attribution(self.model,scenario(conflict=True))
        self.assertEqual(quoted['claim_scoped_target_answer']['status'],'held')
        self.assertEqual(conflict['claim_scoped_target_answer']['status'],'held')
        self.assertIsNone(quoted['claim_scoped_target_answer']['evidence'])
        self.assertIsNone(conflict['claim_scoped_target_answer']['evidence'])
        self.assertEqual(conflict['claimed_speaker']['status'],'conflict')
        self.assertIsNone(conflict['claimed_speaker']['value'])
        self.assertIsNone(conflict['actual_speaker']['value'])


if __name__=='__main__':unittest.main()
