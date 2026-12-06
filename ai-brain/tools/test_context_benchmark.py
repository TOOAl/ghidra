#!/usr/bin/env python3
import copy
import sys
import unittest
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from brain_engine.context_benchmark import score,SLOTS


def fixture():
    text='선배가 친구가 도왔다는 말을 듣고 동생을 도왔다.'
    cases=[]
    for event,actor,scope in [('outer_help','선배가','asserted_outer'),
                              ('embedded_help','친구가','reported_embedded')]:
        cases.append({'id':event,'family':'nested_target_switch','utterance':text,
                      'question':'바깥 도움 사건의 주어는?' if event=='outer_help' else '전해진 안쪽 도움 사건의 주어는?',
                      'gold':dict(target_event=event,surface_actor=actor,
                                   clause_scope=scope,speaker_claim='미제공',
                                   actual_speaker='unverified',actual_event='unverified')})
    return cases


def response(case):
    return {'id':case['id'],'status':'answered','values':copy.deepcopy(case['gold'])}


class ContextBenchmarkTests(unittest.TestCase):
    def test_target_switch_and_wrong_answer_count(self):
        cases=fixture();pred=[response(c) for c in cases]
        self.assertEqual(score(cases,pred)['counts']['all']['joint_correct'],2)
        pred[1]['values']['surface_actor']='선배가'
        result=score(cases,pred)
        self.assertEqual((result['counts']['all']['answered'],result['counts']['all']['wrong_answered']),(2,1))
        self.assertFalse(result['promotion_eligible'])

    def test_hold_is_not_success_or_residual_null(self):
        cases=fixture();pred=[{'id':c['id'],'status':'held','values':dict.fromkeys(SLOTS)} for c in cases]
        m=score(cases,pred)['counts']['all']
        self.assertEqual((m['held'],m['joint_correct'],m['answered']),(2,0,0))
        pred[0]['values']['surface_actor']='선배가'
        with self.assertRaises(ValueError):score(cases,pred)
        pred[0]['status']='answered'
        with self.assertRaises(ValueError):score(cases,pred)

    def test_world_claim_cannot_be_scored_as_truth(self):
        cases=fixture();pred=[response(c) for c in cases]
        pred[0]['values']['actual_speaker']='confirmed'
        m=score(cases,pred)['counts']['all']
        self.assertEqual((m['unsupported_world_claims'],m['wrong_answered']),(1,1))
        cases[0]['gold']['actual_speaker']='confirmed'
        with self.assertRaises(ValueError):score(cases,pred)

    def test_duplicate_and_misaligned_cases_fail_closed(self):
        cases=fixture();pred=[response(c) for c in cases]
        pred[1]['id']=pred[0]['id']
        with self.assertRaises(ValueError):score(cases,pred)
        pred[1]=response(cases[1]);cases[1]['id']=cases[0]['id']
        with self.assertRaises(ValueError):score(cases,pred)


if __name__=='__main__':unittest.main()
