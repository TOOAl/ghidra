#!/usr/bin/env python3
from pathlib import Path
import sys
import unittest
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from brain_engine.availability_interpretation import interpret
from brain_engine.meeting_request import parse_meeting_request, assess_meeting_request as _assess, interpretation_digest


def assess_meeting_request(evidence, text, person='가상인물 A', day='2026-11-09'):
    return _assess(evidence, text, evidence_scope={'person':person,'date':day,
                   'source_id':'synthetic-test-fixture','interpretation_sha256':interpretation_digest(evidence)})

TEXT='가상인물 A의 일정에서 2026-11-09에 13:00에 시작하는 30분 회의가 가능한지 검토해 주세요.'


class RequestTests(unittest.TestCase):
    def setUp(self):
        self.evidence=interpret('정오부터 오후 세 시 전까지는 어느 때라도 시간이 돼요.')

    def test_explicit_slots_and_purpose(self):
        result=parse_meeting_request(TEXT)
        self.assertEqual({'purpose':'assess_meeting_time','person':'가상인물 A','date':'2026-11-09',
                          'requested_start':780,'duration_minutes':30},result['request'])
        for anchor in result['anchors']:
            self.assertEqual(anchor['text'],TEXT[slice(*anchor['span'])])

    def test_composed_assessment(self):
        result=assess_meeting_request(self.evidence,TEXT)
        self.assertEqual('conditional_proposal_only',result['assessment']['status'])
        self.assertEqual(810,result['assessment']['proposal']['end'])
        self.assertFalse(result['execution_authorized'])

    def test_missing_not_guessed(self):
        result=assess_meeting_request(self.evidence,'회의가 가능한지 확인해 주세요.')
        self.assertEqual(['person','date','duration_minutes','requested_start'],result['assessment']['missing'])
        self.assertEqual({'purpose':'assess_meeting_time'},result['request_interpretation']['request'])

    def test_recombined_slots_not_fixed_answer(self):
        text=TEXT.replace('가상인물 A','가상인물 B').replace('2026-11-09','2026-11-10').replace('13:00','14:00').replace('30분','15분').replace('검토','확인')
        result=assess_meeting_request(self.evidence,text,person='가상인물 B',day='2026-11-10')['assessment']['proposal']
        self.assertEqual(('가상인물 B','2026-11-10',840,855),(result['person'],result['date'],result['start'],result['end']))

    def test_booking_cancel_not_assessment(self):
        for ending in ['회의를 예약해 주세요.','회의를 취소해 주세요.','회의가 불가능한지 검토해 주세요.']:
            result=assess_meeting_request(self.evidence,TEXT.replace('회의가 가능한지 검토해 주세요.',ending))
            self.assertIsNone(result['assessment'])

    def test_negation_exception_or_extra_text_rejects_whole(self):
        for text in [TEXT+' 단, 14시는 제외해 주세요.', TEXT.replace('검토해 주세요','검토하지 마세요'), '예문: '+TEXT, '“'+TEXT+'”']:
            result=parse_meeting_request(text)
            self.assertEqual('unresolved',result['status'])
            self.assertEqual({},result['request'])

    def test_invalid_fields_ask_instead_of_repair(self):
        for old,new,field in [('2026-11-09','2026-02-30','date'),('13:00','25:00','requested_start'),('30분','0분','duration_minutes')]:
            result=assess_meeting_request(self.evidence,TEXT.replace(old,new))
            self.assertIn(field,result['request_interpretation']['invalid_fields'])
            self.assertIn(field,result['assessment']['missing'])
            self.assertIsNone(result['assessment']['proposal'])

    def test_relative_date_not_silently_today(self):
        self.assertEqual('unresolved',parse_meeting_request(TEXT.replace('2026-11-09','내일'))['status'])

    def test_duration_change_removes_proposal(self):
        result=assess_meeting_request(self.evidence,TEXT.replace('30분','150분'))
        self.assertEqual('requested_time_not_supported',result['assessment']['status'])

    def test_existential_does_not_gain_duration(self):
        self.evidence['scope']='some'
        result=assess_meeting_request(self.evidence,TEXT)
        self.assertIn('scope',result['assessment']['missing'])
        self.assertIsNone(result['assessment']['proposal'])

    def test_unrecognized_goal_does_not_feed_planner(self):
        result=assess_meeting_request(self.evidence,'시간이 있어요.')
        self.assertEqual('request_interpretation_unresolved',result['status'])
        self.assertIsNone(result['assessment'])

    def test_invalid_input(self):
        self.assertEqual('invalid_input',parse_meeting_request(None)['reason'])


if __name__=='__main__':
    unittest.main()
