#!/usr/bin/env python3
import copy
from pathlib import Path
import sys
import unittest
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from brain_engine.availability_interpretation import interpret
from brain_engine.availability_context import interpret_context, FRAME
from brain_engine.availability_plan import assess_plan


class PlanTests(unittest.TestCase):
    def setUp(self):
        self.evidence = interpret('정오부터 오후 세 시 전까지는 어느 때라도 시간이 돼요.')
        self.request = {'purpose':'assess_meeting_time','person':'가상인물 A','date':'2026-11-09',
                        'duration_minutes':30,'requested_start':780}

    def test_conditional_proposal_not_booking(self):
        result = assess_plan(self.evidence,self.request)
        self.assertEqual('conditional_proposal_only',result['status'])
        self.assertEqual(810,result['proposal']['end'])
        self.assertEqual('not_booked',result['proposal']['booking_status'])
        self.assertFalse(result['execution_authorized'])
        self.assertFalse(result['execution_performed'])

    def test_missing_conditions_targeted(self):
        result = assess_plan(self.evidence,{})
        self.assertEqual(['purpose','person','date','duration_minutes','requested_start'],result['missing'])
        self.assertIsNone(result['proposal'])

    def test_some_not_continuous_duration_support(self):
        self.evidence['scope']='some'
        result=assess_plan(self.evidence,self.request)
        self.assertIn('scope',result['missing'])
        self.assertEqual('unresolved',result['temporal_fit'])

    def test_changed_duration_revises_proposal(self):
        self.assertIsNotNone(assess_plan(self.evidence,self.request)['proposal'])
        result=assess_plan(self.evidence,{**self.request,'duration_minutes':150})
        self.assertEqual('requested_time_not_supported',result['status'])
        self.assertIsNone(result['proposal'])

    def test_context_scope_revision(self):
        text='12:00~15:00에 시간이 됩니다.'
        full=FRAME+'그 구간에서 가능한 시간이 일부 있다는 뜻이 아니라 그 구간 전체에서 언제나 가능하다는 뜻이다.'
        some=FRAME+'그 구간 내내 가능하다는 뜻은 아니고, 그 안에 가능한 시간대가 하나 이상 있다는 뜻이다.'
        self.assertIsNotNone(assess_plan(interpret_context(text,full),self.request)['proposal'])
        self.assertIsNone(assess_plan(interpret_context(text,some),self.request)['proposal'])

    def test_unresolved_boundary_at_start_asks(self):
        self.evidence['interval']['start_inclusive']=None
        result=assess_plan(self.evidence,{**self.request,'requested_start':720})
        self.assertIn('start_boundary',result['missing'])

    def test_end_equal_upper_half_open_meeting(self):
        result=assess_plan(self.evidence,{**self.request,'requested_start':870})
        self.assertEqual(900,result['proposal']['end'])

    def test_invalid_and_boolean_numbers_not_accepted(self):
        for key,value in [('duration_minutes',True),('duration_minutes',0),('requested_start',1440),('date','2026-02-30')]:
            with self.subTest(key=key,value=value):
                self.assertIn(key,assess_plan(self.evidence,{**self.request,key:value})['missing'])

    def test_no_mutation_and_returned_snapshot(self):
        before=copy.deepcopy((self.evidence,self.request))
        result=assess_plan(self.evidence,self.request)
        self.assertEqual(before,(self.evidence,self.request))
        self.request['duration_minutes']=100
        self.assertEqual(30,result['conditions']['duration_minutes'])

    def test_uninterpreted_scope_cannot_make_proposal(self):
        self.evidence['status']='unresolved'
        self.assertIsNone(assess_plan(self.evidence,self.request)['proposal'])

    def test_permission_flag_cannot_authorize_execution(self):
        result=assess_plan(self.evidence,{**self.request,'permission':True})
        self.assertFalse(result['execution_authorized'])


if __name__=='__main__':
    unittest.main()
