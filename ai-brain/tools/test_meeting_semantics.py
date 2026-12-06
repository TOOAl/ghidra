#!/usr/bin/env python3
from pathlib import Path
import sys
import unittest
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from brain_engine.meeting_semantics import analyze_meeting

TEXT='가상인물 A와 내일 오후 한 시에 30분 회의할 수 있을까요?'
REF={'local_date':'2026-11-08','timezone':'Asia/Seoul','source':'synthetic utterance-date fixture'}


class SemanticsTests(unittest.TestCase):
    def test_explicit_conditions_not_availability_ownership(self):
        result=analyze_meeting(TEXT)
        conditions=result['asserted_conditions']
        self.assertEqual('가상인물 A',conditions['named_participant'])
        self.assertEqual(780,conditions['start_minute'])
        self.assertEqual({'minutes':30,'precision':'specified_minutes'},conditions['duration'])
        self.assertNotIn('person',conditions)
        self.assertIn('availability_owner_binding',result['unresolved'])
        self.assertIsNone(result['planning_request'])

    def test_relative_date_no_implicit_system_clock(self):
        result=analyze_meeting(TEXT)
        self.assertIn('relative_date_reference',result['unresolved'])
        self.assertNotIn('date_under_supplied_reference',result['asserted_conditions'])

    def test_reference_changes_interpretation(self):
        first=analyze_meeting(TEXT,date_reference=REF)
        second=analyze_meeting(TEXT,date_reference={**REF,'local_date':'2026-11-09'})
        self.assertEqual('2026-11-09',first['asserted_conditions']['date_under_supplied_reference'])
        self.assertEqual('2026-11-10',second['asserted_conditions']['date_under_supplied_reference'])
        self.assertIn('availability_owner_binding',second['unresolved'])

    def test_reference_requires_local_date_zone_and_source(self):
        for key,value in [('local_date','2026-02-30'),('timezone','Not/AZone'),('source','')]:
            result=analyze_meeting(TEXT,date_reference={**REF,key:value})
            self.assertIn('relative_date_reference',result['unresolved'])

    def test_approximation_not_exact(self):
        result=analyze_meeting(TEXT.replace('30분','30분 정도'))
        self.assertEqual('approximate',result['asserted_conditions']['duration']['precision'])
        self.assertIn('duration_tolerance',result['unresolved'])

    def test_candidate_question_not_execution(self):
        result=analyze_meeting(TEXT,date_reference=REF)
        self.assertFalse(result['execution_authorized'])
        self.assertIn('execution_permission',result['asserted_conditions']['speech_act']['not_established'])
        self.assertEqual('assistant_draft_pending_user',result['interpretation_review'])

    def test_span_anchors(self):
        for anchor in analyze_meeting(TEXT)['anchors']:
            self.assertEqual(anchor['text'],TEXT[slice(*anchor['span'])])

    def test_recombination_and_noon_midnight(self):
        for wording,minute in [('오전 열두',0),('오후 열두',720),('오후 두',840)]:
            result=analyze_meeting(TEXT.replace('오후 한',wording).replace('가상인물 A','가상인물 B'))
            self.assertEqual(minute,result['asserted_conditions']['start_minute'])
            self.assertEqual('가상인물 B',result['asserted_conditions']['named_participant'])

    def test_extra_negation_exception_or_quote_no_partial_results(self):
        for text in [TEXT+' 다만 14시는 안 됩니다.', '“'+TEXT+'”', TEXT.replace('회의할 수','회의하지 않을 수'),TEXT.replace('30분','반 시간')]:
            result=analyze_meeting(text)
            self.assertEqual('unresolved',result['status'])
            self.assertEqual({},result['asserted_conditions'])

    def test_invalid_numbers(self):
        for text in [TEXT.replace('한 시','13 시'),TEXT.replace('30분','0분')]:
            self.assertEqual('invalid_numeric_condition',analyze_meeting(text)['reason'])


if __name__=='__main__':
    unittest.main()
