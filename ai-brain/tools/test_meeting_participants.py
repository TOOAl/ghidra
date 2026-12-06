#!/usr/bin/env python3
from pathlib import Path
import sys
import unittest
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from brain_engine.meeting_semantics import analyze_meeting
from brain_engine.meeting_explanation import explain_meeting
from brain_engine.meeting_understanding_review import MeetingUnderstandingReview

TEXT='가상인물 A와 내일 오후 한 시에 30분 회의할 수 있을까요?'
REF={'local_date':'2026-11-08','timezone':'Asia/Seoul','source':'synthetic-fixture'}


class ParticipantTests(unittest.TestCase):
    def test_named_and_omitted_participants_are_separate(self):
        result=analyze_meeting(TEXT)
        roles=result['participant_structure']
        self.assertEqual('가상인물 A',roles['named_participant'])
        self.assertIsNone(roles['omitted_participant_identity'])
        self.assertIn('omitted_participant_identity',result['unresolved'])
        self.assertNotIn('named_co_participant',result['asserted_conditions'])

    def test_no_speaker_addressee_or_owner_guess(self):
        roles=analyze_meeting(TEXT)['participant_structure']
        for field in ('speaker_identity','addressee_identity','availability_owner_identity'):
            self.assertIsNone(roles[field])

    def test_not_exactly_two_or_complete_list(self):
        roles=analyze_meeting(TEXT)['participant_structure']
        self.assertFalse(roles['participant_list_complete'])
        self.assertIsNone(roles['participant_count'])

    def test_date_reference_does_not_resolve_people(self):
        result=analyze_meeting(TEXT,date_reference=REF)
        self.assertIn('date_under_supplied_reference',result['asserted_conditions'])
        self.assertIsNone(result['participant_structure']['omitted_participant_identity'])
        self.assertIsNone(result['planning_request'])
        self.assertFalse(result['execution_authorized'])

    def test_participant_question_before_calendar_questions(self):
        result=explain_meeting(TEXT)['explanation']
        questions=result['sections'][2]['items']
        self.assertEqual(1,len(questions))
        self.assertIn('가상인물 A와 회의하려는 사람은 누구인가요?',questions[0])
        self.assertIn('본인인가요',questions[0])
        self.assertNotIn('어떤 자료로',questions[0])
        self.assertTrue(result['deferred_questions'])
        self.assertNotIn('회의 상대의 이름으로',result['text'])

    def test_unknown_identity_cannot_be_registered_as_known_fact(self):
        session=MeetingUnderstandingReview(TEXT)
        with self.assertRaises(ValueError):
            session.record_downstream_note('identity','draft',fact_dependencies=['omitted_participant_identity'])

    def test_identity_uncertainty_survives_name_change(self):
        result=explain_meeting(TEXT.replace('가상인물 A','가상인물 B'))
        self.assertIn('가상인물 B와 회의하려는 사람',result['explanation']['text'])
        self.assertIsNone(result['analysis']['participant_structure']['omitted_participant_identity'])


if __name__=='__main__':
    unittest.main()
