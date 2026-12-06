#!/usr/bin/env python3
from pathlib import Path
import sys
import unittest
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from brain_engine.meeting_understanding_review import MeetingUnderstandingReview

TEXT='가상인물 A와 내일 오후 한 시에 30분 회의할 수 있을까요?'


class LanguageTests(unittest.TestCase):
    def answer(self,s,name):
        return s.answer_participant(s.snapshot()['participant_question']['id'],name)

    def test_old_connection_explains_condition_action_and_new_correction(self):
        s=MeetingUnderstandingReview(TEXT)
        old=s.snapshot()['participant_question']['id']
        s.answer_participant(old,'가상인물 B입니다.')
        before=s.snapshot()
        message=s.answer_participant(old,'가상인물 C입니다.')['user_message']
        for phrase in ['현재 질문과 일치하지 않습니다','기록은 바꾸지 않았습니다','지금 새로 정정','틀렸다고 판단한 것은 아닙니다']:
            self.assertIn(phrase,message)
        self.assertEqual(before,s.snapshot())

    def test_foreign_connection_not_claimed_as_known_duplicate(self):
        a,b=MeetingUnderstandingReview(TEXT),MeetingUnderstandingReview(TEXT)
        message=b.answer_participant(a.snapshot()['participant_question']['id'],'가상인물 B입니다.')['user_message']
        self.assertIn('다른 대화',message)
        self.assertIn('일 수 있어',message)

    def test_new_correction_explains_update_not_old_answer_rejection(self):
        s=MeetingUnderstandingReview(TEXT)
        self.answer(s,'가상인물 B입니다.')
        result=self.answer(s,'가상인물 C입니다.')
        self.assertIn('‘가상인물 C’로 기록',result['user_message'])
        self.assertIn('실제 신원이나 회의 가능 여부를 확인한 것은 아닙니다',result['user_message'])

    def test_unresolved_answer_does_not_claim_unchanged_record(self):
        s=MeetingUnderstandingReview(TEXT)
        self.answer(s,'가상인물 B입니다.')
        message=self.answer(s,'모르겠습니다.')['user_message']
        self.assertIn('미확인으로 두었습니다',message)
        self.assertNotIn('기록은 바꾸지 않았습니다',message)

    def test_invalid_original_not_misdescribed_as_late_answer(self):
        s=MeetingUnderstandingReview('이따 봐요.')
        message=s.answer_participant(None,'가상인물 B입니다.')['user_message']
        self.assertIn('질문을 구성하지 못해',message)
        self.assertNotIn('예전 질문',message)


if __name__=='__main__':
    unittest.main()
