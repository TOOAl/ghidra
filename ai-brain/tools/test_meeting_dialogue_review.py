#!/usr/bin/env python3
from pathlib import Path
import sys
import unittest
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from brain_engine.meeting_understanding_review import MeetingUnderstandingReview

TEXT='가상인물 A와 내일 오후 한 시에 30분 회의할 수 있을까요?'


class DialogueTests(unittest.TestCase):
    def session(self):
        return MeetingUnderstandingReview(TEXT)

    def answer(self,s,text):
        return s.answer_participant(s.snapshot()['participant_question']['id'],text)

    def test_answer_bound_to_current_question_and_explained(self):
        s=self.session()
        self.answer(s,'가상인물 B입니다.')
        snap=s.snapshot()
        self.assertEqual('가상인물 B',snap['analysis']['participant_structure']['omitted_participant_identity'])
        self.assertIn('추가 답변에서는',snap['user_explanation']['text'])
        self.assertFalse(snap['execution_authorized'])

    def test_old_token_replay_rejected_without_mutation(self):
        s=self.session()
        token=s.snapshot()['participant_question']['id']
        s.answer_participant(token,'가상인물 B입니다.')
        before=s.snapshot()
        self.assertEqual('rejected_stale_or_foreign_question',s.answer_participant(token,'가상인물 C입니다.')['status'])
        self.assertEqual(before,s.snapshot())

    def test_other_session_question_cannot_answer(self):
        a,b=self.session(),self.session()
        result=b.answer_participant(a.snapshot()['participant_question']['id'],'가상인물 B입니다.')
        self.assertEqual('rejected_stale_or_foreign_question',result['status'])
        self.assertIsNone(b.snapshot()['analysis']['participant_structure']['omitted_participant_identity'])

    def test_original_revision_expires_question_and_clears_answer(self):
        s=self.session()
        self.answer(s,'가상인물 B입니다.')
        token=s.snapshot()['participant_question']['id']
        s.revise(TEXT.replace('한 시','두 시'))
        self.assertIsNone(s.snapshot()['analysis']['participant_structure']['omitted_participant_identity'])
        self.assertEqual('rejected_stale_or_foreign_question',s.answer_participant(token,'가상인물 C입니다.')['status'])

    def test_changed_identity_invalidates_dependents_only(self):
        s=self.session()
        self.answer(s,'가상인물 B입니다.')
        s.record_downstream_note('person','작성자 참석자 메모',fact_dependencies=['omitted_participant_identity'])
        s.record_downstream_note('dependent','작성자 후속 메모',note_dependencies=['person'])
        s.record_downstream_note('time','작성자 시각 메모',fact_dependencies=['start_minute'])
        result=self.answer(s,'가상인물 C입니다.')
        self.assertEqual(['person','dependent'],result['event']['newly_invalidated_notes'])
        self.assertEqual('recorded_not_verified',s.snapshot()['notes']['time']['status'])

    def test_unknown_answer_retracts_old_identity_and_is_sticky(self):
        s=self.session()
        self.answer(s,'가상인물 B입니다.')
        s.record_downstream_note('person','작성자 메모',fact_dependencies=['omitted_participant_identity'])
        self.answer(s,'모르겠습니다.')
        self.assertIsNone(s.snapshot()['analysis']['participant_structure']['omitted_participant_identity'])
        self.answer(s,'가상인물 B입니다.')
        self.assertEqual('needs_reassessment',s.snapshot()['notes']['person']['status'])

    def test_no_supported_original_no_question(self):
        s=MeetingUnderstandingReview('나중에 회의합시다.')
        self.assertIsNone(s.snapshot()['participant_question'])
        self.assertEqual('rejected_stale_or_foreign_question',s.answer_participant(None,'가상인물 B입니다.')['status'])


if __name__=='__main__':
    unittest.main()
