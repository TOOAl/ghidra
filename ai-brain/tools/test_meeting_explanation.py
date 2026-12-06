#!/usr/bin/env python3
from pathlib import Path
import sys
import unittest
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from brain_engine.meeting_explanation import explain_meeting
from brain_engine.meeting_understanding_review import MeetingUnderstandingReview

TEXT='가상인물 A와 내일 오후 한 시에 30분 회의할 수 있을까요?'
REF={'local_date':'2026-11-08','timezone':'Asia/Seoul','source':'synthetic-fixture'}


class ExplanationTests(unittest.TestCase):
    def text(self,text=TEXT,ref=None):
        return explain_meeting(text,date_reference=ref)['explanation']['text']

    def test_known_conditions_and_unknowns_both_visible(self):
        text=self.text()
        for phrase in ['가상인물 A','13:00','30분','아직 확인하지 못한 점','회의하려는 사람이 누구인지','실제 날짜를 정하지 않았습니다']:
            self.assertIn(phrase,text)

    def test_conditional_date_not_unconditional_fact(self):
        text=self.text(ref=REF)
        for phrase in ['제공된 기준 날짜 2026-11-08','적용하면','2026-11-09','검증하지 않았습니다']:
            self.assertIn(phrase,text)

    def test_approximate_duration_not_dropped(self):
        text=self.text(TEXT.replace('30분','45분 정도'))
        self.assertIn('45분 정도',text)
        self.assertIn('45분 정도로',text)
        deferred=explain_meeting(TEXT.replace('30분','45분 정도'))['explanation']['deferred_questions']
        self.assertTrue(any('45분 안팎' in question for question in deferred))
        self.assertIn('시간 차이는 확인되지 않았습니다',text)

    def test_exact_duration_not_weakened_to_approximate(self):
        self.assertIn('회의 길이는 30분으로',self.text())
        self.assertNotIn('30분 정도',self.text())

    def test_no_raw_status_codes_in_user_text(self):
        text=self.text()
        for code in ['candidate_semantic_decomposition','availability_owner_binding','relative_date_reference','planning_request']:
            self.assertNotIn(code,text)

    def test_unsupported_is_system_limit_not_user_fault(self):
        text=self.text('이따 회의 괜찮아요?')
        self.assertIn('현재 실험 기능으로는',text)
        self.assertIn('잘못됐다는 뜻은 아닙니다',text)

    def test_explanation_does_not_authorize_or_certify_understanding(self):
        result=explain_meeting(TEXT,date_reference=REF)
        self.assertFalse(result['analysis']['execution_authorized'])
        self.assertFalse(result['explanation']['execution_performed'])
        self.assertIn('정확한 이해가 검증된 결과는 아닙니다',result['explanation']['text'])
        self.assertIn('예약 확정이 아닙니다',result['explanation']['text'])

    def test_revision_refreshes_explanation_and_review_notice(self):
        s=MeetingUnderstandingReview(TEXT,date_reference=REF)
        s.record_downstream_note('date','작성자 메모',fact_dependencies=['date_under_supplied_reference'])
        s.revise(TEXT,date_reference={**REF,'local_date':'2026-11-09'})
        snapshot=s.snapshot()
        self.assertIn('2026-11-10',snapshot['user_explanation']['text'])
        self.assertIn('1개를 다시 검토',snapshot['review_notice'])
        self.assertIn('호출자가 작성',snapshot['review_notice'])


if __name__=='__main__':
    unittest.main()
