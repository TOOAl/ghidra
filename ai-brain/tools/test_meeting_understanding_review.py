#!/usr/bin/env python3
from pathlib import Path
import sys
import unittest
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from brain_engine.meeting_understanding_review import MeetingUnderstandingReview

TEXT='가상인물 A와 내일 오후 한 시에 30분 회의할 수 있을까요?'
REF={'local_date':'2026-11-08','timezone':'Asia/Seoul','source':'synthetic-date-fixture'}


class ReviewTests(unittest.TestCase):
    def session(self):
        s=MeetingUnderstandingReview(TEXT,date_reference=REF)
        s.record_downstream_note('day','날짜 검토용 작성자 메모',fact_dependencies=['date_under_supplied_reference'])
        s.record_downstream_note('time','시각 검토용 작성자 메모',fact_dependencies=['start_minute'])
        s.record_downstream_note('dependent','날짜 메모에 의존하는 작성자 메모',note_dependencies=['day'])
        return s

    def test_reference_change_invalidates_transitive_not_unrelated(self):
        s=self.session()
        event=s.revise(TEXT,date_reference={**REF,'local_date':'2026-11-09'})
        self.assertEqual(['date_under_supplied_reference'],event['changed_facts'])
        self.assertEqual(['day','dependent'],event['newly_invalidated_notes'])
        self.assertEqual('recorded_not_verified',s.snapshot()['notes']['time']['status'])

    def test_same_computed_date_different_reference_source_still_review(self):
        s=self.session()
        event=s.revise(TEXT,date_reference={**REF,'source':'corrected-record'})
        self.assertIn('day',event['newly_invalidated_notes'])

    def test_retracted_reference_removes_fact(self):
        s=self.session()
        event=s.revise(TEXT)
        self.assertIn('date_under_supplied_reference',event['changed_facts'])
        self.assertIn('relative_date_reference',s.snapshot()['analysis']['unresolved'])

    def test_time_change_selective(self):
        s=self.session()
        event=s.revise(TEXT.replace('한 시','두 시'),date_reference=REF)
        self.assertEqual(['start_minute'],event['changed_facts'])
        self.assertEqual(['time'],event['newly_invalidated_notes'])

    def test_unsupported_revision_invalidates_all_fact_notes(self):
        s=self.session()
        event=s.revise(TEXT+' 단, 다른 날일 수 있다.',date_reference=REF)
        self.assertEqual({'day','time','dependent'},set(event['newly_invalidated_notes']))

    def test_return_to_old_input_does_not_restore_note(self):
        s=self.session()
        s.revise(TEXT,date_reference={**REF,'local_date':'2026-11-09'})
        s.revise(TEXT,date_reference=REF)
        self.assertEqual('needs_reassessment',s.snapshot()['notes']['day']['status'])

    def test_unknown_and_cycle_dependencies_rejected(self):
        s=MeetingUnderstandingReview(TEXT)
        with self.assertRaises(ValueError):
            s.record_downstream_note('x','draft',fact_dependencies=['date_under_supplied_reference'])
        with self.assertRaises(ValueError):
            s.record_downstream_note('x','draft',note_dependencies=['x'])
        with self.assertRaises(ValueError):
            s.record_downstream_note('x','draft')

    def test_new_note_depending_on_stale_note_stays_stale(self):
        s=self.session()
        s.revise(TEXT)
        s.record_downstream_note('later','draft',note_dependencies=['dependent'])
        self.assertEqual('needs_reassessment',s.snapshot()['notes']['later']['status'])

    def test_no_mutation_or_verification_claim(self):
        s=self.session()
        snap=s.snapshot()
        snap['notes']['day']['status']='approved'
        self.assertEqual('recorded_not_verified',s.snapshot()['notes']['day']['status'])
        self.assertFalse(s.snapshot()['execution_authorized'])


if __name__=='__main__':
    unittest.main()
