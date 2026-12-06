#!/usr/bin/env python3
"""Public actual-analyzer revision trace; downstream notes are manually supplied."""
import hashlib
import json
from pathlib import Path
import sys
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from brain_engine.meeting_understanding_review import MeetingUnderstandingReview


def main():
    text='가상인물 A와 내일 오후 한 시에 30분 회의할 수 있을까요?'
    ref={'local_date':'2026-11-08','timezone':'Asia/Seoul','source':'synthetic-date-fixture'}
    s=MeetingUnderstandingReview(text,date_reference=ref)
    s.record_downstream_note('date_note','이 날짜를 이용한 후속 검토라는 작성자 메모',
                             fact_dependencies=['date_under_supplied_reference'])
    s.record_downstream_note('time_note','이 시각을 이용한 별도 검토라는 작성자 메모',
                             fact_dependencies=['start_minute'])
    s.record_downstream_note('downstream_note','날짜 검토에 의존한다는 작성자 메모',
                             note_dependencies=['date_note'])
    before=s.snapshot()
    changed=s.revise(text,date_reference={**ref,'local_date':'2026-11-09'})
    restored=s.revise(text,date_reference=ref)
    report={'status':'public_development_trace_pending_user', 'before':before,
            'date_correction':changed,'return_to_original_reference':restored,'final':s.snapshot(),
            'limits':['notes_are_caller_written_not_generated_reasoning',
                      'no_automatic_error_discovery', 'no_production_integration',
                      'no_learning_or_generalization_proof'],
            'provenance':{str(p.relative_to(ROOT)):hashlib.sha256(p.read_bytes()).hexdigest() for p in
                          [Path(__file__),ROOT/'brain_engine/meeting_understanding_review.py',
                           ROOT/'brain_engine/meeting_semantics.py']}}
    (ROOT/'evaluation/MEETING_UNDERSTANDING_REVIEW_TRACE.json').write_text(json.dumps(report,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
    print('Changed facts:',changed['changed_facts'])
    print('Newly invalidated notes:',changed['newly_invalidated_notes'])
    for key,note in s.snapshot()['notes'].items():
        print(key,note['status'])


if __name__=='__main__':
    main()
