#!/usr/bin/env python3
"""Synthetic actual session trace. Downstream notes are manually authored."""
import hashlib
import json
from pathlib import Path
import sys
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from brain_engine.meeting_understanding_review import MeetingUnderstandingReview


def main():
    s=MeetingUnderstandingReview('가상인물 A와 내일 오후 한 시에 30분 회의할 수 있을까요?')
    original=s.snapshot()
    token=original['participant_question']['id']
    first=s.answer_participant(token,'가상인물 B입니다.')
    s.record_downstream_note('participant_note','참석자 정보에 의존하는 작성자 메모',fact_dependencies=['omitted_participant_identity'])
    s.record_downstream_note('dependent_note','앞 메모에 의존하는 작성자 메모',note_dependencies=['participant_note'])
    replay=s.answer_participant(token,'가상인물 C입니다.')
    revised=s.answer_participant(s.snapshot()['participant_question']['id'],'가상인물 C입니다.')
    withdrawn=s.answer_participant(s.snapshot()['participant_question']['id'],'모르겠습니다.')
    report={'status':'public_synthetic_development_trace_pending_user','original':original,
            'first_answer':first,'stale_answer_rejected':replay,'corrected_answer':revised,
            'unknown_answer':withdrawn,'final':s.snapshot(),
            'limits':['tokens_are_not_identity_authentication','notes_are_caller_written_not_generated_reasoning',
                      'in_memory_experiment_not_production','no_learning_or_generalization_proven'],
            'provenance':{str(p.relative_to(ROOT)):hashlib.sha256(p.read_bytes()).hexdigest() for p in
                          [Path(__file__),ROOT/'brain_engine/meeting_understanding_review.py',
                           ROOT/'brain_engine/meeting_clarification.py',ROOT/'brain_engine/meeting_semantics.py',
                           ROOT/'brain_engine/meeting_explanation.py']}}
    (ROOT/'evaluation/MEETING_DIALOGUE_REVIEW_TRACE.json').write_text(json.dumps(report,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
    print('Old-question answer:',replay['status'])
    print('Corrected answer, affected notes:',revised['event']['newly_invalidated_notes'])
    print('Final omitted participant:',s.snapshot()['analysis']['participant_structure']['omitted_participant_identity'])


if __name__=='__main__':
    main()
