#!/usr/bin/env python3
"""Synthetic public development trace: follow-up answers, not identity validation."""
import hashlib
import json
from pathlib import Path
import sys
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from brain_engine.meeting_clarification import clarify_participant


def main():
    text='가상인물 A와 내일 오후 한 시에 30분 회의할 수 있을까요?'
    inputs=[('name','가상인물 B입니다.',None),('self_unknown','저입니다.',None),
            ('self_record','저입니다.',{'name':'가상인물 B','source':'synthetic speaker fixture'}),
            ('same_name','가상인물 A입니다.',None),('changed','가상인물 C입니다.',None),
            ('unknown','모르겠습니다.',None)]
    report={'status':'assistant_authored_public_development_trace',
            'human_review':'pending_user', 'production_integrated':False,
            'generalization_or_learning_proven':False,
            'cases':[{'id':key,'result':clarify_participant(text,answer,speaker_reference=ref)} for key,answer,ref in inputs],
            'provenance':{str(p.relative_to(ROOT)):hashlib.sha256(p.read_bytes()).hexdigest() for p in
                          [Path(__file__),ROOT/'brain_engine/meeting_clarification.py',
                           ROOT/'brain_engine/meeting_semantics.py',ROOT/'brain_engine/meeting_explanation.py']}}
    (ROOT/'evaluation/MEETING_CLARIFICATION_TRACE.json').write_text(json.dumps(report,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
    for case in report['cases']:
        print(case['id'],case['result']['analysis']['participant_clarification']['status'])


if __name__=='__main__':
    main()
