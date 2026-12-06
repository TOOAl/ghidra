#!/usr/bin/env python3
"""Public development trace, not independent semantic evaluation."""
import hashlib
import json
from pathlib import Path
import sys
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from brain_engine.meeting_semantics import analyze_meeting


def main():
    text='가상인물 A와 내일 오후 한 시에 30분 회의할 수 있을까요?'
    ref={'local_date':'2026-11-08','timezone':'Asia/Seoul','source':'synthetic utterance-date fixture'}
    cases=[('no_reference',text,None),('with_reference',text,ref),
           ('changed_reference',text,{**ref,'local_date':'2026-11-09'}),
           ('approximate_duration',text.replace('30분','30분 정도'),ref)]
    report={'status':'assistant_authored_development_trace_pending_user',
            'naturalness_approved':False,'independent_evaluation':False,
            'generalization_or_learning_proven':False,'production_integrated':False,
            'cases':[{'id':key,'result':analyze_meeting(t,date_reference=r)} for key,t,r in cases],
            'provenance':{str(p.relative_to(ROOT)):hashlib.sha256(p.read_bytes()).hexdigest()
                          for p in [Path(__file__),ROOT/'brain_engine/meeting_semantics.py']}}
    (ROOT/'evaluation/MEETING_SEMANTICS_TRACE.json').write_text(json.dumps(report,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
    for case in report['cases']:
        print(case['id'],case['result']['status'],case['result']['unresolved'])


if __name__=='__main__':
    main()
