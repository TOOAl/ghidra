#!/usr/bin/env python3
"""Public synthetic trace, not learning or user-approved assessment."""
import json
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from brain_engine.availability_context import interpret_context, FRAME
from brain_engine.availability_plan import assess_plan


def main():
    text='12:00~15:00에 시간이 됩니다.'
    full=FRAME+'그 구간에서 가능한 시간이 일부 있다는 뜻이 아니라 그 구간 전체에서 언제나 가능하다는 뜻이다.'
    some=FRAME+'그 구간 내내 가능하다는 뜻은 아니고, 그 안에 가능한 시간대가 하나 이상 있다는 뜻이다.'
    request={'purpose':'assess_meeting_time','person':'가상인물 A','date':'2026-11-09',
             'duration_minutes':30,'requested_start':780}
    evidence=interpret_context(text,full)
    cases=[('missing_request',evidence,{}),('conditional_fit',evidence,request),
           ('longer_meeting',evidence,{**request,'duration_minutes':150}),
           ('scope_revised',interpret_context(text,some),request),
           ('boundary_unresolved',evidence,{**request,'requested_start':720})]
    output={'status':'synthetic_public_development_trace','human_review':'pending',
            'production_integrated':False,'learning_or_generalization_proven':False,
            'cases':[{'id':key,'result':assess_plan(e,r)} for key,e,r in cases]}
    path=Path(__file__).resolve().parents[1]/'evaluation/AVAILABILITY_PLAN_TRACE.json'
    path.write_text(json.dumps(output,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
    for case in output['cases']:
        print(case['id'],case['result']['status'],case['result']['missing'])


if __name__=='__main__':
    main()
