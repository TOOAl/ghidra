#!/usr/bin/env python3
"""Synthetic public natural-language-to-assessment development trace."""
import hashlib
import json
from pathlib import Path
import sys
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from brain_engine.availability_interpretation import interpret
from brain_engine.meeting_request import assess_meeting_request, interpretation_digest


def main():
    evidence=interpret('정오부터 오후 세 시 전까지는 어느 때라도 시간이 돼요.')
    complete='가상인물 A의 일정에서 2026-11-09에 13:00에 시작하는 30분 회의가 가능한지 검토해 주세요.'
    scope={'person':'가상인물 A','date':'2026-11-09','source_id':'synthetic-evidence-1',
           'interpretation_sha256':interpretation_digest(evidence)}
    inputs=[('complete',complete),('missing','회의가 가능한지 확인해 주세요.'),
            ('too_long',complete.replace('30분','150분')),
            ('booking',complete.replace('회의가 가능한지 검토해 주세요.','회의를 예약해 주세요.')),
            ('invalid_date',complete.replace('2026-11-09','2026-02-30')),
            ('wrong_person',complete.replace('가상인물 A','가상인물 B')),
            ('wrong_date',complete.replace('2026-11-09','2026-11-10')),
            ('author_wording_candidate','가상인물 A와 내일 오후 한 시에 30분 정도 회의할 수 있을까요?')]
    report={'status':'public_development_trace_pending_user_review',
            'case_origin':'assistant_authored_synthetic',
            'naturalness_review':'pending_user',
            'wording_note':'30분 정도는 근사표현이며 정확한 길이로 확정하지 않는다. 실제사용자발화가 아니다.',
            'production_integrated':False,'general_nlu_or_learning_proven':False,
            'assumptions':['scope_metadata_caller_asserted_not_authenticated'],
            'cases':[{'id':key,'input':text,'result':assess_meeting_request(evidence,text,evidence_scope=scope)} for key,text in inputs],
            'provenance':{str(p.relative_to(ROOT)):hashlib.sha256(p.read_bytes()).hexdigest() for p in
                          [Path(__file__),ROOT/'brain_engine/meeting_request.py',ROOT/'brain_engine/availability_plan.py',
                           ROOT/'brain_engine/availability_interpretation.py']}}
    report['missing_scope_probe']=assess_meeting_request(evidence,complete)
    (ROOT/'evaluation/MEETING_EVIDENCE_BINDING_WORDING_REVISED_TRACE.json').write_text(json.dumps(report,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
    for case in report['cases']:
        result=case['result']
        print(case['id'],result['assessment']['status'] if result['assessment'] else result['status'])


if __name__=='__main__':
    main()
