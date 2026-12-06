#!/usr/bin/env python3
"""Public synthetic environment trace; no trained model, no real-world evidence."""
import hashlib
import json
from pathlib import Path
import sys
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from brain_engine.bidirectional_probe import BidirectionalProbe


def main():
    # Only this environment driver knows these values before they are requested.
    fixture={'a_available':True,'b_available':False,'room_available':True}
    s=BidirectionalProbe()
    stages=[s.observe('observed_outcome','meeting_occurs',False)]
    while stages[-1]['next_condition_to_check'] is not None:
        field=stages[-1]['next_condition_to_check']['field']
        stages.append(s.observe('environment_'+field,field,fixture[field]))
    wrong=BidirectionalProbe()
    for field in fixture:
        wrong.observe(field,field,True)
    mismatch=wrong.observe('unexpected_outcome','meeting_occurs',False)
    report={'status':'public_deterministic_development_trace',
            'rule':'meeting_occurs iff a_available and b_available and room_available',
            'fixture':fixture,'stages':stages,'model_mismatch_example':mismatch,
            'teacher_or_language_model_called':False,'world_model_trained':False,
            'independent_real_world_validation':False,
            'provenance':{str(p.relative_to(ROOT)):hashlib.sha256(p.read_bytes()).hexdigest() for p in
                          [Path(__file__),ROOT/'brain_engine/bidirectional_probe.py']}}
    (ROOT/'evaluation/BIDIRECTIONAL_PROBE_TRACE.json').write_text(json.dumps(report,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
    print('Candidate counts:',[stage['candidate_count'] for stage in stages])
    print('Wrong/incomplete model example:',mismatch['status'])


if __name__=='__main__':
    main()
