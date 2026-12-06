#!/usr/bin/env python3
"""Read-only policy review of a recorded development run; no promotion."""
import json
import sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from brain_engine.language_forge_policy import review_development_axes


def review(path):
    record=json.loads(Path(path).read_text())
    if record['status']!='complete' or record['promotion_eligible'] is not False:
        raise ValueError('complete unpromoted development run required')
    cases=json.loads((ROOT/'state/language_understanding/single_help_trial02/cases.json').read_text())
    dev={c['case_id']:c for c in cases if c['split']=='observed_development'}
    def axes(entry):
        section=entry['training']['after']['development']
        predictions=section['predictions']
        if len(predictions)!=len(dev) or set(p['case_id'] for p in predictions)!=set(dev):
            raise ValueError('development prediction inventory mismatch')
        pair=sum(p['helper']==dev[p['case_id']]['helper'] and
                 p['recipient']==dev[p['case_id']]['recipient'] for p in predictions)
        c=section['counts']['all']
        return {'total':c['total'],'role_pair':pair,'state':c['state'],
                'joint':c['joint'],'null_role':c['false_null']}
    baseline=axes(record['conditions'][0])
    results=[]
    for candidate in record['conditions'][1:]:
        current=axes(candidate)
        result=review_development_axes(baseline,current,same_cases=True,
                    independently_reviewed=False,unexposed=False,rights_verified=False)
        results.append({'state_weight':candidate['state_weight'],
                        'stop_state_encoder':candidate['stop_state_encoder'],
                        'axes':current,'policy':result})
    return {'baseline':baseline,'reviews':results,'read_only':True}


if __name__=='__main__':
    print(json.dumps(review(ROOT/'state/language_understanding/forge_stop_state_encoder_20261108/result.json'),
                     ensure_ascii=False,indent=2))
