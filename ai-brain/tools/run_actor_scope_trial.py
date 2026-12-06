#!/usr/bin/env python3
import hashlib
import json
from pathlib import Path
import sys
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from brain_engine.actor_scope_trial import ScopeActorStudent
from brain_engine.language_event_actor_link import ActorLinkStudent,nearest_nominative
from run_language_event_actor_link_trial import training_rows

SHA='74c84e6b2d735e3f856703f81aa228696021c8846d5f285a593b9f45e4d2e6bb'


def audit():
    path=ROOT/'evaluation/actor_scope_new_family_dev_v1.json'
    if hashlib.sha256(path.read_bytes()).hexdigest()!=SHA:raise ValueError('fixed authored eval changed')
    cases=json.loads(path.read_text())['cases']
    if len(cases)!=6 or len({r['id'] for r in cases})!=6:raise ValueError('inventory mismatch')
    rows=training_rows()
    known=json.loads((ROOT/'evaluation/language_event_actor_nested_stress_v1.json').read_text())['cases']
    # Previously exposed errors, legitimately available as TRAINING feedback.
    rows += [{'text':c['utterance'],'help_index':c['help_trigger_index'],
              'actor_index':c['gold_actor_index']} for c in known]
    candidate=ScopeActorStudent();candidate.fit(rows)
    baseline=ActorLinkStudent();baseline.fit(training_rows())
    outcomes=[]
    for c in cases:
        text=c['utterance'];trigger=c['help_trigger_index'];gold=c['gold_actor_index']
        p=candidate.predict(text,trigger)
        b=baseline.predict(text,trigger)
        outcomes.append({'id':c['id'],'gold':gold,'candidate':p['actor_index'],
                         'candidate_status':p['status'],'previous_student':b['actor_index'],
                         'nearest':nearest_nominative(text,trigger),
                         'candidate_correct':p['actor_index']==gold,
                         'wrong_answered':p['status']=='linked_surface' and p['actor_index']!=gold})
    return {'origin':'author_new_family_after_exposed_failures_not_independent',
            'given_help_trigger':True,'training_rows':len(rows),'total':len(outcomes),
            'candidate_correct':sum(r['candidate_correct'] for r in outcomes),
            'candidate_wrong_answered':sum(r['wrong_answered'] for r in outcomes),
            'baseline_correct':sum(r['previous_student']==r['gold'] for r in outcomes),
            'nearest_correct':sum(r['nearest']==r['gold'] for r in outcomes),
            'model_installed':False,'rows':outcomes}


if __name__=='__main__':print(json.dumps(audit(),ensure_ascii=False,indent=2))
