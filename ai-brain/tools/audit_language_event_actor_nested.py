#!/usr/bin/env python3
"""Post-trial authored nested-clause actor audit; no candidate installation."""
import hashlib
import json
from run_language_event_actor_link_trial import ROOT,training_rows
from brain_engine.language_event_actor_link import ActorLinkStudent,nearest_nominative

SHA='d299553ccfd2fc833e7cf7aa3f9aa84fb74f8921b631626f89db1d403e356bb1'


def audit():
    path=ROOT/'evaluation/language_event_actor_nested_stress_v1.json'
    if hashlib.sha256(path.read_bytes()).hexdigest()!=SHA:raise ValueError('fixed author stress changed')
    cases=json.loads(path.read_text())['cases']
    if len(cases)!=4 or len({c['id'] for c in cases})!=4:raise ValueError('inventory mismatch')
    model=ActorLinkStudent();model.fit(training_rows())
    rows=[]
    for case in cases:
        p=model.predict(case['utterance'],case['help_trigger_index'])
        rows.append({'id':case['id'],'predicted':p['actor_index'],
                     'nearest':nearest_nominative(case['utterance'],case['help_trigger_index']),
                     'gold':case['gold_actor_index'],'status':p['status'],
                     'actual_person':p['actual_person']})
    return {'origin':'author_post_trial_stress_not_independent','total':len(rows),
            'correct':sum(r['predicted']==r['gold'] for r in rows),
            'wrong_answered':sum(r['status']=='linked_surface' and r['predicted']!=r['gold'] for r in rows),
            'model_installed':False,'rows':rows}


if __name__=='__main__':print(json.dumps(audit(),ensure_ascii=False,indent=2))
