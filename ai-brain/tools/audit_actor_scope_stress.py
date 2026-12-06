#!/usr/bin/env python3
"""Post-result stress: uncovered predicate forms and conditional scope."""
import hashlib
import json
from run_actor_scope_trial import ROOT,ScopeActorStudent,training_rows

SHA='a1100e9bcb459bad68d27121dbd32047c3b3ce7bac39ce0ab57432cb68ad2bcc'


def audit():
    path=ROOT/'evaluation/actor_scope_unseen_predicate_stress_v1.json'
    if hashlib.sha256(path.read_bytes()).hexdigest()!=SHA:raise ValueError('stress suite changed')
    cases=json.loads(path.read_text())['cases']
    old=json.loads((ROOT/'evaluation/language_event_actor_nested_stress_v1.json').read_text())['cases']
    rows=training_rows()+[{'text':c['utterance'],'help_index':c['help_trigger_index'],
                           'actor_index':c['gold_actor_index']} for c in old]
    model=ScopeActorStudent();model.fit(rows)
    result=[]
    for c in cases:
        p=model.predict(c['utterance'],c['help_trigger_index'])
        result.append({'id':c['id'],'predicted':p['actor_index'],
                       'gold':c['gold_actor_index'],'status':p['status']})
    return {'origin':'post_result_author_stress_not_independent','model_installed':False,
            'total':len(result),'correct':sum(r['predicted']==r['gold'] for r in result),
            'wrong_answered':sum(r['status']=='linked_surface' and r['predicted']!=r['gold'] for r in result),
            'rows':result}


if __name__=='__main__':print(json.dumps(audit(),ensure_ascii=False,indent=2))
