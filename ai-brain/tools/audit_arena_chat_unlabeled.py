#!/usr/bin/env python3
"""Coverage/abstention audit on user-provided UNLABELED inputs, not accuracy."""
import hashlib
import json
import sys
from collections import Counter
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from brain_engine.context_pipeline_trial import ContextPipelineTrial
from brain_engine.language_event_trigger_student import EventTriggerStudent
from brain_engine.actor_scope_trial import ScopeActorStudent
from run_language_event_trigger_trial import training_rows as trigger_rows
from run_language_event_actor_link_trial import training_rows as actor_rows

INPUT_SHA='a227edd5219e4ab1dc1bda2562352688379e8742df19a8ac61c1dbc5febc7245'


def audit():
    path=ROOT/'evaluation/arena_chat_candidate_inputs_v1.json'
    if hashlib.sha256(path.read_bytes()).hexdigest()!=INPUT_SHA:raise ValueError('candidate file changed')
    inputs=json.loads(path.read_text())
    trigger=EventTriggerStudent();trigger.fit(trigger_rows())
    known=json.loads((ROOT/'evaluation/language_event_actor_nested_stress_v1.json').read_text())['cases']
    actor=ScopeActorStudent();actor.fit(actor_rows()+[
        {'text':c['utterance'],'help_index':c['help_trigger_index'],'actor_index':c['gold_actor_index']}
        for c in known])
    pipeline=ContextPipelineTrial(trigger,actor)
    sets={}
    for group in inputs['sets']:
        reasons=Counter(); rows=[]
        for cid,utterance,question in group['cases']:
            p=pipeline.predict(utterance,question)
            if p['status']!='held' or p['surface_actor'] is not None or p['target_event'] is not None:
                raise AssertionError('unsupported answer surfaced')
            reasons[p['reason']]+=1
            rows.append({'id':cid,'status':p['status'],'reason':p['reason'],
                         'diagnostic_candidate_present':bool(p.get('diagnostic_only'))})
        sets[group['id']]={'count':len(rows),'held':len(rows),'reasons':dict(reasons),'rows':rows}
    return {'source_sha256':INPUT_SHA,'labels_available':False,'independent_accuracy':None,
            'question_interpreted':False,'model_installed':False,'sets':sets}

if __name__=='__main__':print(json.dumps(audit(),ensure_ascii=False,indent=2))
