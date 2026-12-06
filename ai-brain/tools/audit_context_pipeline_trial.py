#!/usr/bin/env python3
"""Compare real raw-utterance inputs against previously exposed authored labels."""
import hashlib
import json
from pathlib import Path
import sys
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from brain_engine.context_pipeline_trial import ContextPipelineTrial
from brain_engine.language_event_trigger_student import EventTriggerStudent
from brain_engine.actor_scope_trial import ScopeActorStudent
from run_language_event_trigger_trial import training_rows as trigger_rows
from run_language_event_actor_link_trial import training_rows as actor_rows

SUITES={
    'new_family':('actor_scope_new_family_dev_v2.json',
                  'be8b3439ac605ca60aa66cdcda135a16dba1405dfa6f7cfdff8dd67b40cbfe13'),
    'post_result_stress':('actor_scope_unseen_predicate_stress_v2.json',
                          '308990cb908b876b9302c4d767749e1dbc679719a88f0329163d7445e9bfd9d7')}


def audit():
    trigger=EventTriggerStudent();trigger.fit(trigger_rows())
    known=json.loads((ROOT/'evaluation/language_event_actor_nested_stress_v1.json').read_text())['cases']
    training=actor_rows()+[{'text':c['utterance'],'help_index':c['help_trigger_index'],
                            'actor_index':c['gold_actor_index']} for c in known]
    actor=ScopeActorStudent();actor.fit(training)
    pipeline=ContextPipelineTrial(trigger,actor)
    report={}
    for name,(filename,sha) in SUITES.items():
        path=ROOT/'evaluation'/filename
        if hashlib.sha256(path.read_bytes()).hexdigest()!=sha:raise ValueError('authored suite changed')
        cases=json.loads(path.read_text())['cases']
        if len({c['id'] for c in cases})!=len(cases):raise ValueError('duplicate case')
        rows=[]
        for c in cases:
            p=pipeline.predict(c['utterance'],c['question'])
            candidate=p.get('diagnostic_only')
            rows.append({'id':c['id'],'question':c['question'],'help_indices':p['help_indices'],
                         'gold_help':c['help_trigger_index'],
                         'candidate_actor':candidate['actor_index'] if candidate else None,
                         'gold_actor':c['gold_actor_index'],
                         'joint_candidate_correct':candidate is not None and
                             candidate['help_index']==c['help_trigger_index'] and
                             candidate['actor_index']==c['gold_actor_index'],
                         'held':p['status']=='held','reason':p['reason']})
        report[name]={'total':len(rows),'joint_candidate_correct':sum(r['joint_candidate_correct'] for r in rows),
                      'held':sum(r['held'] for r in rows),'rows':rows}
    return {'origin':'author_exposed_development_and_post_result_stress_not_independent',
            'question_interpreted':False,'full_event_graph_predicted':False,
            'model_installed':False,'suites':report}


if __name__=='__main__':print(json.dumps(audit(),ensure_ascii=False,indent=2))
