#!/usr/bin/env python3
"""Authored conditional actor-link trial; gold trigger vs automatic trigger separated."""
import hashlib
import json
from pathlib import Path
import sys
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from brain_engine.language_event_actor_link import ActorLinkStudent,nearest_nominative
from brain_engine.language_event_trigger_student import EventTriggerStudent
from run_language_event_trigger_trial import training_rows as trigger_training

SHA='ec48285416fc666ddcff96003bb99b1d45df6f5fc97029a3a404d1f7b1b161f7'


def training_rows():
    result=[]
    for row in trigger_training():
        words=row['text'].split()
        helps=[i for i,label in enumerate(row['labels']) if label=='help']
        if len(helps)!=1:raise ValueError('single help trigger training row required')
        h=helps[0]
        actor=0 if not any(w=='말했다.' for w in words) else words.index('말했다.')+1
        result.append({'text':row['text'],'help_index':h,'actor_index':actor})
    return result


def audit():
    path=ROOT/'evaluation/language_event_actor_link_dev_v1.json'
    if hashlib.sha256(path.read_bytes()).hexdigest()!=SHA:raise ValueError('frozen authored suite changed')
    cases=json.loads(path.read_text())['cases']
    if len(cases)!=10 or len({c['id'] for c in cases})!=10:raise ValueError('case inventory mismatch')
    model=ActorLinkStudent();model.fit(training_rows())
    trigger=EventTriggerStudent();trigger.fit(trigger_training())
    rows=[]
    for c in cases:
        gold=c['gold_actor_index'];h=c['help_trigger_index'];text=c['utterance']
        p=model.predict(text,h)
        nearest=nearest_nominative(text,h)
        guessed=trigger.predict(text)['help_indices']
        linked=model.predict(text,guessed[0]) if len(guessed)==1 else None
        rows.append({'id':c['id'],'family':c['family'],'given_trigger_actor':p['actor_index'],
                     'nearest_actor':nearest,'gold_actor':gold,
                     'given_trigger_correct':p['actor_index']==gold,
                     'nearest_correct':nearest==gold,
                     'auto_help_indices':guessed,
                     'end_to_end_actor':linked['actor_index'] if linked else None,
                     'end_to_end_correct':len(guessed)==1 and guessed[0]==h and linked['actor_index']==gold,
                     'actual_person':p['actual_person'],'actual_help_occurred':p['actual_help_occurred']})
    return {'origin':'author_exposed_development_not_independent','model_installed':False,'total':len(rows),
            'given_trigger_correct':sum(r['given_trigger_correct'] for r in rows),
            'nearest_correct':sum(r['nearest_correct'] for r in rows),
            'end_to_end_correct':sum(r['end_to_end_correct'] for r in rows),'rows':rows}


if __name__=='__main__':print(json.dumps(audit(),ensure_ascii=False,indent=2))
