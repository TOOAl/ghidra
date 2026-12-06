#!/usr/bin/env python3
"""First learned step from utterance to event graph; authored cases only."""
import hashlib
import json
from pathlib import Path
import sys
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from brain_engine.language_event_trigger_student import EventTriggerStudent
from run_language_situation_student_dev import training_rows as direct_rows

SHA='4600b911e54b5a790a9cdf162e0eabe73d207f327bea8d340e0a2e2c74931c14'


def training_rows():
    texts=[r['utterance'] for r in direct_rows()]+[
        '친구가 말했다. 내가 동료를 도왔다.',
        '선생이 말했다. 네가 선배를 도왔다.',
        '동료가 말했다. 친구가 선배를 돕지 않았다.',
        '내가 말했다. 친구가 동료를 도왔다.',
        '네가 말했다. 내가 친구를 도왔다.',
        '어제 선생이 말했다. 내가 동료를 도왔다.',
    ]
    rows=[]
    for text in texts:
        words=text.split()
        labels=['speech' if w=='말했다.' else 'help' if w in ('도왔다.','돕지','도우면') else 'other' for w in words]
        rows.append({'text':text,'labels':labels})
    return rows


def audit():
    path=ROOT/'evaluation/language_event_trigger_dev_v1.json'
    if hashlib.sha256(path.read_bytes()).hexdigest()!=SHA:raise ValueError('predeclared trigger suite changed')
    cases=json.loads(path.read_text())['cases']
    if len(cases)!=8 or len({r['id'] for r in cases})!=8:raise ValueError('trigger case inventory changed')
    model=EventTriggerStudent();model.fit(training_rows())
    outcomes=[]
    for row in cases:
        p=model.predict(row['utterance'])
        gold=row['gold']
        if gold['tokens']!=row['utterance'].split():raise ValueError('gold tokenization mismatch')
        outcomes.append({'id':row['id'],'family':row['family'],
                         'predicted_help':p['help_indices'],'gold_help':gold['help_indices'],
                         'predicted_speech':p['speech_indices'],'gold_speech':gold['speech_indices'],
                         'exact':p['help_indices']==gold['help_indices'] and p['speech_indices']==gold['speech_indices'],
                         'extra_triggers':len(set(p['help_indices'])-set(gold['help_indices']))+
                                          len(set(p['speech_indices'])-set(gold['speech_indices'])),
                         'missing_triggers':len(set(gold['help_indices'])-set(p['help_indices']))+
                                            len(set(gold['speech_indices'])-set(p['speech_indices'])),
                         'actual_help_occurred':p['actual_help_occurred']})
    return {'origin':'author_exposed_development_not_independent','suite_sha256':SHA,
            'training_rows_sha256':hashlib.sha256(json.dumps(training_rows(),ensure_ascii=False).encode()).hexdigest(),
            'training_rows':len(training_rows()),'model_installed':False,'total':len(outcomes),
            'exact':sum(r['exact'] for r in outcomes),
            'extra_triggers':sum(r['extra_triggers'] for r in outcomes),
            'missing_triggers':sum(r['missing_triggers'] for r in outcomes),'rows':outcomes}


if __name__=='__main__':print(json.dumps(audit(),ensure_ascii=False,indent=2))
