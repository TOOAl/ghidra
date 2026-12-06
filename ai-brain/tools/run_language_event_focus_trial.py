#!/usr/bin/env python3
"""Explicit event segment + learned third-party subject developmental comparison."""
import hashlib
import json
from audit_language_event_evidential_challenge import ROOT
from reproduce_language_source import reproduce_source
from run_language_negation_scope_trial import rows as pointer_training
from run_language_situation_pointer_dev import score
from brain_engine.language_negation_scope_trial import RightNeighborEvidenceStudent
from brain_engine.language_event_focus_student import EventFocusStudent
from brain_engine.language_event_target import predict_target

SHA='bf7a575d0cb50efe9cd849a92362de780c8d1971efb6a5ef9d55ba6f38fe3f4d'


def training_rows():
    data=[]
    for mention,slot in (('내가','speaker'),('네가','listener'),
                         ('친구가','third_party'),('동료가','third_party')):
        pairs=(('동료를','도왔다.'),('선배를','돕지 않았다.'),('친구를','도왔다.'))
        if slot!='third_party':
            pairs+= (('동료를','돕지 않았다.'),('선배를','도왔다.'),('친구를','돕지 않았다.'))
        for obj,ending in pairs:
            data.append({'text':f'{mention} {obj} {ending}','evidence':mention,'slot':slot})
    return data


def audit():
    path=ROOT/'evaluation/language_event_focus_third_party_dev_v1.json'
    if hashlib.sha256(path.read_bytes()).hexdigest()!=SHA:raise ValueError('fixed authored suite changed')
    cases=json.loads(path.read_text())['cases']
    if len(cases)!=10 or len({c['id'] for c in cases})!=10:raise ValueError('suite inventory mismatch')
    source=reproduce_source(ROOT)
    baseline=RightNeighborEvidenceStudent(source,True);baseline.fit(pointer_training())
    candidate=EventFocusStudent(source);candidate.fit(training_rows())
    it=iter(cases)
    base=score(cases,lambda _text,_claims:predict_target(baseline,next(it)))
    it=iter(cases)
    proposed=score(cases,lambda _text,_claims:candidate.predict_event(next(it)))
    return {'origin':'authored_development_not_independent','suite_sha256':SHA,
            'training_rows_sha256':hashlib.sha256(json.dumps(training_rows(),ensure_ascii=False).encode()).hexdigest(),
            'model_installed':False,'baseline':base,'candidate':proposed}


if __name__=='__main__':print(json.dumps(audit(),ensure_ascii=False,indent=2))
