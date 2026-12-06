#!/usr/bin/env python3
"""Paired author development audit; no saved or operational candidate."""
import hashlib
import json
from audit_language_event_evidential_challenge import ROOT, SHA as CHALLENGE_SHA
from audit_language_event_target import SHA as TARGET_SHA
from run_language_negation_scope_trial import rows as training_rows
from run_language_situation_pointer_dev import score
from reproduce_language_source import reproduce_source
from brain_engine.language_negation_scope_trial import RightNeighborEvidenceStudent
from brain_engine.language_event_target import predict_target
from brain_engine.direct_assertion_guard import predict_direct_clause

STRESS_SHA='db433ba410c3c812d5998e8ab1b7707af98391d44acb12027efa47b92db8935b'
SUITES=(('prior_report', 'language_event_evidential_challenge_v1.json',CHALLENGE_SHA,10),
        ('prior_target','language_event_target_dev_v1.json',TARGET_SHA,12),
        ('new_author','direct_assertion_guard_dev_v1.json',STRESS_SHA,8))


def audit():
    model=RightNeighborEvidenceStudent(reproduce_source(ROOT),True)
    model.fit(training_rows())
    results={}
    for name,filename,digest,total in SUITES:
        path=ROOT/'evaluation'/filename
        if hashlib.sha256(path.read_bytes()).hexdigest()!=digest:
            raise ValueError('frozen author suite changed')
        cases=json.loads(path.read_text())['cases']
        if len(cases)!=total or len({c['id'] for c in cases})!=total:
            raise ValueError('case inventory mismatch')
        if any('family' not in c for c in cases):
            cases=[dict(c,family='target_event') for c in cases]
        arms={}
        for arm,predict in (('existing',predict_target),('guarded',predict_direct_clause)):
            iterator=iter(cases)
            arms[arm]=score(cases,lambda _t,_c:predict(model,next(iterator)))
        results[name]=arms
    return {'origin':'author_development_not_independent','model_installed':False,'results':results}


if __name__=='__main__':print(json.dumps(audit(),ensure_ascii=False,indent=2))
