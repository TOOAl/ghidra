#!/usr/bin/env python3
"""Frozen authored cases for reported event followed by a direct target."""
import hashlib
import json
from audit_language_event_evidential_challenge import ROOT
from audit_direct_assertion_guard import audit as prior_audit
from run_language_negation_scope_trial import rows as training_rows
from run_language_situation_pointer_dev import score
from reproduce_language_source import reproduce_source
from brain_engine.language_negation_scope_trial import RightNeighborEvidenceStudent
from brain_engine.direct_assertion_guard import predict_direct_clause

SHA='992b7fb0d7d2eba447b8a6594e56855ebd9fb49a0c70b9693daaaf3117fd8ef3'


def audit():
    path=ROOT/'evaluation/reported_then_direct_dev_v1.json'
    if hashlib.sha256(path.read_bytes()).hexdigest()!=SHA:
        raise ValueError('frozen author evaluation changed')
    cases=json.loads(path.read_text())['cases']
    if len(cases)!=8 or len({c['id'] for c in cases})!=8:raise ValueError('inventory mismatch')
    model=RightNeighborEvidenceStudent(reproduce_source(ROOT),True)
    model.fit(training_rows())
    iterator=iter(cases)
    result=score(cases,lambda _text,_claims:predict_direct_clause(model,next(iterator)))
    return {'origin':'author_development_not_independent','model_installed':False,
            'new_cases':result,'prior_families':prior_audit()['results']}


if __name__=='__main__':print(json.dumps(audit(),ensure_ascii=False,indent=2))
