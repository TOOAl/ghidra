#!/usr/bin/env python3
"""Authored clause-role audit; no source/candidate installation."""
import hashlib
import json
from audit_language_event_evidential_challenge import ROOT
from reproduce_language_source import reproduce_source
from run_language_negation_scope_trial import rows
from run_language_situation_pointer_dev import score
from brain_engine.language_negation_scope_trial import RightNeighborEvidenceStudent
from brain_engine.direct_assertion_guard import predict_direct_clause

SHA='1b9041b71dbdceb166e8e8cef9ff7b8d53576fd7e069ddfda5d89c764d4395ef'


def audit(predict=predict_direct_clause):
    path=ROOT/'evaluation/language_clause_role_focus_dev_v1.json'
    if hashlib.sha256(path.read_bytes()).hexdigest()!=SHA:
        raise ValueError('frozen authored suite changed')
    cases=json.loads(path.read_text())['cases']
    if len(cases)!=8 or len({c['id'] for c in cases})!=8:raise ValueError('suite inventory mismatch')
    model=RightNeighborEvidenceStudent(reproduce_source(ROOT),True)
    model.fit(rows())
    iterator=iter(cases)
    return score(cases,lambda _t,_c: predict(model,next(iterator)))


if __name__=='__main__':print(json.dumps(audit(),ensure_ascii=False,indent=2))
