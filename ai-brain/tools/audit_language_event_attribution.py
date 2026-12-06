#!/usr/bin/env python3
"""Authored attribution audit with stable source weights and immutable cases."""
import hashlib
import json
from run_language_negation_scope_trial import ROOT, rows, SOURCE_SHA
from run_language_situation_pointer_dev import score
from brain_engine.language_situation_student import SituationSlotStudent
from brain_engine.language_negation_scope_trial import RightNeighborEvidenceStudent
from brain_engine.language_event_target import predict_target

SHA='a27067ec83c1f220511c81324ba3c618e78e4cb73bd65c4303e672b0d3493755'


def audit(predict=predict_target):
    path=ROOT/'evaluation/language_event_attribution_dev_v1.json'
    source=ROOT/'state/language_understanding/principle_trials/context_student_seed7_v3/student.npz'
    if hashlib.sha256(path.read_bytes()).hexdigest()!=SHA or hashlib.sha256(source.read_bytes()).hexdigest()!=SOURCE_SHA:
        raise ValueError('frozen attribution suite or checkpoint mismatch')
    cases=json.loads(path.read_text())['cases']
    if len(cases)!=12 or len({c['id'] for c in cases})!=12:
        raise ValueError('suite inventory mismatch')
    model=RightNeighborEvidenceStudent(SituationSlotStudent.load_development(source),True)
    model.fit(rows())
    iterator=iter(cases)
    return score(cases,lambda _text,_claims:predict(model,next(iterator)))


if __name__=='__main__':print(json.dumps(audit(),ensure_ascii=False,indent=2))
