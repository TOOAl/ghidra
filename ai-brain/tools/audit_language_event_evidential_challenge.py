#!/usr/bin/env python3
"""Fixed post-repair author challenge; no operational model writes."""
import hashlib
import json
from run_language_negation_scope_trial import ROOT, rows, SOURCE_SHA
from run_language_situation_pointer_dev import score
from brain_engine.language_situation_student import SituationSlotStudent
from brain_engine.language_negation_scope_trial import RightNeighborEvidenceStudent
from brain_engine.language_event_target import predict_target

SHA='b8b455b7cd0be07cada097c7339e5667db85d74d7230f9c73152a0413f7a9e99'


def audit():
    path=ROOT/'evaluation/language_event_evidential_challenge_v1.json'
    source=ROOT/'state/language_understanding/principle_trials/context_student_seed7_v3/student.npz'
    if hashlib.sha256(path.read_bytes()).hexdigest()!=SHA or hashlib.sha256(source.read_bytes()).hexdigest()!=SOURCE_SHA:
        raise ValueError('immutable evaluation or source mismatch')
    cases=json.loads(path.read_text())['cases']
    if len(cases)!=10 or len({x['id'] for x in cases})!=10:
        raise ValueError('evaluation inventory mismatch')
    model=RightNeighborEvidenceStudent(SituationSlotStudent.load_development(source),True)
    model.fit(rows())
    it=iter(cases)
    return score(cases,lambda _text,_claims:predict_target(model,next(it)))


if __name__=='__main__':print(json.dumps(audit(),ensure_ascii=False,indent=2))
