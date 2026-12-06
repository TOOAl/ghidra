#!/usr/bin/env python3
"""Paired authored-development comparison; does not install models."""
import hashlib
import json
from run_language_negation_scope_trial import ROOT, rows, SOURCE_SHA
from run_language_situation_pointer_dev import score
from brain_engine.language_situation_student import SituationSlotStudent
from brain_engine.language_negation_scope_trial import RightNeighborEvidenceStudent
from brain_engine.language_event_target import predict_target

SHA='287e75fb62652e5bc64243d331f087ab8d3682f7685ff816f3180f399e29d843'


def audit():
    path=ROOT/'evaluation/language_event_target_dev_v1.json'
    source_path=ROOT/'state/language_understanding/principle_trials/context_student_seed7_v3/student.npz'
    if hashlib.sha256(path.read_bytes()).hexdigest()!=SHA or hashlib.sha256(source_path.read_bytes()).hexdigest()!=SOURCE_SHA:
        raise ValueError('frozen case suite or student mismatch')
    cases=[dict(c,family='event_target') for c in json.loads(path.read_text())['cases']]
    if len(cases)!=12 or len({c['id'] for c in cases})!=12:
        raise ValueError('case inventory mismatch')
    model=RightNeighborEvidenceStudent(SituationSlotStudent.load_development(source_path),True)
    model.fit(rows())
    by_text=score(cases,model.predict)
    # Scorer visits cases in order; duplicate utterances have different target ids.
    i=iter(cases)
    structured=score(cases,lambda _text,_claims: predict_target(model,next(i)))
    return {'origin':'author_development_not_independent','suite_sha256':SHA,
            'model_installed':False,'whole_utterance':by_text,'explicit_target':structured}


if __name__=='__main__':print(json.dumps(audit(),ensure_ascii=False,indent=2))
