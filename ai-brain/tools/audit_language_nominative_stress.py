#!/usr/bin/env python3
"""Fixed author adversarial stress after nominative feature comparison."""
import hashlib
import json
from audit_language_event_evidential_challenge import ROOT
from reproduce_language_source import reproduce_source
from run_language_event_focus_trial import training_rows
from run_language_situation_pointer_dev import score
from brain_engine.language_nominative_feature_trial import NominativeFeatureStudent

SHA='899eaa7551e6767ce3d359d11af45e237b23e1e98c7bb9adddb70c7e502e2d25'


def audit():
    path=ROOT/'evaluation/language_nominative_stress_dev_v1.json'
    if hashlib.sha256(path.read_bytes()).hexdigest()!=SHA:raise ValueError('frozen stress input changed')
    cases=json.loads(path.read_text())['cases']
    if len(cases)!=6 or len({c['id'] for c in cases})!=6:raise ValueError('stress inventory changed')
    model=NominativeFeatureStudent(reproduce_source(ROOT));model.fit(training_rows())
    it=iter(cases)
    return score(cases,lambda _t,_c:model.predict_event(next(it)))


if __name__=='__main__':print(json.dumps(audit(),ensure_ascii=False,indent=2))
