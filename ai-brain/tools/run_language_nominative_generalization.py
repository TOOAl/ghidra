#!/usr/bin/env python3
"""Paired authored-development nominative feature comparison."""
import hashlib
import json
from audit_language_event_evidential_challenge import ROOT
from reproduce_language_source import reproduce_source
from run_language_event_focus_trial import training_rows
from run_language_situation_pointer_dev import score
from brain_engine.language_event_focus_student import EventFocusStudent
from brain_engine.language_nominative_feature_trial import NominativeFeatureStudent

SHA='731f9e3af190559f4960f6a3515479188b4b41d684ac79962b33b374f56d6bb6'


def audit():
    path=ROOT/'evaluation/language_nominative_generalization_dev_v1.json'
    if hashlib.sha256(path.read_bytes()).hexdigest()!=SHA:raise ValueError('fixed authored evaluation changed')
    cases=json.loads(path.read_text())['cases']
    if len(cases)!=9 or len({c['id'] for c in cases})!=9:raise ValueError('evaluation inventory changed')
    source=reproduce_source(ROOT)
    report={'origin':'author_exposed_development_not_independent','model_installed':False,'suite_sha256':SHA}
    for name,cls in (('word_ngram',EventFocusStudent),('nominative_feature',NominativeFeatureStudent)):
        candidate=cls(source);candidate.fit(training_rows())
        iterator=iter(cases)
        report[name]=score(cases,lambda _text,_claims:candidate.predict_event(next(iterator)))
    return report


if __name__=='__main__':print(json.dumps(audit(),ensure_ascii=False,indent=2))
