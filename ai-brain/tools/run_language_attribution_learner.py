#!/usr/bin/env python3
"""Explicit authored-only learning comparison on already visible challenge."""
import json
from audit_language_event_evidential_challenge import ROOT, SHA
from run_language_negation_scope_trial import rows, SOURCE_SHA
from run_language_situation_pointer_dev import score
from brain_engine.language_attribution_learner import AttributionCueStudent
from brain_engine.language_event_target import predict_target
from brain_engine.language_situation_student import SituationSlotStudent
from brain_engine.language_negation_scope_trial import RightNeighborEvidenceStudent
import hashlib


def training_rows():
    direct=[f'{who} {object_} {ending}' for who in ('내가','네가')
            for object_ in ('선배를','친구를') for ending in ('도왔다.','돕지 않았다.')]
    reported=[
        '그는 내가 친구를 도왔다고 말했다.',
        '네가 선배를 도왔다고 주장했다.',
        '친구가 선배를 도왔다고 전해 들었다.',
        '내가 동료를 도왔다는 소문이 났다.',
        '네가 친구를 도왔다고 알려졌다.',
        '그는 내가 친구를 도왔다고 적었다.',
        '선배가 친구를 도왔을 것 같다.',
        '내가 동료를 도왔다고 하네.',
    ]
    return [(text,0) for text in direct]+[(text,1) for text in reported]


def audit():
    suite=ROOT/'evaluation/language_event_evidential_challenge_v1.json'
    checkpoint=ROOT/'state/language_understanding/principle_trials/context_student_seed7_v3/student.npz'
    if hashlib.sha256(suite.read_bytes()).hexdigest()!=SHA or hashlib.sha256(checkpoint.read_bytes()).hexdigest()!=SOURCE_SHA:
        raise ValueError('frozen input mismatch')
    cases=json.loads(suite.read_text())['cases']
    source=SituationSlotStudent.load_development(checkpoint)
    model=RightNeighborEvidenceStudent(source,True);model.fit(rows())
    learner=AttributionCueStudent();learner.fit(training_rows())
    def predict(case):
        target=[e for e in case['events'] if e['event_id']==case['target_event_id']]
        if len(target)==1 and learner.report_score(target[0]['span'])>=.35:
            return {'status':'held','referent':None,'state':None,'actual_help_occurred':None,'reason':'learned_report_risk'}
        return predict_target(model,case)
    it=iter(cases)
    scored=score(cases,lambda _text,_claims:predict(next(it)))
    return {'origin':'authored_visible_challenge_not_independent','model_installed':False,
            'training_rows_sha256':hashlib.sha256(json.dumps(training_rows(),ensure_ascii=False).encode()).hexdigest(),
            'report_threshold':.35,'result':scored,
            'report_scores':{c['id']:round(learner.report_score(c['events'][0]['span']),4) for c in cases}}


if __name__=='__main__':print(json.dumps(audit(),ensure_ascii=False,indent=2))
