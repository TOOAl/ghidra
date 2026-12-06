#!/usr/bin/env python3
"""Development paired attribution input ablation: target-only vs full utterance."""
import hashlib
import json
import numpy as np
from audit_language_event_evidential_challenge import ROOT,SHA
from run_language_negation_scope_trial import rows as role_rows,SOURCE_SHA
from run_language_situation_pointer_dev import score
from brain_engine.language_situation_student import SituationSlotStudent,features
from brain_engine.language_negation_scope_trial import RightNeighborEvidenceStudent
from brain_engine.language_event_target import predict_target


def training_rows():
    direct=[]
    for who in ('내가','네가'):
        for obj in ('친구를','선배를'):
            for verb in ('도왔다.','돕지 않았다.'):
                span=f'{who} {obj} {verb}'
                direct.append((span,span,0))
    reported=[]
    for who,obj in (('내가','친구를'),('네가','선배를'),('내가','동료를'),('네가','친구를')):
        span=f'{who} {obj} 도왔다.'
        reported.append(('그는 말했다. '+span,span,1))
    for who,obj,ending in (('내가','친구를','도왔다고 말했다.'),('네가','선배를','도왔다고 전했다.'),
                           ('내가','동료를','도왔다는 소문이 있다.'),('네가','친구를','도왔대.')):
        text=f'{who} {obj} {ending}'
        reported.append((text,text,1))
    return direct+reported


class ContextClassifier:
    def __init__(self,whole):
        self.whole=whole
        self.weights=np.zeros(512)
        self.bias=0.

    def vector(self,whole,span):
        return features(whole if self.whole else span,512)

    def fit(self,rows,updates=400):
        x=np.stack([self.vector(whole,span) for whole,span,_ in rows])
        y=np.array([label for _,_,label in rows])
        for _ in range(updates):
            z=np.clip(x@self.weights+self.bias,-50,50)
            err=1/(1+np.exp(-z))-y
            self.weights-=3*x.T@err/len(y)
            self.bias-=3*err.mean()

    def score(self,whole,span):
        z=float(np.clip(self.vector(whole,span)@self.weights+self.bias,-50,50))
        return 1/(1+np.exp(-z))


def audit():
    path=ROOT/'evaluation/language_event_evidential_challenge_v1.json'
    checkpoint=ROOT/'state/language_understanding/principle_trials/context_student_seed7_v3/student.npz'
    if hashlib.sha256(path.read_bytes()).hexdigest()!=SHA or hashlib.sha256(checkpoint.read_bytes()).hexdigest()!=SOURCE_SHA:
        raise ValueError('frozen input mismatch')
    cases=json.loads(path.read_text())['cases']
    source=SituationSlotStudent.load_development(checkpoint)
    pointer=RightNeighborEvidenceStudent(source,True);pointer.fit(role_rows())
    result={'origin':'authored_exposed_development_not_independent','model_installed':False,'suite_sha256':SHA,
            'training_rows_sha256':hashlib.sha256(json.dumps(training_rows(),ensure_ascii=False).encode()).hexdigest()}
    for name,whole in (('target_only',False),('whole_utterance',True)):
        classifier=ContextClassifier(whole);classifier.fit(training_rows())
        scores={c['id']:round(classifier.score(c['utterance'],c['events'][0]['span']),4) for c in cases}
        iterator=iter(cases)
        def predict(_text,_claims):
            case=next(iterator)
            event=case['events'][0]
            if classifier.score(case['utterance'],event['span'])>=.35:
                return {'status':'held','referent':None,'state':None,'actual_help_occurred':None,'reason':'learned_report_risk'}
            return predict_target(pointer,case)
        result[name]={'scores':scores,'metrics':score(cases,predict)}
    return result


if __name__=='__main__':print(json.dumps(audit(),ensure_ascii=False,indent=2))
