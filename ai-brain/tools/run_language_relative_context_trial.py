#!/usr/bin/env python3
"""Paired positional features for already visible authored attribution cases."""
import hashlib
import json
import numpy as np
from audit_language_event_evidential_challenge import ROOT,SHA
from run_language_attribution_context_trial import ContextClassifier,training_rows
from run_language_negation_scope_trial import rows as role_rows,SOURCE_SHA
from run_language_situation_pointer_dev import score
from brain_engine.language_situation_student import SituationSlotStudent,features
from brain_engine.language_negation_scope_trial import RightNeighborEvidenceStudent
from brain_engine.language_event_target import predict_target


class RelativeContextClassifier(ContextClassifier):
    def __init__(self):super().__init__(True)

    def vector(self,whole,span):
        if whole.count(span)!=1:
            raise ValueError('unique event span required')
        start=whole.index(span)
        left=whole[:start][-48:]
        right=whole[start+len(span):][:48]
        # Fixed 512 parameters; positional labels avoid bag-of-characters
        # conflating 'someone said [event]' with '[event] someone said'.
        return (features('TARGET:'+span,512)+
                features('LEFT:'+left if left else 'LEFT:<EMPTY>',512)+
                features('RIGHT:'+right if right else 'RIGHT:<EMPTY>',512))/3


def audit():
    path=ROOT/'evaluation/language_event_evidential_challenge_v1.json'
    checkpoint=ROOT/'state/language_understanding/principle_trials/context_student_seed7_v3/student.npz'
    if hashlib.sha256(path.read_bytes()).hexdigest()!=SHA or hashlib.sha256(checkpoint.read_bytes()).hexdigest()!=SOURCE_SHA:
        raise ValueError('frozen input mismatch')
    cases=json.loads(path.read_text())['cases']
    pointer=RightNeighborEvidenceStudent(SituationSlotStudent.load_development(checkpoint),True)
    pointer.fit(role_rows())
    result={'origin':'authored_exposed_development_not_independent','model_installed':False,'suite_sha256':SHA}
    for name,cls in (('whole_utterance',lambda:ContextClassifier(True)),('relative_target',RelativeContextClassifier)):
        model=cls();model.fit(training_rows())
        probabilities={c['id']:round(model.score(c['utterance'],c['events'][0]['span']),4) for c in cases}
        it=iter(cases)
        def predict(_text,_claims):
            case=next(it);span=case['events'][0]['span']
            if case['utterance'].count(span)!=1 or model.score(case['utterance'],span)>=.35:
                return {'status':'held','referent':None,'state':None,'actual_help_occurred':None,'reason':'unresolved_context_risk'}
            return predict_target(pointer,case)
        result[name]={'metrics':score(cases,predict),'scores':probabilities}
    return result


if __name__=='__main__':print(json.dumps(audit(),ensure_ascii=False,indent=2))
