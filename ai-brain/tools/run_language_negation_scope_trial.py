#!/usr/bin/env python3
"""Bounded, explicit development-only paired trial; no operational install."""
import argparse
import hashlib
import json
import sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from brain_engine.language_situation_student import SituationSlotStudent
from brain_engine.language_negation_scope_trial import RightNeighborEvidenceStudent
from run_language_situation_student_dev import training_rows
from run_language_situation_pointer_dev import score, SOURCE_SHA
from audit_language_negation_scope_dev import SUITE_SHA


def rows():
    basic=[dict(row,evidence=row['utterance'].split()[0]) for row in training_rows()]
    contrast=[]
    for excluded,chosen,slot in (('내가','네가','listener'),('네가','내가','speaker')):
        for recipient in ('동료를','선배를'):
            for ending,state in (('도왔다.','affirmed'),('돕지 않았다.','denied')):
                contrast.append({'utterance':f'{excluded} 아니라 {chosen} {recipient} {ending}',
                                 'evidence':chosen,'slot':slot,'state':state})
    return basic+contrast


def run():
    suite=ROOT/'evaluation/language_negation_scope_dev_v1.json'
    source_path=ROOT/'state/language_understanding/principle_trials/context_student_seed7_v3/student.npz'
    for path,expected in ((suite,SUITE_SHA),(source_path,SOURCE_SHA)):
        if hashlib.sha256(path.read_bytes()).hexdigest()!=expected:
            raise ValueError('predeclared evaluation or source changed')
    cases=json.loads(suite.read_text())['cases']
    source=SituationSlotStudent.load_development(source_path)
    data=rows()
    models={}
    report={'origin':'authored_exposed_development_not_independent',
            'suite_sha256':SUITE_SHA,'source_sha256':SOURCE_SHA,
            'training_rows':len(data),'training_rows_sha256':hashlib.sha256(json.dumps(data,ensure_ascii=False,sort_keys=True).encode()).hexdigest(),
            'updates':400,'model_installed':False}
    for name,flag in (('token_control',False),('right_neighbor',True)):
        model=RightNeighborEvidenceStudent(source,flag)
        model.fit(data)
        models[name]=model
        report[name]=score(cases,model.predict)
    return report


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--execute-development-only',action='store_true')
    args=parser.parse_args()
    if not args.execute_development_only:
        print('prepared_not_executed: 20 authored training utterances; 400 updates; no install')
    else:
        print(json.dumps(run(),ensure_ascii=False,indent=2))
