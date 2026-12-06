#!/usr/bin/env python3
"""Explicit authored slot-learning pilot; not integrated into the operating brain."""
import argparse
import hashlib
import json
import sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from brain_engine.language_context_recognition import load_context_suite
from brain_engine.language_situation_student import SituationSlotStudent


def training_rows():
    rows=[]
    for mention,slot in [('내가','speaker'),('네가','listener')]:
        for recipient in ('동료를','선배를'):
            for ending,state in [('도왔다.','affirmed'),('돕지 않았다.','denied'),
                                  ('도우면 좋겠다.','conditional')]:
                rows.append({'utterance':f'{mention} {recipient} {ending}',
                             'slot':slot,'state':state})
    return rows


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--execute-development-only',action='store_true')
    parser.add_argument('--output',type=Path,help='new directory for local development receipt')
    args=parser.parse_args()
    if not args.execute_development_only:
        print('prepared_not_executed: 12 authored rows, 400 full-batch updates; no model install')
        return
    suite=load_context_suite(ROOT/'evaluation/language_context_recognition_dev_v1.json')
    train=training_rows()
    student=SituationSlotStudent()
    student.fit(train)
    result=[]
    for c in suite['cases']:
        p=student.predict(c['utterance'],c['situation_claims'])
        result.append({'id':c['id'],'status':p['status'], 'referent':p['referent'],
                       'slot':p['slot'],'state':p['state'],
                       'reference_correct':p['referent']==c['gold']['helper_referent'],
                       'state_correct':p['state']==c['gold']['state'],
                       'world_event_claimed':p['actual_help_occurred'] is not None})
    report={'origin':'authored_exposed_development_not_independent',
                      'learned_parameters':True,'model_input':'utterance_plus_typed_situation_claims',
                      'training_rows':len(train),'updates':student.updates,
                      'feature_size':student.size,'optimizer':'full_batch_gradient_descent_rate_3',
                      'answered':sum(x['status']=='answered' for x in result),
                      'held':sum(x['status']=='held' for x in result),
                      'wrong_given_answered':sum(x['status']=='answered' and not
                          (x['reference_correct'] and x['state_correct']) for x in result),
                      'total':len(result),'reference_correct':sum(x['reference_correct'] for x in result),
                      'state_correct':sum(x['state_correct'] for x in result),
                      'joint_correct':sum(x['reference_correct'] and x['state_correct'] for x in result),
                      'model_installed':False,'rows':result}
    if args.output is not None:
        args.output.mkdir(parents=True,exist_ok=False)
        snapshot=args.output/'student.npz'
        student.save_development(snapshot)
        loaded=SituationSlotStudent.load_development(snapshot)
        if [loaded.predict(c['utterance'],c['situation_claims']) for c in suite['cases']] !=\
                [student.predict(c['utterance'],c['situation_claims']) for c in suite['cases']]:
            raise ValueError('reloaded student does not replay all predictions')
        report['snapshot_sha256']=hashlib.sha256(snapshot.read_bytes()).hexdigest()
        report['reloaded_replay']=True
        report['training_rows_sha256']=hashlib.sha256(json.dumps(train,ensure_ascii=False,
            sort_keys=True).encode('utf-8')).hexdigest()
        (args.output/'result.json').write_text(json.dumps(report,ensure_ascii=False,indent=2)+'\n')
    print(json.dumps(report,ensure_ascii=False,indent=2))


if __name__=='__main__':main()
