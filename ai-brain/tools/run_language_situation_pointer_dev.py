#!/usr/bin/env python3
"""Explicit authored developmental pointer comparison; never installs weights."""
import argparse
import hashlib
import json
import sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from brain_engine.language_situation_student import SituationSlotStudent
from brain_engine.language_situation_pointer import TokenEvidenceStudent
from run_language_situation_student_dev import training_rows

SUITE_SHA='59cb7a09c3d052da635c2012b8196aeef1c5d8cb9ef1b8ea2fd1201bd7e54209'
SOURCE_SHA='19b9117c62eb457e77b2e9dc1c71b7887653377c4137c4ca532fd9c6ab4ffe54'


def score(cases,predict):
    rows=[]
    for c in cases:
        p=predict(c['utterance'],c['claims'])
        gold=c['gold']
        correct=(gold['answerable'] and p['status']=='answered' and
                 p['referent']==gold['referent'] and p['state']==gold['state'] and
                 p['actual_help_occurred'] is None)
        rows.append({'id':c['id'],'family':c['family'],'answerable':gold['answerable'],
                     'status':p['status'],'referent':p['referent'],'state':p['state'],
                     'joint_correct':bool(correct),
                     'unsupported_assertion':p['status']=='answered' and not gold['answerable'],
                     'world_event_assertion':p['actual_help_occurred'] is not None,
                     'reason':p.get('reason')})
    return {'total':len(rows),'answered':sum(x['status']=='answered' for x in rows),
            'held':sum(x['status']=='held' for x in rows),
            'wrong_given_answered':sum(x['status']=='answered' and not x['joint_correct'] for x in rows),
            'joint_correct':sum(x['joint_correct'] for x in rows),
            'answerable_but_held':sum(x['answerable'] and x['status']=='held' for x in rows),
            'unsupported_assertions':sum(x['unsupported_assertion'] for x in rows),
            'world_event_assertions':sum(x['world_event_assertion'] for x in rows),'rows':rows}


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--execute-development-only',action='store_true')
    parser.add_argument('--output',type=Path,help='new directory for development artifacts')
    args=parser.parse_args()
    if not args.execute_development_only:
        print('prepared_not_executed: token pointer 400 updates on 12 authored utterances')
        return
    suite=ROOT/'evaluation/language_situation_pointer_dev_v1.json'
    snapshot=ROOT/'state/language_understanding/principle_trials/context_student_seed7_v3/student.npz'
    if hashlib.sha256(suite.read_bytes()).hexdigest()!=SUITE_SHA or\
            hashlib.sha256(snapshot.read_bytes()).hexdigest()!=SOURCE_SHA:
        raise SystemExit('predeclared suite or source checkpoint changed')
    data=json.loads(suite.read_text())
    if data['schema']!='language_situation_pointer_dev_v1' or len(data['cases'])!=9 or\
            len({c['id'] for c in data['cases']})!=9:
        raise ValueError('invalid authored suite')
    source=SituationSlotStudent.load_development(snapshot)
    candidate=TokenEvidenceStudent(source)
    candidate.fit(training_rows())
    report={'origin':'authored_development_exposed_not_independent',
                      'suite_sha256':SUITE_SHA,'source_sha256':SOURCE_SHA,
                      'pointer_updates':candidate.updates,'model_installed':False,
                      'baseline':score(data['cases'],source.predict),
                      'candidate':score(data['cases'],candidate.predict)}
    if args.output is not None:
        args.output.mkdir(parents=True,exist_ok=False)
        path=args.output/'pointer.npz'
        candidate.save_development(path)
        replay=TokenEvidenceStudent.load_development(path,source)
        if [replay.predict(c['utterance'],c['claims']) for c in data['cases']] !=\
                [candidate.predict(c['utterance'],c['claims']) for c in data['cases']]:
            raise ValueError('pointer snapshot failed prediction replay')
        report['pointer_sha256']=hashlib.sha256(path.read_bytes()).hexdigest()
        report['prediction_replayed']=True
        (args.output/'result.json').write_text(json.dumps(report,ensure_ascii=False,indent=2)+'\n')
    print(json.dumps(report,ensure_ascii=False,indent=2))


if __name__=='__main__':main()
