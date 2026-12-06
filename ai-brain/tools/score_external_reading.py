#!/usr/bin/env python3
"""Offline multiple-choice accounting. Never generates answers or verifies semantics.

Inputs, official-key transcription and previously collected predictions are separate
files. File labels are not proof of official origin or actual model execution.
"""
import argparse
import hashlib
import json
from pathlib import Path


def unique(rows, name):
    ids=[row['id'] for row in rows]
    if len(set(ids))!=len(ids): raise ValueError(name+': duplicate IDs')
    return {row['id']:row for row in rows}


def score(inputs, keys, predictions):
    identity=inputs['exam_identity']
    if not identity or keys['exam_identity']!=identity or predictions['exam_identity']!=identity:
        raise ValueError('year/subject/form identity mismatch')
    questions=unique(inputs['items'],'questions')
    answers=unique(keys['items'],'answer key')
    responses=unique(predictions['items'],'predictions')
    if not questions or set(questions)!=set(answers) or not set(responses)<=set(questions):
        raise ValueError('question/key/prediction IDs mismatch or empty inputs')
    passages={row['passage_id'] for row in questions.values()}
    if passages.intersection(inputs.get('passages_used_for_training_or_development',[])):
        raise ValueError('evaluation passage overlaps declared training/development passages')
    rows=[]
    for key,question in questions.items():
        choices=question['choices']
        if set(choices)!={'1','2','3','4','5'} or not all(isinstance(v,str) and v.strip() for v in choices.values()):
            raise ValueError('five explicit choices required')
        expected=answers[key]['choice']
        if expected not in choices: raise ValueError('invalid answer key choice')
        response=responses.get(key)
        choice=response.get('choice') if response else None
        kind=response.get('response_kind') if response else None
        if response is None:
            status='missing'
        elif kind!='model_endpoint_response':
            status='not_model_response'
        elif choice is None:
            status='abstained'
        elif not isinstance(choice,str) or choice not in choices:
            status='invalid_choice'
        else:
            status='correct' if choice==expected else 'wrong'
        rows.append({'id':key,'passage_id':question['passage_id'],'status':status,
                     'expected':expected,'choice':choice,
                     'explanation':response.get('explanation') if response else None,
                     'explanation_semantics_review':'not_automatically_verified'})
    counts={status:sum(row['status']==status for row in rows) for status in
            ('correct','wrong','missing','not_model_response','abstained','invalid_choice')}
    valid=counts['correct']+counts['wrong']
    return {'status':'mechanical_scoring_not_source_or_model_authentication','exam_identity':identity,
            'counts':counts,'total':len(rows),'valid_choice_response_count':valid,
            'correct_fraction_all_items':counts['correct']/len(rows) if valid else None,
            'correct_fraction_valid_choices':counts['correct']/valid if valid else None,
            'items':rows,'limits':['Official source, rights and final key corrections require separate verification',
                                  'Declared passage separation does not rule out pretrained contamination',
                                  'Metadata response_kind is not cryptographic proof of model execution',
                                  'Correct choices do not establish correct reasoning or general understanding']}


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('inputs',type=Path)
    parser.add_argument('keys',type=Path)
    parser.add_argument('predictions',type=Path)
    parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args()
    paths=[args.inputs,args.keys,args.predictions]
    report=score(*(json.loads(p.read_text(encoding='utf-8')) for p in paths))
    report['provenance']={str(p):hashlib.sha256(p.read_bytes()).hexdigest() for p in paths}
    args.output.parent.mkdir(parents=True,exist_ok=True)
    args.output.write_text(json.dumps(report,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
    print(json.dumps(report['counts'],ensure_ascii=False))


if __name__=='__main__':
    main()
