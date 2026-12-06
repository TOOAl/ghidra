#!/usr/bin/env python3
"""Validate structure of a separate reviewer response, never certify meaning."""
import hashlib
import json
from pathlib import Path

ROOT=Path(__file__).resolve().parents[1]
PROMPTS=ROOT/'evaluation/language_event_attribution_review_prompts_v1.json'
PROMPTS_SHA='315e5c7a90a0f6cfa124098e34352cf2894a84a4ba7690285e6d5d5e022ec3e1'
LABELS={'pending','direct','reported','ambiguous','unknown'}


def make_template():
    if hashlib.sha256(PROMPTS.read_bytes()).hexdigest()!=PROMPTS_SHA:
        raise ValueError('review prompt inventory changed')
    prompts=json.loads(PROMPTS.read_text())['prompts']
    return {'schema':'attribution_review_responses_v1','source_sha256':PROMPTS_SHA,
            'prior_exposure':'unanswered','responses':[{'review_id':p['review_id'],
            'label':'pending','evidence_span':None,'reason':''} for p in prompts]}


def validate(response):
    template=make_template()
    if not isinstance(response,dict) or set(response)!=set(template) or response['schema']!=template['schema'] or response['source_sha256']!=PROMPTS_SHA:
        raise ValueError('review response contract mismatch')
    if response['prior_exposure'] not in ('unanswered','yes','no','unsure'):
        raise ValueError('prior exposure must be recorded')
    rows=response['responses']
    prompts=json.loads(PROMPTS.read_text())['prompts']
    if not isinstance(rows,list) or len(rows)!=len(prompts) or [r.get('review_id') for r in rows if isinstance(r,dict)]!=[p['review_id'] for p in prompts]:
        raise ValueError('response inventory or order mismatch')
    finished=0
    for row,prompt in zip(rows,prompts):
        if set(row)!={'review_id','label','evidence_span','reason'} or row['label'] not in LABELS:
            raise ValueError('malformed review row')
        if row['label']=='pending':
            if row['evidence_span'] is not None or row['reason']!='':
                raise ValueError('pending response cannot contain a verdict')
            continue
        finished+=1
        span=row['evidence_span']
        if (not isinstance(span,list) or len(span)!=2 or any(type(x) is not int for x in span) or
                not 0<=span[0]<span[1]<=len(prompt['utterance']) or
                not isinstance(row['reason'],str) or not row['reason'].strip()):
            raise ValueError('completed review requires bounded evidence and reason')
    return {'complete':finished==len(prompts) and response['prior_exposure']!='unanswered',
            'reviewed':finished,'total':len(prompts),
            'independence_verified':False,'semantic_certified':False,
            'training_authorized':False}


if __name__=='__main__':
    import argparse
    parser=argparse.ArgumentParser()
    parser.add_argument('response',nargs='?')
    args=parser.parse_args()
    if args.response:
        print(json.dumps(validate(json.loads(Path(args.response).read_text())),ensure_ascii=False))
    else:
        print(json.dumps(make_template(),ensure_ascii=False,indent=2))
