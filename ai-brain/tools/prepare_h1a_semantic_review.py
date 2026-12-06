#!/usr/bin/env python3
"""Prepare unannotated review prompts and separate author proposals; no certification."""
import hashlib
import json
from pathlib import Path

ROOT=Path(__file__).resolve().parents[1]
SOURCE=ROOT/'state/language_understanding/h1a_contrast_review01/cases.json'
OUTPUT=ROOT/'state/language_understanding/h1a_semantic_review01'
VERDICTS={'pending','accept','revise','ambiguous','reject'}


def build_packet(cases):
    prompts=[];keys=[];responses=[]
    for i,c in enumerate(cases,1):
        rid=f'R{i:04}'
        prompts.append({'review_id':rid,'text':c['text'],'question':c['question']})
        keys.append({'review_id':rid,'case_id':c['case_id'],'author_span':c['expected_span'],
                     'author_answer':c['answer_text'],'author_assumptions':c['assumptions']})
        responses.append({'review_id':rid,'verdict':'pending','proposed_span':None,
                          'rationale':'','alternative_question':'','alternative_interpretation':''})
    return prompts,keys,{'reviewer_label':'','independence_statement':'','responses':responses}


def validate_responses(prompts,review):
    """Structural checks only. A complete response is not truth or independence proof."""
    prompt_map={p['review_id']:p for p in prompts}
    rows=review.get('responses',[])
    if len(prompt_map)!=len(prompts):raise ValueError('duplicate prompt id')
    ids=[r['review_id'] for r in rows]
    if len(ids)!=len(set(ids)) or set(ids)!=set(prompt_map):raise ValueError('response ids must match prompts exactly')
    counts={v:0 for v in sorted(VERDICTS)}
    for r in rows:
        verdict=r['verdict']
        if verdict not in VERDICTS:raise ValueError('unknown verdict')
        counts[verdict]+=1
        span=r['proposed_span']
        if span is not None:
            if not isinstance(span,list) or len(span)!=2 or any(type(x) is not int for x in span):
                raise ValueError('span must be two integer codepoint offsets')
            a,b=span
            if not 0<=a<b<=len(prompt_map[r['review_id']]['text']):raise ValueError('span out of range')
        for field in ['rationale','alternative_question','alternative_interpretation']:
            if not isinstance(r[field],str):raise ValueError('review notes must be strings')
        if verdict=='pending':
            if span is not None or any(r[f].strip() for f in ['rationale','alternative_question','alternative_interpretation']):
                raise ValueError('pending review must not conceal a populated judgment')
        elif not r['rationale'].strip():raise ValueError('completed judgment requires rationale')
        if verdict=='ambiguous' and not r['alternative_interpretation'].strip():
            raise ValueError('ambiguity requires a concrete alternative interpretation')
    complete=counts['pending']==0
    if complete and (not review.get('reviewer_label','').strip() or not review.get('independence_statement','').strip()):
        raise ValueError('complete review requires reviewer provenance statements')
    return {'status':'structural_validation_only','counts':counts,'complete':complete,
            'independence_verified':False,'semantic_certified':False,
            'evaluation_ready':False,'training_authorized':False}


def main():
    import argparse
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--responses',type=Path,help='Validate a filled response file without overwriting the packet')
    args=parser.parse_args()
    if args.responses is not None:
        prompts=json.loads((OUTPUT/'prompts.json').read_text())
        print(json.dumps(validate_responses(prompts,json.loads(args.responses.read_text())),ensure_ascii=False,indent=2))
        return
    OUTPUT.mkdir(parents=True,exist_ok=True)
    cases=json.loads(SOURCE.read_text())
    prompts,keys,responses=build_packet(cases)
    for name,obj in [('prompts.json',prompts),('author_key.json',keys),('responses_template.json',responses),
                     ('validation.json',validate_responses(prompts,responses))]:
        (OUTPUT/name).write_text(json.dumps(obj,ensure_ascii=False,indent=2)+'\n')
    manifest={'status':'unreviewed_packet_not_blind_or_independent_certification','prompt_count':len(prompts),
              'source_sha256':hashlib.sha256(SOURCE.read_bytes()).hexdigest(),
              'generator_sha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
              'new_training_runs':0,'reviewers_completed':0,
              'file_sha256':{name:hashlib.sha256((OUTPUT/name).read_bytes()).hexdigest() for name in
                             ['prompts.json','author_key.json','responses_template.json','validation.json']}}
    (OUTPUT/'manifest.json').write_text(json.dumps(manifest,indent=2)+'\n')
    print(json.dumps(manifest,indent=2))


if __name__=='__main__':main()
