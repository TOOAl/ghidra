#!/usr/bin/env python3
"""Prepare a label-free copy for a genuinely new independent reviewer.

Separation of files is not itself blinding: the key remains in this repository.
"""
import hashlib
import json
from pathlib import Path
from audit_language_event_evidential_challenge import ROOT,SHA


def packet():
    path=ROOT/'evaluation/language_event_evidential_challenge_v1.json'
    if hashlib.sha256(path.read_bytes()).hexdigest()!=SHA:
        raise ValueError('frozen author source changed')
    cases=json.loads(path.read_text())['cases']
    prompts=[]
    for i,c in enumerate(cases):
        # Neither gold nor the author's attribution/evidence_source is exposed.
        span=c['events'][0]['span']
        prompts.append({'review_id':f'R{i+1:02}', 'utterance':c['utterance'],
                        'target_span':span,
                        'question':'표적 구간이 현재 화자의 직접적인 도움 사건 주장인가, 보고·전언인가, 아니면 문맥상 모호한가? 원문 근거를 적으세요.'})
    return {'schema':'attribution_review_prompts_v1','source_sha256':SHA,
            'warning':'author examples; answer key remains in repository; file separation is not blinding',
            'prompts':prompts}


if __name__=='__main__':
    print(json.dumps(packet(),ensure_ascii=False,indent=2))
