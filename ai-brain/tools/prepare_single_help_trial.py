#!/usr/bin/env python3
"""Generate small authored development trial, never start training."""
import hashlib
import json
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
OUTPUT=ROOT/'state/language_understanding/single_help_trial01'


def build_cases():
    cases=[]
    families=[('민수','지수'),('나래','유나'),('수아','지호'),('예나','주호'),('보라','다희'),('하루','재우')]
    for i,(a,b) in enumerate(families):
        split='train' if i<4 else 'observed_development'
        for direction,(helper,recipient) in enumerate([(a,b),(b,a)]):
            for state in ['affirmed','denied','conditional']:
                base={'affirmed':f'{helper}가 {recipient}를 도왔다.',
                      'denied':f'{helper}가 {recipient}를 돕지 않았다.',
                      'conditional':f'{helper}가 {recipient}를 도우면 종이 울린다.'}[state]
                alternate={'affirmed':f'{recipient}는 {helper}에게 도움을 받았다.',
                           'denied':f'{recipient}를 {helper}가 돕지 않았다.',
                           'conditional':f'{recipient}를 {helper}가 도우면 종이 울린다.'}[state]
                for surface,text in enumerate([base] if split=='train' else [base,alternate]):
                    spans={role:[text.index(name),text.index(name)+len(name)] for role,name in [('helper',helper),('recipient',recipient)]}
                    cases.append({'case_id':f'T{i}_{direction}_{state}_{surface}','family_id':f'T{i}',
                                  'split':split,'surface':surface,'text':text,**spans,'clause_state':state,
                                  'review_status':'author_proposal_not_independently_reviewed',
                                  'evidence_span':[0,len(text)],'semantic_certified':False})
    return cases


def main():
    OUTPUT.mkdir(parents=True,exist_ok=True)
    p=OUTPUT/'cases.json';p.write_text(json.dumps(build_cases(),ensure_ascii=False,indent=2)+'\n')
    m={'status':'exploratory_authored_development_not_independent_evaluation','rows':48,
       'cases_sha256':hashlib.sha256(p.read_bytes()).hexdigest(),
       'generator_sha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),'new_training_runs':0,
       'limitations':['Names and surface patterns overlap earlier inspected material.',
                      'Family disjointness is not blind evaluation.',
                      'Negation and condition retain role targets; labels authored from templates.',
                      'Source-use assumption: newly authored synthetic examples only, no external exam data.']}
    (OUTPUT/'manifest.json').write_text(json.dumps(m,ensure_ascii=False,indent=2)+'\n')
    print(json.dumps(m,ensure_ascii=False,indent=2))


if __name__=='__main__':main()
