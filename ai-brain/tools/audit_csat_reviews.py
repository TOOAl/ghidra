#!/usr/bin/env python3
"""Check draft study notes against source text and keys, not their semantics."""
import argparse
import json
from pathlib import Path
import re


def normalize(text):
    return re.sub(r'\s+','',text)


def audit(corpus, reviews):
    keys={(t['subject'],t['form'],t['section'],i['number']):i['choice']
          for t in corpus['answer_tables'] for i in t['items']}
    pages={p['id']:p for p in corpus['pages']}
    seen=set(); rows=[]
    for review in reviews:
        identity=(review['subject'],review['form'],review['section'],review['number'])
        if identity in seen: raise ValueError('duplicate review')
        seen.add(identity)
        source=[pages[i] for i in review['source_pages']]
        if not source or any((p['subject'],p['form'])!=identity[:2] for p in source):
            raise ValueError('source identity mismatch')
        if review['author_kind']!='assistant_draft' or review['semantic_approval']!='pending':
            raise ValueError('draft audit cannot certify semantics')
        evidence=''.join(normalize(p['text']) for p in source)
        if not review['evidence_quotes'] or any(not normalize(q) or normalize(q) not in evidence for q in review['evidence_quotes']):
            raise ValueError('quotation not found')
        expected=keys[identity]
        rows.append({'identity':identity,'choice_matches_supplied_key':review['choice']==expected,
                     'quotations_present':True,'semantic_validity':'unverified',
                     'external_explanation_verified':False})
    return {'status':'source_anchor_check_only','review_count':len(rows),'model_updates':0,'rows':rows}


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('root',type=Path)
    parser.add_argument('--reviews',type=Path,help='Review JSON path; default batch01 under root')
    parser.add_argument('--output',type=Path,help='Audit output path; default derived from review filename')
    args=parser.parse_args()
    corpus=json.loads((args.root/'study_corpus.json').read_text())
    review_path=args.reviews or args.root/'review_batch_01.json'
    output=args.output or review_path.with_name(review_path.stem+'_audit.json')
    if output.resolve() in (review_path.resolve(),(args.root/'study_corpus.json').resolve()):
        parser.error('audit output must not overwrite reviews or corpus')
    reviews=json.loads(review_path.read_text())
    result=audit(corpus,reviews)
    output.write_text(json.dumps(result,ensure_ascii=False,indent=2)+'\n')
    print(json.dumps(result,ensure_ascii=False,indent=2))


if __name__=='__main__': main()
