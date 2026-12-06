#!/usr/bin/env python3
"""Prepare all supplied CSAT reading pages and typed answer keys; not model training.

Uses existing PDF extraction, standard library only. Never invents explanations.
All outputs contain exam material and belong under ignored state/external_exams.
"""
import argparse
import hashlib
import json
from pathlib import Path
import re

CIRCLED='①②③④⑤'


def parse_key(text, subject):
    pages=text.split('\n\f\n')
    if len(pages)!=2: raise ValueError('expected odd/even key pages')
    result=[]
    for page,form in zip(pages,('odd','even')):
        if ('홀수' if form=='odd' else '짝수') not in page:
            raise ValueError('key form heading mismatch')
        by_section={}
        # Four table columns; score followed immediately by next question may
        # have no whitespace (e.g. 235③2). Validate each cell by expected ID.
        lines=[line for line in page.splitlines() if re.match(r'^\s*\d+\s*[①②③④⑤]',line)]
        expected_rows=12 if subject=='english' else 17
        if len(lines)!=expected_rows: raise ValueError('unexpected answer table rows')
        for i,line in enumerate(lines,1):
            expected=([i,i+12,i+24]+([i+36] if i<=9 else [])) if subject=='english' else ([i,i+17]+([i+34,i+34] if i<=11 else []))
            remaining=line.strip()
            for col,number in enumerate(expected):
                m=re.match(rf'{number}\s*([①②③④⑤])\s*([23])',remaining)
                if not m: raise ValueError(f'cannot parse {subject} {form} row {i} col {col}: {remaining}')
                remaining=remaining[m.end():].strip()
                section='english' if subject=='english' else ('common' if col<2 else 'speech_writing' if col==2 else 'language_media')
                by_section.setdefault(section,[]).append({'number':number,'choice':str(CIRCLED.index(m[1])+1),'points':int(m[2])})
            if remaining: raise ValueError('unparsed key residue')
        for section,items in by_section.items():
            items.sort(key=lambda item:item['number'])
            expected_ids=list(range(1,46)) if subject=='english' else list(range(1,35)) if section=='common' else list(range(35,46))
            if [item['number'] for item in items]!=expected_ids: raise ValueError('key coverage mismatch')
            result.append({'subject':subject,'form':form,'section':section,'items':items})
    return result


def build(root):
    sources={}
    keys=[]
    pages=[]
    for subject,half in [('english',8),('korean',20)]:
        key=root/f'2026-csat-{subject}-a.pdf.pdf.plain.txt'
        keys.extend(parse_key(key.read_text(),subject))
        source=root/f'2026-csat-{subject}-q.pdf.pdf.plain.txt'
        texts=source.read_text().split('\n\f\n')
        if len(texts)!=2*half: raise ValueError('question page count mismatch')
        sources[source.name]=hashlib.sha256(source.read_bytes()).hexdigest()
        sources[key.name]=hashlib.sha256(key.read_bytes()).hexdigest()
        for index,text in enumerate(texts):
            form='odd' if index<half else 'even'
            local=index%half+1
            # English first two pages include listening. Reading starts at18.
            # Drop listening-only page; trim mixed page conservatively at18.
            if subject=='english' and local==1: continue
            if subject=='english' and local==2:
                marker=re.search(r'(?m)^\s*18\.',text)
                if not marker: raise ValueError('cannot locate reading start')
                text=text[marker.start():]
                # Extraction order may leave late listening questions on this
                # page. Do not silently certify the trimmed content as clean.
            pages.append({'id':f'2026_{subject}_{form}_page_{local}',
                          'subject':subject,'form':form,'pdf_page':index+1,'printed_page':local,
                          'text':text,'split':'study_only_not_holdout',
                          'unit':'physical_page_not_verified_passage',
                          'reading_order_verified':False,
                          'mixed_listening_page_requires_review':subject=='english' and local==2,
                          'explanation':None,'explanation_source':None})
    return {'status':'prepared_not_trained','sources':sources,'pages':pages,'answer_tables':keys,
            'all_supplied_passages_designated_for_study':True,
            'detailed_explanations_received':False,'model_updates':0,
            'limitations':['Page boundaries are not passage boundaries; multi-page context must be reviewed',
                           'Answer tables parsed with structural checks, not independently visually verified',
                           'No detailed solution source; no generated explanation treated as official',
                           'English listening excluded; mixed page remains flagged for review',
                           'Odd/even forms overlap and cannot serve as independent evaluation',
                           'No language-model training or inference performed']}


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('root',type=Path)
    args=parser.parse_args()
    result=build(args.root)
    output=args.root/'study_corpus.json'
    output.write_text(json.dumps(result,ensure_ascii=False,indent=2)+'\n')
    print(json.dumps({'status':result['status'],'page_units':len(result['pages']),
                      'answer_tables':len(result['answer_tables']),
                      'reading_key_entries':sum(sum(i['number']>=18 for i in t['items']) if t['subject']=='english' else len(t['items']) for t in result['answer_tables']),
                      'model_updates':0,'detailed_explanations_received':False},ensure_ascii=False,indent=2))


if __name__=='__main__': main()
