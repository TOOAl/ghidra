#!/usr/bin/env python3
"""Fixed visible-text heuristic audit, not a learned model or semantic certification."""
import hashlib
import json
import re
from collections import Counter, defaultdict
from pathlib import Path

ROOT=Path(__file__).resolve().parents[1]
SOURCE=ROOT/'state/language_understanding/h1a_data_review02/cases.json'
OUTPUT=ROOT/'state/language_understanding/h1a_shortcut_audit01'


def predict(text, question):
    """Consumes only raw text/question; no annotation, names list, scope or split."""
    if '가정' in question:
        match=re.fullmatch(r'(\S+)가 (\S+)를 도우면 종이 울린다\.',text)
    else:
        match=re.fullmatch(r'(\S+)가 (\S+)를 도왔다\.',text)
        if match is None:
            reversed_match=re.fullmatch(r'(\S+)를 (\S+)가 도왔다\.',text)
            passive=re.fullmatch(r'(\S+)는 (\S+)에게 도움을 받았다\.',text)
            match=reversed_match or passive
            if match:
                helper,recipient=match.span(2),match.span(1)
                return list(recipient if ('받은' in question or '받았' in question or '받는' in question) else helper)
    if match is None:
        return None
    return list(match.span(2 if ('받은' in question or '받았' in question or '받는' in question) else 1))


def majority_bound(rows, input_key, target_key):
    """In-sample optimal deterministic classification count; NOT a held-out score."""
    groups=defaultdict(Counter)
    for row in rows:
        groups[input_key(row)][target_key(row)]+=1
    return {'correct_upper_bound':sum(max(counts.values()) for counts in groups.values()),
            'total':len(rows),'distinct_inputs':len(groups),
            'mixed_target_inputs':sum(len(counts)>1 for counts in groups.values())}


def audit(cases):
    report={'status':'author_designed_heuristic_and_in_sample_bounds_not_independent_evaluation',
            'new_training_runs':0,'evaluation_ready':False,'by_split':{}}
    for split in sorted({c['split'] for c in cases}):
        rows=[c for c in cases if c['split']==split]
        predictions=[predict(c['text'],c['question']) for c in rows]
        hits=[p==c['expected_span'] for p,c in zip(predictions,rows)]
        groups=defaultdict(list)
        for c,hit in zip(rows,hits):
            if c['construction']=='conditional_only':
                groups[c['parent_case_id']].append(hit)
        report['by_split'][split]={
            'question_only_answerability_in_sample_bound':majority_bound(rows,lambda c:c['question'],lambda c:c['expected_span'] is not None),
            'text_only_span_in_sample_bound':majority_bound(rows,lambda c:c['text'],lambda c:tuple(c['expected_span']) if c['expected_span'] is not None else None),
            'raw_template_rule':{'correct':sum(hits),'total':len(rows),
                'answerable_correct':sum(h for h,c in zip(hits,rows) if c['expected_span'] is not None),
                'answerable_total':sum(c['expected_span'] is not None for c in rows),
                'conditional_pairs_both_correct':sum(len(v)==2 and all(v) for v in groups.values()),
                'conditional_pairs':len(groups)}}
    return report


def main():
    cases=json.loads(SOURCE.read_text())
    OUTPUT.mkdir(parents=True,exist_ok=True)
    report=audit(cases)
    report['source_sha256']=hashlib.sha256(SOURCE.read_bytes()).hexdigest()
    report['auditor_sha256']=hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    (OUTPUT/'observations.json').write_text(json.dumps(report,ensure_ascii=False,indent=2)+'\n')
    print(json.dumps(report,ensure_ascii=False,indent=2))


if __name__=='__main__':main()
