#!/usr/bin/env python3
"""Author-reviewed contrast candidates, never training or semantic certification."""
import hashlib
import json
from pathlib import Path
from prepare_h1a_scope_revision import QUESTIONS

ROOT=Path(__file__).resolve().parents[1]
OUTPUT=ROOT/'state/language_understanding/h1a_contrast_review01'


def build_cases():
    cases=[]
    for fid,(a,b,c) in enumerate([('민수','지수','나래'),('유나','수아','지호'),
                                ('예나','주호','하루'),('보라','다희','재우')],1):
        cond=f'{a}가 {b}를 도우면 종이 울린다.'
        docs=[('active',f'{a}가 {b}를 도왔다.',(a,b),None),
              ('paraphrase',f'{a}가 {b}를 도와주었다.',(a,b),None),
              ('passive',f'{b}는 {a}에게 도움을 받았다.',(a,b),None),
              ('negated',f'{a}가 {b}를 돕지 않았다.',None,None),
              ('location',f'{a}와 {b}는 도서관에 있었다.',None,None),
              ('conditional',cond,None,(a,b)),
              ('mixed',cond+f' 한편 {c}가 {a}를 도왔다.',(c,a),(a,b)),
              ('mixed_paraphrase',cond+f' 한편 {a}는 {c}에게 도움을 받았다.',(c,a),(a,b))]
        for kind,text,asserted,assumed in docs:
            for scope,roles in [('asserted_event',asserted),('conditional_role',assumed)]:
                for role,index in [('helper',0),('recipient',1)]:
                    name=None if roles is None else roles[index]
                    # Restrict evidence to the relevant clause, including repeated names.
                    clause_start=text.index(' 한편 ')+len(' 한편 ') if kind.startswith('mixed') and scope=='asserted_event' else 0
                    clause_end=text.index(' 한편 ') if kind.startswith('mixed') and scope=='conditional_role' else len(text)
                    start=None if name is None else text.index(name,clause_start,clause_end)
                    cases.append({'case_id':f'C{fid:02}_{kind}_{scope}_{role}',
                        'family_id':f'C{fid:02}','document_id':f'C{fid:02}_{kind}',
                        'construction':kind,'text':text,'question':QUESTIONS[scope]['old'][role],
                        'question_scope':scope,'query_role':role,
                        'expected_span':None if name is None else [start,start+len(name)],
                        'answer_text':name,
                        'evidence_clause_span':None if name is None else [clause_start,clause_end],
                        'review_status':'author_draft_pending_independent_semantic_review',
                        'source_kind':'assistant_authored_synthetic_development',
                        'exposure_history':['templates, targets and diagnostics authored together; not blind'],
                        'split':'review_only_no_training_or_independent_evaluation',
                        'evaluation_ready':False,'training_authorized':False,
                        'null_semantics':'No positively supported participant in requested scope; not world falsity.',
                        'assumptions':['글 내부의 긍정적 사건 서술과 조건절의 가정 역할을 구별한다.',
                                       '부정문은 긍정 도움 사건의 참여자 답을 지지하지 않는 것으로 이 초안에서 정한다.',
                                       '부정된 명제의 논항은 해석 가능하지만 이 질문은 그 논항 자체를 묻지 않는다.',
                                       '현실 사건의 진위와 이름의 실제 지시 대상은 검증하지 않는다.']})
    return cases


def main():
    OUTPUT.mkdir(parents=True,exist_ok=True)
    cases=build_cases()
    target=OUTPUT/'cases.json'
    target.write_text(json.dumps(cases,ensure_ascii=False,indent=2)+'\n')
    manifest={'status':'contrast_draft_not_semantic_certification','rows':len(cases),
        'documents':len({c['document_id'] for c in cases}),
        'source_sha256':{str(p.relative_to(ROOT)):hashlib.sha256(p.read_bytes()).hexdigest() for p in
          [Path(__file__),ROOT/'tools/prepare_h1a_scope_revision.py',ROOT/'state/language_understanding/h1a_data_review02/cases.json']},
        'cases_sha256':hashlib.sha256(target.read_bytes()).hexdigest(),
        'independent_review':False,'evaluation_ready':False,'training_authorized':False,'new_training_runs':0}
    (OUTPUT/'manifest.json').write_text(json.dumps(manifest,ensure_ascii=False,indent=2)+'\n')
    from audit_h1a_shortcuts import predict, majority_bound
    diagnostics={'status':'fixed_prior_rule_on_author_designed_counterexamples_not_model_evaluation',
                 'by_construction':{},
                 'question_only_answerability_in_sample_bound':majority_bound(cases,lambda c:c['question'],lambda c:c['expected_span'] is not None)}
    for kind in sorted({c['construction'] for c in cases}):
        rows=[c for c in cases if c['construction']==kind]
        positive=[c for c in rows if c['expected_span'] is not None]
        diagnostics['by_construction'][kind]={
            'correct':sum(predict(c['text'],c['question'])==c['expected_span'] for c in rows),
            'total':len(rows),'answerable_correct':sum(predict(c['text'],c['question'])==c['expected_span'] for c in positive),
            'answerable_total':len(positive)}
    diagnostics['auditor_sha256']=hashlib.sha256((ROOT/'tools/audit_h1a_shortcuts.py').read_bytes()).hexdigest()
    (OUTPUT/'diagnostics.json').write_text(json.dumps(diagnostics,ensure_ascii=False,indent=2)+'\n')
    print(json.dumps(manifest,indent=2))
    print(json.dumps(diagnostics,indent=2))


if __name__=='__main__':main()
