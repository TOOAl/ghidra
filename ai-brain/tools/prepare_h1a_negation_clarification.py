#!/usr/bin/env python3
"""Small author-proposed clarification study, not a replacement answer key."""
import hashlib
import json
from pathlib import Path
from prepare_h1a_semantic_review import build_packet, validate_responses

ROOT=Path(__file__).resolve().parents[1]
OUTPUT=ROOT/'state/language_understanding/h1a_negation_clarification01'
QUESTIONS={
    'positive':{'helper':'글이 조건 없이 긍정한 ‘돕다’ 관계의 주체는 누구인가요?',
                'recipient':'글이 조건 없이 긍정한 ‘돕다’ 관계의 대상은 누구인가요?'},
    'negative':{'helper':'글에서 부정한 ‘돕다’ 관계의 주체는 누구인가요?',
                'recipient':'글에서 부정한 ‘돕다’ 관계의 대상은 누구인가요?'},
    'conditional':{'helper':'글의 조건절 안에서 ‘돕다’ 관계의 주체는 누구인가요?',
                   'recipient':'글의 조건절 안에서 ‘돕다’ 관계의 대상은 누구인가요?'}}


def build_cases():
    clauses={'positive':('민수가 지수를 도왔다.',('민수','지수')),
             'negative':('나래가 민수를 돕지 않았다.',('나래','민수')),
             'conditional':('지수가 나래를 도우면 종이 울린다.',('지수','나래'))}
    docs=[('positive_only',['positive']),('negative_only',['negative']),
          ('conditional_only',['conditional']),('mixed',['conditional','negative','positive'])]
    cases=[]
    for did,scopes in docs:
        text=' '.join(clauses[s][0] for s in scopes)
        for scope,questions in QUESTIONS.items():
            for role,index in [('helper',0),('recipient',1)]:
                name=clauses[scope][1][index] if scope in scopes else None
                offset=sum(len(clauses[s][0])+1 for s in scopes[:scopes.index(scope)]) if scope in scopes else None
                start=offset+clauses[scope][0].index(name) if name is not None else None
                cases.append({'case_id':f'N_{did}_{scope}_{role}',
                    'document_id':did,'question_scope':scope,'query_role':role,
                    'text':text,'question':questions[role],
                    'expected_span':None if start is None else [start,start+len(name)],
                    'answer_text':name,
                    'evidence_clause_span':None if offset is None else [offset,offset+len(clauses[scope][0])],
                    'source_kind':'assistant_authored_clarification_proposal',
                    'assumptions':['문장의 관계 논항을 묻는다. 관계가 현실에서 성립했다는 확인은 묻지 않는다.',
                        '부정된 관계에도 언어적으로 언급된 주체와 대상이 있다.',
                        '요청 범위의 관계가 원문에 없을 때만 이 초안의 NULL 후보로 둔다.',
                        '주체/대상이라는 용어가 실제 검토자에게 명료한지는 미확인이다.'],
                    'review_status':'author_proposal_pending_independent_review',
                    'evaluation_ready':False,'training_authorized':False})
    return cases


def main():
    OUTPUT.mkdir(parents=True,exist_ok=True)
    cases=build_cases();prompts,keys,responses=build_packet(cases)
    for name,obj in [('cases.json',cases),('prompts.json',prompts),('author_key.json',keys),
                     ('responses_template.json',responses),('validation.json',validate_responses(prompts,responses))]:
        (OUTPUT/name).write_text(json.dumps(obj,ensure_ascii=False,indent=2)+'\n')
    old=ROOT/'state/language_understanding/h1a_contrast_review01/cases.json'
    report={'status':'clarification_proposal_not_relabeling_or_certification','rows':len(cases),
            'documents':4,'independent_reviews_completed':0,'new_training_runs':0,
            'unchanged_original_sha256':hashlib.sha256(old.read_bytes()).hexdigest(),
            'source_sha256':{str(p.relative_to(ROOT)):hashlib.sha256(p.read_bytes()).hexdigest() for p in
                             [Path(__file__),ROOT/'tools/prepare_h1a_semantic_review.py']},
            'file_sha256':{n:hashlib.sha256((OUTPUT/n).read_bytes()).hexdigest() for n in
                           ['cases.json','prompts.json','author_key.json','responses_template.json','validation.json']}}
    (OUTPUT/'manifest.json').write_text(json.dumps(report,indent=2)+'\n')
    print(json.dumps(report,indent=2))


if __name__=='__main__':main()
