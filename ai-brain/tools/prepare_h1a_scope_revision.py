#!/usr/bin/env python3
"""Versioned question-scope revision; preserves v1 and never starts training."""
import copy
import hashlib
import json
from pathlib import Path
from prepare_h1a_data_review import ROOT, build_cases as build_v1

OUTPUT = ROOT / 'state/language_understanding/h1a_data_review02'
QUESTIONS = {
    'asserted_event': {
        'old': {'helper':'글이 실제로 일어났다고 서술한 도움에서, 도움을 준 사람은 누구인가요?',
                'recipient':'글이 실제로 일어났다고 서술한 도움에서, 도움을 받은 사람은 누구인가요?'},
        'new': {'helper':'글에 사실로 제시된 도움 사건에서 누가 도움을 주었나요?',
                'recipient':'글에 사실로 제시된 도움 사건에서 누가 도움을 받았나요?'}},
    'conditional_role': {
        'old': {'helper':'글의 조건절에서 도움을 주는 것으로 가정된 사람은 누구인가요?',
                'recipient':'글의 조건절에서 도움을 받는 것으로 가정된 사람은 누구인가요?'},
        'new': {'helper':'글의 조건이 성립할 때 누가 도움을 주는 것으로 가정되나요?',
                'recipient':'글의 조건이 성립할 때 누가 도움을 받는 것으로 가정되나요?'}}}


def build_cases():
    cases = []
    for old in build_v1():
        for scope in (['asserted_event','conditional_role'] if old['construction']=='conditional_only' else ['asserted_event']):
            case = copy.deepcopy(old)
            case['parent_case_id'] = old['case_id']
            case['case_id'] = 'v2_' + old['case_id'] + '_' + scope
            case['question_scope'] = scope
            case['question'] = QUESTIONS[scope][case['question_variant']][case['query_role']]
            case['source_reference'] = 'synthetic:h1a_data_review02/' + case['family_id']
            case['review_status'] = 'scope_revised_by_author_pending_independent_semantic_review'
            case['exposure_history'] += ['v2 question scope revised before student predictions; paired conditional role targets authored']
            case['assumptions'] = [
                '원문과 질문 범위만 근거로 삼으며 현실의 사건 발생은 검증하지 않는다.',
                '조건절 역할 질문은 가정 안의 참여자를, 사실 서술 질문은 발생했다고 단정된 사건의 참여자를 묻는다.',
                '이름 뒤 조사는 정답 구간에서 제외한다.']
            case['null_semantics'] = 'No source-supported participant for this question scope; neither world falsity nor absence of interpretable conditional roles.'
            if scope == 'conditional_role':
                entity = case['entity_spans'][0 if case['query_role']=='helper' else 1]
                case['expected_span'] = [entity['start'],entity['end']]
                case['answer_text'] = entity['name']
            cases.append(case)
    return cases


def main():
    OUTPUT.mkdir(parents=True,exist_ok=True)
    cases=build_cases()
    (OUTPUT/'cases.json').write_text(json.dumps(cases,ensure_ascii=False,indent=2)+'\n')
    v1=ROOT/'state/language_understanding/h1a_data_review01/cases.json'
    protocol=ROOT/'evaluation/h1a_pilot_draft.json'
    draft=json.loads(protocol.read_text())
    draft.update(version=2,dataset='state/language_understanding/h1a_data_review02/cases.json',
                 supersedes='evaluation/h1a_pilot_draft.json')
    draft['metrics'].append('same_conditional_text_asserted_vs_assumed_question_both_correct')
    draft['forbidden_model_inputs'].append('question_scope')
    (OUTPUT/'pilot_draft.json').write_text(json.dumps(draft,ensure_ascii=False,indent=2)+'\n')
    dependencies=['tools/prepare_h1a_scope_revision.py','tools/prepare_h1a_data_review.py']
    manifest=dict(status='scope_revision_not_semantic_certification_or_training_authorization',
                  cases=len(cases),documents=len({c['document_id'] for c in cases}),
                  source_v1_sha256=hashlib.sha256(v1.read_bytes()).hexdigest(),
                  source_protocol_sha256=hashlib.sha256(protocol.read_bytes()).hexdigest(),
                  code_sha256={p:hashlib.sha256((ROOT/p).read_bytes()).hexdigest() for p in dependencies},
                  cases_sha256=hashlib.sha256((OUTPUT/'cases.json').read_bytes()).hexdigest(),
                  independent_review=False,new_training_runs=0)
    (OUTPUT/'manifest.json').write_text(json.dumps(manifest,ensure_ascii=False,indent=2)+'\n')
    print(json.dumps(manifest,ensure_ascii=False,indent=2))


if __name__=='__main__':main()
