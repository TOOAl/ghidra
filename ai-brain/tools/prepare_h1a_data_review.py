#!/usr/bin/env python3
"""Author inspectable Korean pilot candidates; never starts model training."""
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUTPUT = ROOT / 'state/language_understanding/h1a_data_review01'
QUESTIONS = {
    'old': {'helper': '도움을 준 사람은 누구인가요?', 'recipient': '도움을 받은 사람은 누구인가요?'},
    'new': {'helper': '누가 도움을 주었나요?', 'recipient': '누가 도움을 받았나요?'}}


def build_cases():
    families = [('F01', '민수', '지수', 'train_candidate'),
                ('F02', '나래', '유나', 'train_candidate'),
                ('F03', '수아', '지호', 'observed_development_names'),
                ('F04', '예나', '주호', 'observed_development_order')]
    cases = []
    for fid, a, b, split in families:
        # Names end in vowels; no Korean particle rules are supplied to a model.
        documents = []
        for direction, helper, recipient in [('ab', a, b), ('ba', b, a)]:
            if split == 'observed_development_order':
                active = f'{recipient}를 {helper}가 도왔다.'
            else:
                active = f'{helper}가 {recipient}를 도왔다.'
            documents += [(direction + '_active', 'active', active, helper, recipient),
                          (direction + '_passive', 'receive_help', f'{recipient}는 {helper}에게 도움을 받았다.', helper, recipient)]
        documents += [('no_event', 'location_only', f'{a}와 {b}는 도서관에 있었다.', None, None),
                      ('conditional', 'conditional_only', f'{a}가 {b}를 도우면 종이 울린다.', None, None)]
        variants = ['old'] if split == 'train_candidate' else ['old', 'new']
        for did, construction, text, helper, recipient in documents:
            for variant in variants:
                for role, question in QUESTIONS[variant].items():
                    answer = helper if role == 'helper' else recipient
                    span = None if answer is None else [text.index(answer), text.index(answer) + len(answer)]
                    cases.append(dict(case_id=f'{fid}_{did}_{variant}_{role}', family_id=fid,
                                      document_id=f'{fid}_{did}', split=split, construction=construction,
                                      question_variant=variant, query_role=role, text=text, question=question,
                                      expected_span=span, answer_text=answer,
                                      entity_spans=[dict(name=n, start=text.index(n), end=text.index(n)+len(n)) for n in (a,b)],
                                      source_kind='assistant_authored_synthetic_development',
                                      source_reference='synthetic:h1a_data_review01/' + fid,
                                      review_status='assistant_draft_pending_independent_semantic_review',
                                      evaluation_ready=False,
                                      exposure_history=['case, annotation and split authored and inspected together; not blind'],
                                      null_semantics='No asserted help event supports either requested participant; not denial of real events.',
                                      assumptions=['원문만을 근거로 삼고 실제 도움 사건을 추가로 가정하지 않는다.',
                                                   '받은 도움의 제공자와 수혜자를 구분하며 이름 뒤 조사는 답 구간에서 제외한다.']))
    return cases


def public_input(case):
    return {'text': case['text'], 'question': case['question']}


def shortcut_audit(cases):
    result = {}
    for split in sorted({c['split'] for c in cases}):
        rows = [c for c in cases if c['split'] == split]
        scores = {}
        for mode in ('always_null', 'always_first_name', 'always_last_name', 'question_keyed_position'):
            correct = 0
            answerable_correct = 0
            for case in rows:
                names = sorted(case['entity_spans'], key=lambda e:e['start'])
                if mode == 'always_null':
                    prediction = None
                else:
                    pick = -1 if mode == 'always_last_name' else 0
                    if mode == 'question_keyed_position':
                        # Handwritten mapping of visible question strings; not a learned baseline.
                        recipient_questions = {q['recipient'] for q in QUESTIONS.values()}
                        pick = -1 if case['question'] in recipient_questions else 0
                    prediction = [names[pick]['start'], names[pick]['end']]
                hit = prediction == case['expected_span']
                correct += hit
                answerable_correct += hit and case['expected_span'] is not None
            scores[mode] = {'correct': correct, 'total':len(rows),
                            'answerable_correct':answerable_correct,
                            'answerable_total':sum(c['expected_span'] is not None for c in rows)}
        result[split] = scores
    return result


def main():
    OUTPUT.mkdir(parents=True, exist_ok=True)
    cases = build_cases()
    (OUTPUT / 'cases.json').write_text(json.dumps(cases,ensure_ascii=False,indent=2)+'\n')
    (OUTPUT / 'shortcut_audit.json').write_text(json.dumps(shortcut_audit(cases),ensure_ascii=False,indent=2)+'\n')
    manifest = dict(status='draft_not_training_authorization', case_count=len(cases), document_count=len({c['document_id'] for c in cases}),
                    family_count=4, semantic_review='not_independent', new_training_runs=0,
                    generator_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                    cases_sha256=hashlib.sha256((OUTPUT/'cases.json').read_bytes()).hexdigest())
    (OUTPUT / 'manifest.json').write_text(json.dumps(manifest,ensure_ascii=False,indent=2)+'\n')
    print(json.dumps(manifest,ensure_ascii=False,indent=2))
    print(json.dumps(shortcut_audit(cases),ensure_ascii=False,indent=2))


if __name__ == '__main__':
    main()
