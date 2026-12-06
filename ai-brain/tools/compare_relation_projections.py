#!/usr/bin/env python3
"""Finite information-loss witnesses on author-supplied annotations, not an NLP model."""
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUTPUT = ROOT / 'state/language_understanding/relation_projection01'


def examples():
    def event(predicate, agent, patient=None, mode='asserted', time='unspecified'):
        return dict(predicate=predicate, agent=agent, patient=patient, mode=mode, time=time)
    return [
        dict(pair_id='P1', axis='role_swap', relation='different',
             left_text='민수가 지수에게 조언했다.', right_text='지수가 민수에게 조언했다.',
             left=event('advise', 'minsu', 'jisu'), right=event('advise', 'jisu', 'minsu'),
             judgment='조언한 사람을 구별해야 한다. 두 사건이 모두 일어날 수 있으므로 모순이라고 단정하지 않는다.'),
        dict(pair_id='P2', axis='voice_change', relation='same',
             left_text='민수가 지수에게 조언했다.', right_text='지수는 민수에게 조언을 받았다.',
             left=event('advise', 'minsu', 'jisu'), right=event('advise', 'minsu', 'jisu'),
             judgment='선택한 조언 사건의 역할은 보존한다. 문장의 정보 구조까지 동일하다는 뜻은 아니다.'),
        dict(pair_id='P3', axis='assertion_vs_antecedent', relation='different',
             left_text='민수가 잤다.', right_text='민수가 잤다면 지수는 산책했다.',
             left=event('sleep', 'minsu'), right=event('sleep', 'minsu', mode='conditional_antecedent'),
             judgment='선택한 수면 명제를 사실로 주장했는지 조건의 선행절로 제시했는지 구별한다. 전체 조건문 표현은 이 예의 대상이 아니다.'),
        dict(pair_id='P4', axis='target_time', relation='different',
             left_text='민수는 금요일 10시에 승인을 보유했다.', right_text='민수는 금요일 11시에 승인을 보유했다.',
             left=event('hold_approval', 'minsu', time='Friday_10:00'), right=event('hold_approval', 'minsu', time='Friday_11:00'),
             judgment='대상 시점은 다르다. 두 진술이 모두 참일 수 있으며 이 쌍만으로 승인 취소나 시간 간 지속성을 추론하지 않는다.'),
    ]


def project(annotation, candidate):
    if candidate == 'unordered_content':
        # Bag of supplied content symbols, NOT bag-of-words tokenization of Korean.
        return sorted([annotation['predicate'], annotation['agent']] +
                      ([annotation['patient']] if annotation['patient'] is not None else []))
    roles = [annotation['predicate'], annotation['agent'], annotation['patient']]
    if candidate == 'ordered_roles':
        return roles
    if candidate == 'roles_mode_time':
        return roles + [annotation['mode'], annotation['time']]
    raise ValueError('Unknown projection: ' + candidate)


def compare():
    pairs = examples()
    candidates = ('unordered_content', 'ordered_roles', 'roles_mode_time')
    rows = []
    for pair in pairs:
        checks = {}
        for candidate in candidates:
            left, right = project(pair['left'], candidate), project(pair['right'], candidate)
            same = left == right
            checks[candidate] = dict(left=left, right=right, equal=same,
                                     matches_declared_relation=(same == (pair['relation'] == 'same')))
        rows.append(dict(pair_id=pair['pair_id'], checks=checks))
    return dict(status='author_annotation_projection_audit_not_language_evaluation',
                pairs=pairs, results=rows, new_training_runs=0, model_calls=0,
                independent_semantic_review=False, evaluation_ready=False,
                limits=['Annotations, predicate normalization, role bindings, mode and time are author supplied.',
                        'These projections are selected lossy maps, not competing trained architectures.',
                        'Difference does not mean contradiction.',
                        'Same means same selected event relation, not identical utterance meaning.',
                        'Conditional example selects an antecedent; it does not represent the full conditional.'])


def main():
    OUTPUT.mkdir(parents=True, exist_ok=True)
    result = compare()
    result['source_sha256'] = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    (OUTPUT / 'results.json').write_text(json.dumps(result, ensure_ascii=False, indent=2) + '\n')
    for row in result['results']:
        print(row['pair_id'], {key: value['matches_declared_relation'] for key, value in row['checks'].items()})


if __name__ == '__main__':
    main()
