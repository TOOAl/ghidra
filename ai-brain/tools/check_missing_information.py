#!/usr/bin/env python3
"""Finite propositional check of human-supplied formulas, not language learning."""
import hashlib
import itertools
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUTPUT = ROOT / 'state/language_understanding/missing_information01'


def worlds():
    return [dict(zip(('approved', 'eligible', 'other'), values))
            for values in itertools.product((False, True), repeat=3)]


def base(w):
    # N01, with shared subject and time already fixed by the author: E -> A, A.
    return (not w['eligible'] or w['approved']) and w['approved']


CANDIDATES = (
    ('repeat_approval', '승인 사실을 한 번 더 전달', lambda w: w['approved']),
    ('sufficient_rule', '승인받은 팀이면 자격이 있다는 충분 조건 추가', lambda w: not w['approved'] or w['eligible']),
    ('direct_eligibility', '해당 팀의 해당 시점 자격 사실 추가', lambda w: w['eligible']),
    ('direct_ineligibility', '해당 팀의 해당 시점 무자격 사실 추가', lambda w: not w['eligible']),
    ('unrelated_fact', '자격과 연결 규칙이 없는 별개 사실 추가', lambda w: w['other']),
    ('contradict_approval', '기존 승인 사실에 반하는 미승인 주장 추가', lambda w: not w['approved']),
)


def classify(models):
    if not models:
        return 'inconsistent_premises'
    values = {w['eligible'] for w in models}
    return 'supported' if values == {True} else 'refuted' if values == {False} else 'unknown'


def analyze():
    initial = [w for w in worlds() if base(w)]
    rows = []
    for cid, description, predicate in CANDIDATES:
        remaining = [w for w in initial if predicate(w)]
        status = classify(remaining)
        rows.append(dict(candidate_id=cid, description=description, remaining_models=remaining,
                         status=status, resolves_target=status in ('supported', 'refuted')))
    return dict(status='formal_diagnostic_not_learning_or_world_verification',
                source_case='condition_update01/N01', formalization='(eligible -> approved) AND approved',
                target='eligible', variable_count=3, initial_models=initial,
                initial_status=classify(initial), candidate_results=rows,
                new_training_runs=0, model_calls=0,
                limits=['Author supplied formulas; no Korean parsing.',
                        'Candidate statements are hypothetical, not acquired facts.',
                        'Inconsistent premises do not license every conclusion.',
                        'Model count is not a probability or real-world confidence.',
                        'Formal consistency is not source truth or action permission.'])


def main():
    OUTPUT.mkdir(parents=True, exist_ok=True)
    result = analyze()
    result['checker_sha256'] = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    (OUTPUT / 'results.json').write_text(json.dumps(result, ensure_ascii=False, indent=2) + '\n')
    print(json.dumps({r['candidate_id']: r['status'] for r in result['candidate_results']}, ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()
