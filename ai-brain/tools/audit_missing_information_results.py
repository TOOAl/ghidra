#!/usr/bin/env python3
"""Second implementation for a fixed finite calculation, not semantic certification."""
import argparse
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DEFAULT = ROOT / 'state/language_understanding/missing_information01/results.json'
CHECKER = ROOT / 'tools/check_missing_information.py'


def audit(result):
    errors = []
    # No import of the original generator or its predicates/classifier.
    # Bit 2=A, bit 1=E, bit 0=B. Each bit pattern occurs once.
    initial = []
    candidates = {key: [] for key in ('repeat_approval', 'sufficient_rule', 'direct_eligibility',
                                      'direct_ineligibility', 'unrelated_fact', 'contradict_approval')}
    for bits in range(8):
        a, e, b = bool(bits & 4), bool(bits & 2), bool(bits & 1)
        if not a or (e and not a):
            continue
        world = {'approved': a, 'eligible': e, 'other': b}
        initial.append(world)
        conditions = (a, (not a or e), e, not e, b, not a)
        for key, keep in zip(candidates, conditions):
            if keep:
                candidates[key].append(world)

    if not isinstance(result, dict):
        return {'calculation_matches': False, 'errors': ['result_object_required']}
    if result.get('checker_sha256') != hashlib.sha256(CHECKER.read_bytes()).hexdigest():
        errors.append('checker_source_hash_mismatch')
    if result.get('formalization') != '(eligible -> approved) AND approved' or result.get('target') != 'eligible':
        errors.append('unsupported_formula_or_target')
    if result.get('variable_count') != 3 or result.get('initial_models') != initial or result.get('initial_status') != 'unknown':
        errors.append('initial_state_mismatch')
    rows = result.get('candidate_results')
    if not isinstance(rows, list):
        errors.append('candidate_list_required')
        rows = []
    seen = set()
    for row in rows:
        if not isinstance(row, dict) or not isinstance(row.get('candidate_id'), str):
            errors.append('invalid_candidate')
            continue
        key = row['candidate_id']
        if key in seen:
            errors.append('duplicate_candidate:' + key)
        seen.add(key)
        if key not in candidates:
            errors.append('unknown_candidate:' + key)
            continue
        models = candidates[key]
        positive = sum(1 for w in models if w['eligible'])
        status = ('inconsistent_premises' if not models else 'supported' if positive == len(models)
                  else 'refuted' if positive == 0 else 'unknown')
        if row.get('remaining_models') != models or row.get('status') != status:
            errors.append('candidate_result_mismatch:' + key)
        if row.get('resolves_target') is not (status in ('supported', 'refuted')):
            errors.append('resolution_flag_mismatch:' + key)
    if seen != set(candidates):
        errors.append('candidate_set_mismatch')
    return {'calculation_matches': not errors, 'errors': errors,
            'independence_limit': 'Different code; same assistant and author-supplied formulas, not independent semantic review.',
            'semantic_certification': False, 'learning_improvement_established': False}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('result', type=Path, nargs='?', default=DEFAULT)
    args = parser.parse_args()
    try:
        report = audit(json.loads(args.result.read_text()))
        report['input_sha256'] = hashlib.sha256(args.result.read_bytes()).hexdigest()
        report['audit_source_sha256'] = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    except (OSError, ValueError) as exc:
        print(json.dumps({'calculation_matches': False, 'error': str(exc)}))
        return 2
    print(json.dumps(report, ensure_ascii=False, indent=2))
    return 0 if report['calculation_matches'] else 1


if __name__ == '__main__':
    raise SystemExit(main())
