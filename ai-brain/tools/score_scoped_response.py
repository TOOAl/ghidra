#!/usr/bin/env python3
"""Score declared structured slots, not free-text meaning or real-world truth."""
import argparse
import json
from pathlib import Path


def score_response(task, response):
    """Task expectations are evaluator-only. Never pass them as model inputs."""
    if not isinstance(response, dict) or set(response) != {'case_id', 'parts'}:
        return {'format_valid': False, 'all_parts_correct': False, 'errors': ['invalid_response_envelope'], 'parts': []}
    if response['case_id'] != task['case_id'] or not isinstance(response['parts'], list):
        return {'format_valid': False, 'all_parts_correct': False, 'errors': ['invalid_case_or_parts'], 'parts': []}
    expected = {p['part_id']: p for p in task['parts']}
    answers, errors = {}, []
    for part in response['parts']:
        if not isinstance(part, dict) or not isinstance(part.get('part_id'), str):
            errors.append('invalid_part')
            continue
        pid = part['part_id']
        if pid in answers:
            errors.append('duplicate_part:' + pid)
        answers[pid] = part
        if pid not in expected:
            errors.append('unexpected_part:' + pid)
        if set(part) != {'part_id', 'scope', 'status', 'value', 'evidence_ids'}:
            errors.append('invalid_part_fields:' + pid)
        if not isinstance(part.get('evidence_ids'), list) or any(not isinstance(x, str) for x in part.get('evidence_ids', [])):
            errors.append('invalid_evidence_ids:' + pid)
    results = []
    for pid, spec in expected.items():
        answer = answers.get(pid)
        if answer is None:
            results.append({'part_id': pid, 'correct': False, 'errors': ['missing_part']})
            continue
        failures = []
        for key in ('scope', 'status', 'value'):
            if answer.get(key) != spec['expected'][key]:
                failures.append('wrong_' + key)
        ids = answer.get('evidence_ids')
        allowed = spec['expected']['evidence_ids']
        # Exact evidence slots here are draft targets, not semantic sufficiency proofs.
        if not isinstance(ids, list) or any(not isinstance(x, str) for x in ids) or sorted(ids) != sorted(allowed):
            failures.append('wrong_evidence_ids')
        results.append({'part_id': pid, 'correct': not failures, 'errors': failures})
    return {'format_valid': not errors, 'all_parts_correct': not errors and all(r['correct'] for r in results),
            'errors': errors, 'parts': results,
            'notice': 'Development slot comparison only; no natural-language or world-truth certification.'}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('task', type=Path)
    parser.add_argument('response', type=Path)
    args = parser.parse_args()
    try:
        result = score_response(json.loads(args.task.read_text()), json.loads(args.response.read_text()))
    except (OSError, ValueError, KeyError, TypeError) as exc:
        print(json.dumps({'error': str(exc), 'all_parts_correct': False}))
        return 2
    print(json.dumps(result, ensure_ascii=False, indent=2))
    return 0 if result['all_parts_correct'] else 1


if __name__ == '__main__':
    raise SystemExit(main())
