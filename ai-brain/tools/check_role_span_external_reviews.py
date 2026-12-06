#!/usr/bin/env python3
"""Mechanical intake checks; cannot attest a reviewer is truly independent."""
import argparse
import hashlib
import json
from pathlib import Path


def check(packet_path, review_paths):
    packet_bytes = packet_path.read_bytes()
    packet = json.loads(packet_bytes)
    cases = {c['case_id']: c['text'] for c in packet['cases']}
    if len(cases) != 24 or len(packet['cases']) != 24:
        raise ValueError('expected 24 unique observed-development cases')
    if len(review_paths) < 2:
        raise ValueError('at least two distinct review files required')
    identities = set()
    reports = []
    for path in review_paths:
        review = json.loads(path.read_text(encoding='utf-8'))
        identity = review['reviewer_id']
        if not isinstance(identity, str) or not identity.strip() or identity in identities:
            raise ValueError('missing or repeated reviewer id')
        identities.add(identity)
        if review['packet_sha256'] != hashlib.sha256(packet_bytes).hexdigest():
            raise ValueError(f'packet hash mismatch: {path}')
        if review.get('reviewer_attestation') != 'I did not inspect prior proposed labels or model predictions':
            raise ValueError(f'missing explicit blindness attestation: {path}')
        if review.get('prior_exposure') != 'none':
            raise ValueError(f'prior exposure not ruled out: {path}')
        answers = review['cases']
        if len(answers) != len(cases) or {c['case_id'] for c in answers} != set(cases):
            raise ValueError(f'incomplete or duplicate answers: {path}')
        for answer in answers:
            text = cases[answer['case_id']]
            for role in ('helper', 'recipient'):
                span = answer[role]
                if span is not None:
                    if not isinstance(span, list) or len(span) != 2 or any(type(i) is not int for i in span):
                        raise ValueError(f'invalid span: {path} {answer["case_id"]} {role}')
                    a, b = span
                    if not 0 <= a < b <= len(text):
                        raise ValueError(f'out-of-bounds span: {path} {answer["case_id"]} {role}')
            if answer['clause_state'] not in ('affirmed', 'denied', 'conditional', 'ambiguous'):
                raise ValueError(f'invalid clause state: {path}')
            if (answer['helper'] is None or answer['recipient'] is None or answer['clause_state'] == 'ambiguous') and not answer.get('ambiguity_note'):
                raise ValueError(f'unclear answer needs reason: {path} {answer["case_id"]}')
        reports.append({'review_sha256': hashlib.sha256(path.read_bytes()).hexdigest(),
                        'reviewer_id': identity, 'cases': len(answers)})
    return {'status': 'mechanically_complete_not_independence_certified',
            'packet_sha256': hashlib.sha256(packet_bytes).hexdigest(), 'reviews': reports,
            'warning': 'Self-declared identities and attestations do not independently establish reviewer identity or blindness.'}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('packet', type=Path)
    p.add_argument('reviews', type=Path, nargs='+')
    args = p.parse_args()
    print(json.dumps(check(args.packet, args.reviews), ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()
