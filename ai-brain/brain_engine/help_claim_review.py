"""Core-side review of delegated role claims against recorded text evidence.

A textual span appearing in a sentence is NOT proof of its role. This module
checks source binding and conflicts, and withholds approval on disagreement.
It never certifies language understanding or historical truth.
"""
from hashlib import sha256


def review_role_claims(sentence, claims):
    if not isinstance(sentence, str) or not sentence:
        raise ValueError('sentence required')
    if not isinstance(claims, list) or not claims:
        raise ValueError('at least one claim required')
    digest = sha256(sentence.encode()).hexdigest()
    reviewed = []
    for claim in claims:
        fields = {'source_sha256', 'role', 'span', 'head_span', 'evidence_span', 'source_id'}
        if not isinstance(claim, dict) or set(claim) != fields:
            raise ValueError('claim schema mismatch')
        if claim['source_sha256'] != digest:
            raise ValueError('claim belongs to a different source text')
        if claim['role'] not in {'helper', 'direct_target', 'beneficiary'}:
            raise ValueError('unknown role')
        if not isinstance(claim['source_id'], str) or not claim['source_id'].strip():
            raise ValueError('source identity required')
        for key in ('span', 'head_span', 'evidence_span'):
            pair = claim[key]
            if (not isinstance(pair, (list, tuple)) or len(pair) != 2 or
                    any(type(x) is not int for x in pair) or
                    not 0 <= pair[0] < pair[1] <= len(sentence)):
                raise ValueError('invalid source span')
        a, b = claim['span']
        h, k = claim['head_span']
        if not a <= h < k <= b:
            raise ValueError('head must be within expression')
        reviewed.append({'role': claim['role'], 'span': [a, b],
                         'surface': sentence[a:b], 'head': sentence[h:k],
                         'evidence': sentence[slice(*claim['evidence_span'])],
                         'source_id': claim['source_id']})
    # Distinct answers for the same role cannot be silently collapsed into one.
    conflicts = sorted({x['role'] for x in reviewed
                        if len({tuple(y['span']) for y in reviewed if y['role'] == x['role']}) > 1})
    return {'status': 'needs_reassessment' if conflicts else 'unverified_proposal',
            'conflicting_roles': conflicts, 'claims': reviewed,
            'source_sha256': digest, 'anchors_verified': True,
            'semantic_entailment_verified': False, 'source_independence_verified': False}
