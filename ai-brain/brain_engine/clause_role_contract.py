"""Keep direct argument evidence separate from cross-clause inferred goals.

The caller must provide clause spans and role claims. This module checks their
provenance and prevents an outcome in a different clause from being silently
recorded as a direct argument. It does not parse Korean or verify entailment.
"""
from hashlib import sha256


def check_clause_role_contract(text, predicate_span, clauses, claims):
    if not isinstance(text, str) or not text:
        raise ValueError('text required')
    def interval(pair):
        if (not isinstance(pair, (list, tuple)) or len(pair) != 2 or
                any(type(x) is not int for x in pair) or
                not 0 <= pair[0] < pair[1] <= len(text)):
            raise ValueError('invalid span')
        return pair
    p = interval(predicate_span)
    if not isinstance(clauses, list) or not clauses:
        raise ValueError('clauses required')
    bounds = [interval(c) for c in clauses]
    if any(a[1] > b[0] for a, b in zip(bounds, bounds[1:])):
        raise ValueError('clauses overlap or are unordered')
    owner = [i for i, (a, b) in enumerate(bounds) if a <= p[0] < p[1] <= b]
    if len(owner) != 1:
        raise ValueError('help predicate must belong to one clause')
    if not isinstance(claims, list):
        raise ValueError('claims required')
    result = []
    for item in claims:
        if not isinstance(item, dict) or set(item) != {'kind', 'span', 'source_sha256'}:
            raise ValueError('claim schema mismatch')
        if item['source_sha256'] != sha256(text.encode()).hexdigest():
            raise ValueError('stale source')
        span = interval(item['span'])
        matching = [i for i, (a, b) in enumerate(bounds) if a <= span[0] < span[1] <= b]
        if len(matching) != 1:
            raise ValueError('expression crosses clause boundary')
        kind = item['kind']
        if kind not in ('direct_target', 'inferred_goal'):
            raise ValueError('unknown claim kind')
        same = matching[0] == owner[0]
        status = ('eligible_as_direct_argument' if same else 'not_direct_argument_of_help') if kind == 'direct_target' else 'inference_requires_evidence'
        result.append({'kind': kind, 'surface': text[slice(*span)], 'claim_clause': matching[0],
                       'help_clause': owner[0], 'status': status,
                       'semantic_entailment_verified': False})
    return result
