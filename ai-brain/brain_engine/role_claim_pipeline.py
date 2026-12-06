"""Apply distinct direct-argument and inferred-goal slots to review claims.

Clause boundaries and answer blocks come from callers; this does not parse
natural Korean or turn reviewer responses into certified gold labels.
"""
from hashlib import sha256
from .clause_role_contract import check_clause_role_contract


def apply_role_claims(text, predicate_span, clauses, answer_blocks):
    if not isinstance(answer_blocks, list) or not answer_blocks:
        raise ValueError('answer blocks required')
    records = []
    for block in answer_blocks:
        if not isinstance(block, dict) or set(block) != {'id', 'direct_argument_surface', 'outcome_goal_surface'}:
            raise ValueError('explicit direct and inferred fields required')
        if not isinstance(block['id'], str) or not block['id']:
            raise ValueError('source ID required')
        claims = []
        for field, kind in (('direct_argument_surface', 'direct_target'),
                            ('outcome_goal_surface', 'inferred_goal')):
            quote = block[field]
            if quote is None:
                continue
            if not isinstance(quote, str) or not quote or text.count(quote) != 1:
                raise ValueError('claim quote must be unique in source')
            a = text.index(quote)
            claims.append({'kind': kind, 'span': [a, a+len(quote)],
                           'source_sha256': sha256(text.encode()).hexdigest()})
        interpretations = check_clause_role_contract(text, predicate_span, clauses, claims)
        records.append({'source_id': block['id'], 'direct_argument': next(
                            (x for x in interpretations if x['kind'] == 'direct_target'), None),
                        'inferred_goal': next(
                            (x for x in interpretations if x['kind'] == 'inferred_goal'), None)})
    return {'records': records, 'gold_certified': False,
            'automatic_entailment_verified': False,
            'disagreement_retained': len({((x['direct_argument'] or {}).get('surface'),
                                             (x['inferred_goal'] or {}).get('surface'))
                                            for x in records}) > 1}
