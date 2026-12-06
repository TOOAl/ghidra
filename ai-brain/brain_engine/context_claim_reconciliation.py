"""Conflict-aware claim ledger for manually extracted context hypotheses.

No text parser, speaker authentication, or truth oracle: callers must provide
source-bound claims. A claim about another person's speech stays attributed.
"""
from dataclasses import dataclass


@dataclass(frozen=True)
class Claim:
    event: str
    attribute: str
    value: str
    source: str
    kind: str  # record, testimony, direct_observation
    verified_independently: bool = False

    def __post_init__(self):
        if any(not isinstance(x, str) or not x.strip() for x in
               (self.event, self.attribute, self.value, self.source)):
            raise ValueError('explicit event, attribute, value and source required')
        if self.kind not in ('record', 'testimony', 'direct_observation'):
            raise ValueError('unsupported evidence kind')
        if type(self.verified_independently) is not bool:
            raise ValueError('verification status must be explicit boolean')


def reconcile(claims, event, attribute):
    """Return alternatives, not a winning speaker, when claims disagree.

    Even independently verified flags are assertions by the caller, not proof;
    this function never certifies actual identity or an event in the world.
    """
    if not isinstance(claims, (list, tuple)) or any(not isinstance(c, Claim) for c in claims):
        raise ValueError('claim list required')
    matched = [c for c in claims if c.event == event and c.attribute == attribute]
    alternatives = [{'value':c.value, 'source':c.source, 'kind':c.kind,
                     'independent_check_claimed':c.verified_independently} for c in matched]
    values = {c.value for c in matched}
    return {'event':event, 'attribute':attribute,
            'status':'conflict' if len(values)>1 else 'single_source' if values else 'missing',
            'alternatives':alternatives, 'actual_value_verified':False,
            'attributed_value':None if len(values)!=1 else next(iter(values)),
            'answer_scope':'attributed_claim_only' if values else 'no_claim'}
