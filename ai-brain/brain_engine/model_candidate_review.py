"""Evidence-bound review of a model's role span, without silently replacing it.

A proposed boundary fix is not a semantic-role correction. Neither a confident
model score nor a plausible Korean name alone establishes who helped whom.
"""
from .role_span_boundary_repair import repair_one_character_person_fragment


def review_role_span(text, prediction):
    if not isinstance(text, str) or not isinstance(prediction, dict) or set(prediction) != {'span', 'role'}:
        raise ValueError('text, span, role required')
    if prediction['role'] not in ('helper', 'recipient'):
        raise ValueError('unsupported role')
    span = prediction['span']
    if span is None:
        return {'decision': 'hold', 'reason': 'model abstained', 'candidate': None,
                'role_verified': False}
    if (not isinstance(span, (list, tuple)) or len(span) != 2 or
            any(type(x) is not int for x in span) or not 0 <= span[0] < span[1] <= len(text)):
        raise ValueError('invalid span')
    proposal = repair_one_character_person_fragment(text, span)
    if proposal is not None:
        return {'decision': 'propose_boundary_only', 'reason': 'initial particle-marked token fragment',
                'original': text[span[0]:span[1]], 'candidate': text[proposal[0]:proposal[1]],
                'candidate_span': list(proposal), 'role_verified': False}
    return {'decision': 'needs_role_evidence', 'reason': 'no licensed boundary repair',
            'original': text[span[0]:span[1]], 'candidate': None, 'role_verified': False}
