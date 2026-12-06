"""Separate a provisional role expression from a *person* answer.

A shape-valid span can be shown as an unverified role candidate even when
personhood is unknown. Neither path certifies the role or real-world type.
"""
from .help_role_output_guard import guard_person_name_span
from .person_answer_gate import gate_person_answer


def present_role_candidate(text, prediction, role):
    if role not in ('helper', 'recipient'):
        raise ValueError('role required')
    shape = guard_person_name_span(text, prediction)
    person = gate_person_answer(text, prediction)
    # Appositional endings ('이라는 사람이') are not ordinary case particles.
    # Admit a provisional expression only if the explicit contextual cue passed
    # its own boundary check; this still does not certify the claimed role.
    if shape['status'] == 'shape_only_accepted':
        a, b = shape['span']
    elif person['status'] == 'context_says_person':
        a, b = person['span']
    else:
        return {'status': 'withhold', 'reason': shape['status'], 'role_verified': False,
                'person_answer_allowed': False}
    return {'status': 'provisional_expression', 'role': role, 'surface': text[a:b],
            'span': [a, b], 'role_verified': False, 'person_answer_allowed': False,
            'person_context': person['status'],
            'type': 'context_calls_person' if person['status'] == 'context_says_person' else 'unknown',
            'world_identity_verified': False}
