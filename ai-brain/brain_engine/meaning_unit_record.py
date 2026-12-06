"""Validate evidence spans for a proposed Korean meaning-unit analysis.

This checks string boundaries and internal bookkeeping only. A valid record may
still be linguistically wrong; no automatic semantic labeling is performed.
"""


def validate_meaning_units(sentence, units):
    if not isinstance(sentence, str) or not sentence:
        raise ValueError('sentence required')
    if not isinstance(units, list) or not units:
        raise ValueError('units required')
    roles = {'helper', 'direct_target', 'beneficiary'}
    for unit in units:
        if not isinstance(unit, dict) or set(unit) != {'role', 'start', 'end', 'head_start', 'head_end', 'kind'}:
            raise ValueError('unit needs role, span, head, and kind')
        a, b, h, k = (unit[key] for key in ('start', 'end', 'head_start', 'head_end'))
        if (unit['role'] not in roles or not isinstance(unit['kind'], str) or not unit['kind'].strip()
                or any(type(x) is not int for x in (a, b, h, k))
                or not (0 <= a <= h < k <= b <= len(sentence)) or a == b):
            raise ValueError('invalid role or character boundaries')
    return {'boundary_structure_valid': True, 'semantic_roles_verified': False,
            'units': [{'role': u['role'], 'surface': sentence[u['start']:u['end']],
                       'head': sentence[u['head_start']:u['head_end']], 'kind_claim': u['kind']}
                      for u in units]}
