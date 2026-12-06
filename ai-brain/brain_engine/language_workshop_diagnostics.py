"""Descriptive error slices of authored development predictions, not model certification."""


def diagnose_development(cases, predictions):
    """Count simultaneous errors; refuse missing/duplicated cases or malformed spans."""
    dev = {c['case_id']: c for c in cases if c['split'] == 'observed_development'}
    if len(dev) != sum(c['split'] == 'observed_development' for c in cases):
        raise ValueError('duplicate development case')
    if not isinstance(predictions, list) or len(predictions) != len(dev):
        raise ValueError('prediction denominator mismatch')
    ids = [p['case_id'] for p in predictions]
    if len(set(ids)) != len(ids) or set(ids) != set(dev):
        raise ValueError('missing or duplicate prediction')
    result = {'total': len(dev), 'answered': 0, 'raw_null': 0,
              'role_pair_wrong': 0, 'state_wrong': 0, 'joint_wrong': 0,
              'role_and_state_wrong': 0, 'unsupported_confidence': 'not_measured'}
    for p in predictions:
        c = dev[p['case_id']]
        for role in ('helper', 'recipient'):
            span = p[role]
            if span is not None and (not isinstance(span, list) or len(span) != 2 or
                                     any(type(i) is not int or i < 0 for i in span)):
                raise ValueError('invalid predicted span')
        null = p['helper'] is None or p['recipient'] is None
        role_wrong = any(p[role] != c[role] for role in ('helper', 'recipient'))
        state_wrong = p['state'] != c['clause_state']
        result['raw_null'] += null
        result['answered'] += not null
        result['role_pair_wrong'] += role_wrong
        result['state_wrong'] += state_wrong
        result['joint_wrong'] += role_wrong or state_wrong
        result['role_and_state_wrong'] += role_wrong and state_wrong
    return result
