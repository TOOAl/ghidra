"""Descriptive authored-probe audit; no new-problem or semantic certification."""


def audit_probe(cases, predictions):
    if not isinstance(cases, list) or not isinstance(predictions, list):
        raise ValueError('case and prediction lists required')
    ids = [c['id'] for c in cases]
    predicted = [p['id'] for p in predictions]
    if len(ids) != len(set(ids)) or len(predicted) != len(set(predicted)) or set(ids) != set(predicted):
        raise ValueError('duplicate or missing case')
    by_id = {p['id']: p for p in predictions}
    rows = []
    for c in cases:
        p = by_id[c['id']]
        role_errors = {}
        for role in ('helper', 'recipient'):
            value = p[role]
            gold = c[role]
            if value is not None and not isinstance(value, str):
                raise ValueError('role quote must be text or null')
            if value is None:
                reason = 'raw_null_not_calibrated_abstention'
            elif value == gold:
                reason = 'exact'
            elif value == c['recipient' if role == 'helper' else 'helper']:
                reason = 'other_role_quote'
            elif value and value in gold:
                reason = 'partial_gold_quote'
            elif value and gold in value:
                reason = 'contains_gold_with_extra_text'
            else:
                reason = 'other_mismatch'
            role_errors[role] = reason
        rows.append({'id': c['id'], 'family': c.get('family'), 'role_quotes': role_errors,
                     'state_exact': p['state'] == c['state'],
                     'joint_exact': all(x == 'exact' for x in role_errors.values()) and
                                    p['state'] == c['state']})
    return rows
