"""Fail-closed, read-only guidance for language-weight experiments.

Never turns a development run, heartbeat count, or skill test into permission to
install weights. Policy identifies *why* a claim needs further evidence.
"""


def review_development_axes(baseline, candidate, *, same_cases, independently_reviewed,
                            unexposed, rights_verified):
    keys=('total','role_pair','state','joint','null_role')
    for row in (baseline,candidate):
        if not isinstance(row,dict) or set(row)!=set(keys):raise ValueError('axis counts required')
        if any(type(row[k]) is not int for k in keys):raise ValueError('integer counts required')
        n=row['total']
        if n<=0 or any(not 0<=row[k]<=n for k in keys[1:]) or row['joint']>min(row['role_pair'],row['state']):
            raise ValueError('invalid axis denominators')
    if any(type(x) is not bool for x in (same_cases,independently_reviewed,unexposed,rights_verified)):
        raise ValueError('boolean provenance flags required')
    if baseline['total']!=candidate['total'] or not same_cases:
        return {'decision':'blocked_incomparable_cases','reasons':['different_evaluation_population'],
                'may_install_weights':False}
    reasons=[]
    if candidate['role_pair']<baseline['role_pair']:reasons.append('role_pair_regression')
    if candidate['state']<baseline['state']:reasons.append('scope_state_regression')
    if candidate['joint']<baseline['joint']:reasons.append('joint_regression')
    if candidate['null_role']>baseline['null_role']:reasons.append('more_uncalibrated_nulls')
    if not independently_reviewed:reasons.append('labels_not_independently_reviewed')
    if not unexposed:reasons.append('evaluation_exposed')
    if not rights_verified:reasons.append('rights_not_verified')
    if not reasons and candidate['joint']<=baseline['joint']:
        reasons.append('no_joint_gain')
    # Even all caller assertions true cannot certify rights, independence or
    # scope; this function only supplies diagnostics, never authorization.
    return {'decision':'reject_or_hold' if reasons else 'requires_artifact_and_human_audit',
            'reasons':reasons,'may_install_weights':False,
            'semantic_understanding_certified':False}
