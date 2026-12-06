"""Small, evidence-bound correction trial, not a general fact checker.

Cases must provide trusted transport roles and manually specified claims. The
reviewer can test a proposed correction, but cannot invent missing evidence.
"""
from hashlib import sha256
import json
from .turn_provenance import check_attribution

ROLES = ('user', 'assistant', 'tool')


def run_trial(case):
    """Evaluate old and proposed sender claims against the SAME frozen evidence."""
    if not isinstance(case, dict) or set(case) != {'id', 'turns', 'index', 'claim', 'proposal'}:
        raise ValueError('id, turns, index, claim, proposal required')
    if not isinstance(case['id'], str) or not case['id'].strip():
        raise ValueError('case id required')
    turns, index = case['turns'], case['index']
    if (not isinstance(turns, list) or type(index) is not int or
            not 0 <= index < len(turns) or any(not isinstance(t, dict) or
            set(t) != {'role', 'text'} or t['role'] not in ROLES or
            not isinstance(t['text'], str) for t in turns)):
        raise ValueError('trusted transport turns required')
    claims = []
    for key in ('claim', 'proposal'):
        value = case[key]
        if not isinstance(value, str) or value not in ROLES:
            raise ValueError('sender claim must be a role')
        claims.append(value)
    evidence = json.dumps({'turns': turns, 'index': index}, ensure_ascii=False,
                          sort_keys=True, separators=(',', ':')).encode()
    old = check_attribution(turns, index, current_sender=claims[0])
    new = check_attribution(turns, index, current_sender=claims[1])
    before = old['checks']['current_sender']
    after = new['checks']['current_sender']
    return {'id': case['id'], 'evidence_sha256': sha256(evidence).hexdigest(),
            'before': before, 'after': after,
            'action': ('corrected_under_metadata' if before == 'contradicted' and after == 'supported'
                       else 'still_wrong' if after == 'contradicted' else 'no_detected_error'),
            'world_truth_verified': False}


def summarize_trials(cases):
    """Count coverage and errors; never report correctness without denominators."""
    if not isinstance(cases, list) or not cases:
        raise ValueError('nonempty cases required')
    if len({c['id'] for c in cases if isinstance(c, dict) and 'id' in c}) != len(cases):
        raise ValueError('unique case ids required')
    results = [run_trial(c) for c in cases]
    return {'total': len(results), 'initial_wrong': sum(r['before'] == 'contradicted' for r in results),
            'proposed_wrong': sum(r['after'] == 'contradicted' for r in results),
            'corrected': sum(r['action'] == 'corrected_under_metadata' for r in results),
            'results': results}
