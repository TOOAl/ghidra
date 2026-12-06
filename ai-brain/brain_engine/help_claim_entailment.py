"""Compare a delegated role claim with a *limited* grammatical analysis.

Supported grammar is explicitly limited to help_evidence_probe. A match only
supports a role UNDER THAT TEMPLATE; it never verifies meaning in general.
"""
from .help_claim_review import review_role_claims
from .help_evidence_probe import probe_help_clause


def assess_help_claim(sentence, claim):
    anchors = review_role_claims(sentence, [claim])  # stale/fabricated spans fail first
    parsed = probe_help_clause(sentence)
    if parsed['status'] == 'abstain':
        return {'decision': 'ask_for_evidence', 'reason': 'unsupported sentence structure',
                'anchor_check': anchors['anchors_verified'], 'semantic_truth_verified': False}
    role = claim['role']
    if role == 'beneficiary':
        return {'decision': 'ask_for_evidence', 'reason': 'beneficiary not derived from grammar',
                'anchor_check': True, 'semantic_truth_verified': False}
    if 'roles' in parsed:
        supported = parsed['roles']
    else:
        supported = {parsed['role']: {'span': parsed['span']}}
    span = list(claim['span'])
    if role not in supported:
        # A missing role is not disproved just because this template did not find it.
        return {'decision': 'ask_for_evidence', 'reason': 'role not established by this template',
                'anchor_check': True, 'semantic_truth_verified': False}
    if span != supported[role]['span']:
        return {'decision': 'reject_under_template', 'reason': 'span differs from grammatical slot',
                'anchor_check': True, 'semantic_truth_verified': False,
                'grammatical_evidence': parsed['evidence']}
    return {'decision': 'supported_under_template', 'reason': 'role and span match limited grammar',
            'anchor_check': True, 'semantic_truth_verified': False,
            'grammatical_evidence': parsed['evidence'], 'polarity': parsed['polarity']}
