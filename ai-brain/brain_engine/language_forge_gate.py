"""Forge-style promotion decision for language-model experiments.

No training, model loading, skill installation or automatic heartbeat writes.
The caller must supply independently verified evaluation provenance.
"""


def review_language_candidate(before, after, evidence):
    """Compare identical held-out tasks; return a proposal, never install weights."""
    if not isinstance(evidence, dict) or set(evidence) != {
            'same_cases_sha256', 'train_data_rights_checked', 'independent_labels_reviewed',
            'evaluation_unexposed', 'same_compute_budget', 'distinct_checkpoint_hashes'}:
        raise ValueError('complete evidence checklist required')
    if any(type(value) is not bool for value in evidence.values()):
        raise ValueError('checklist values must be booleans')
    for score in (before, after):
        if not isinstance(score, dict) or set(score) != {'total', 'answered', 'wrong', 'held'}:
            raise ValueError('exact metric schema required')
        n, a, w, h = (score[key] for key in ('total', 'answered', 'wrong', 'held'))
        if any(type(x) is not int for x in (n, a, w, h)) or n <= 0 or min(a, w, h) < 0 or a + h != n or w > a:
            raise ValueError('inconsistent denominators')
    if before['total'] != after['total']:
        raise ValueError('evaluation populations differ')
    required = [key for key, value in evidence.items() if not value]
    if required:
        return {'decision': 'blocked_missing_evidence', 'missing': required,
                'weights_installed': False, 'language_understanding_certified': False}
    # No gain from abstaining on difficult questions: require at least as much
    # coverage, fewer errors per answered question, and fewer absolute errors.
    b_rate = before['wrong']/before['answered'] if before['answered'] else None
    a_rate = after['wrong']/after['answered'] if after['answered'] else None
    improved = (a_rate is not None and b_rate is not None and
                after['answered'] >= before['answered'] and
                after['wrong'] < before['wrong'] and a_rate < b_rate)
    # All-True flags are caller assertions, not verified evidence. Even when
    # arithmetic improves, this interface cannot grant promotion eligibility.
    return {'decision': 'improvement_claim_needs_evidence_audit' if improved else 'reject_or_hold',
            'missing': [], 'before_error_given_answered': b_rate,
            'after_error_given_answered': a_rate,
            'weights_installed': False, 'language_understanding_certified': False}
