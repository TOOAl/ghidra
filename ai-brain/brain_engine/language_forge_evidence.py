"""Recompute structural evidence for a forge-style language experiment.

This module deliberately does not verify licenses or label independence.
Never auto-install or claim an independently validated improvement from it.
"""
import hashlib
import json
from .transfer_audit import audit_transfer
from .language_forge_gate import review_language_candidate


def _digest(value):
    return hashlib.sha256(json.dumps(value, ensure_ascii=False, sort_keys=True,
                              separators=(',', ':')).encode()).hexdigest()


def review_recorded_trial(train, evaluation, before_predictions, after_predictions,
                          before_checkpoint, after_checkpoint):
    """Compare recorded answers over the identical evaluation list.

    Checkpoints are bytes read by the caller. Their hashes establish inequality,
    not that the predictions came from those checkpoints.
    """
    if not isinstance(before_checkpoint, bytes) or not isinstance(after_checkpoint, bytes):
        raise ValueError('checkpoint bytes required')
    old = audit_transfer(train, evaluation, before_predictions)
    new = audit_transfer(train, evaluation, after_predictions)
    if old['partition_gate'] != 'not_blocked' or new['partition_gate'] != 'not_blocked':
        partition_clean = False
    else:
        partition_clean = True
    distinct = bool(before_checkpoint and after_checkpoint and
                    hashlib.sha256(before_checkpoint).digest() != hashlib.sha256(after_checkpoint).digest())
    # Never set these based on a caller's checkbox or filename.
    evidence = {'same_cases_sha256': True,
                'train_data_rights_checked': False,
                'independent_labels_reviewed': False,
                'evaluation_unexposed': False,
                'same_compute_budget': False,
                'distinct_checkpoint_hashes': distinct}
    score = lambda r: {'total':r['total'], 'answered':r['answered'],
                       'wrong':r['wrong_among_answered'], 'held':r['held']}
    decision = review_language_candidate(score(old), score(new), evidence)
    return {'evaluation_sha256': _digest(evaluation), 'train_sha256': _digest(train),
            'before_checkpoint_sha256': hashlib.sha256(before_checkpoint).hexdigest(),
            'after_checkpoint_sha256': hashlib.sha256(after_checkpoint).hexdigest(),
            'before': old, 'after': new, 'partition_clean_under_declared_families': partition_clean,
            'decision': decision, 'predictions_bound_to_checkpoints': False,
            'independent_validation_proven': False}
