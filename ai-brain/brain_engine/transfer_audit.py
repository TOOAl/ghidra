"""Audit experiment partitions and selective predictions; not a model evaluator.

The caller supplies independently reviewed labels and exposure-family IDs. A
clean audit is only a necessary condition, never proof of independence.
"""
from .split_overlap_audit import audit_split


def audit_transfer(train, evaluation, predictions):
    """Records: {id,text,family}; predictions: {id,answer} with answer a label or None.

    Each evaluation record also requires `gold`. No truth is inferred from text.
    """
    if not isinstance(train, list) or not isinstance(evaluation, list) or not isinstance(predictions, list):
        raise ValueError('lists required')
    for record in train:
        if not isinstance(record, dict) or set(record) != {'id', 'text', 'family'}:
            raise ValueError('train schema')
    for record in evaluation:
        if not isinstance(record, dict) or set(record) != {'id', 'text', 'family', 'gold'}:
            raise ValueError('evaluation schema')
    for record in train + evaluation:
        if not isinstance(record['family'], str) or not record['family'].strip():
            raise ValueError('nonempty family required')
    exact = audit_split([{k: r[k] for k in ('id', 'text')} for r in train],
                        [{k: r[k] for k in ('id', 'text')} for r in evaluation])
    families = sorted(set(r['family'] for r in train) & set(r['family'] for r in evaluation))
    if not evaluation or any(not isinstance(r['gold'], str) or not r['gold'].strip() for r in evaluation):
        raise ValueError('nonempty reviewed gold required')
    ids = [r['id'] for r in evaluation]
    if len(set(ids)) != len(ids) or len(predictions) != len(ids):
        raise ValueError('one prediction per evaluation id required')
    answers = {}
    for p in predictions:
        if (not isinstance(p, dict) or set(p) != {'id', 'answer'} or p['id'] not in ids or
                p['id'] in answers or (p['answer'] is not None and
                (not isinstance(p['answer'], str) or not p['answer'].strip()))):
            raise ValueError('invalid or duplicate prediction')
        answers[p['id']] = p['answer']
    answered = sum(answers[r['id']] is not None for r in evaluation)
    wrong = sum(answers[r['id']] is not None and answers[r['id']] != r['gold'] for r in evaluation)
    return {'total': len(ids), 'answered': answered, 'held': len(ids)-answered,
            'wrong_among_answered': wrong, 'coverage': answered/len(ids),
            'error_given_answered': wrong/answered if answered else None,
            'exact_overlap_count': len(exact['exact_overlaps']),
            'shared_families': families,
            'partition_gate': 'blocked' if families or exact['exact_overlaps'] else 'not_blocked',
            'independent_evaluation_proven': False}
