"""Exact evaluator for an explicit typed-record contract, NOT a text reasoner.

Records must already be structured by a caller; no trust/authenticity or time
precedence is inferred. Single-valued role per event is an authored assumption.
"""
STATES=('supported','contradicted','unknown','conflict')


def evaluate(records,claim):
    ids=[r['id'] for r in records]
    if len(ids)!=len(set(ids)): raise ValueError('duplicate record identifiers')
    if not all(isinstance(claim.get(k),str) and claim[k] for k in ['event','role','value']):
        raise ValueError('explicit nonempty claim fields required')
    positive=[];negative=[]
    for record in records:
        if record['event']!=claim['event'] or claim['role'] not in record['fields']: continue
        value=record['fields'][claim['role']]
        if not isinstance(value,str) or not value: raise ValueError('explicit nonempty evidence values required')
        (positive if value==claim['value'] else negative).append(record['id'])
    state='conflict' if positive and negative else 'supported' if positive else 'contradicted' if negative else 'unknown'
    return {'state':state,'support_ids':positive,'refute_ids':negative,
            'scope':'typed_record_consistency_only_not_external_truth'}


def check_prediction(records,claim,prediction):
    if prediction not in STATES: raise ValueError('unknown prediction state')
    reference=evaluate(records,claim)
    return {'status':'checked' if prediction==reference['state'] else 'blocked',
            'prediction':prediction,'typed_reference':reference,
            'limit':'Reference solves this authored typed task; not independent semantic verification'}
