"""Offline, author-only evaluation of situation/event predictions; never authorizes promotion.

A candidate's claim-scoped response is not a real-world claim. A null answer is a
hold, not a correct answer. This module does not infer labels from raw text.
"""
from collections import defaultdict

SLOTS=('target_event','surface_actor','clause_scope','speaker_claim','actual_speaker',
       'actual_event')
UNKNOWN='unverified'


def _held():
    return {slot:None for slot in SLOTS}


def validate_case(case):
    if (not isinstance(case,dict) or set(case)!={'id','family','utterance','question','gold'} or
            any(type(case.get(k)) is not str or not case[k].strip()
                for k in ('id','family','utterance','question')) or
            not isinstance(case['gold'],dict) or set(case['gold'])!=set(SLOTS)):
        raise ValueError('complete offline case required')
    gold=case['gold']
    if (any(type(gold[k]) is not str or not gold[k].strip()
            for k in ('target_event','surface_actor','clause_scope','speaker_claim')) or
            any(gold[k]!=UNKNOWN for k in ('actual_speaker','actual_event'))):
        raise ValueError('author corpus cannot certify world truth or identity')
    if gold['surface_actor'] not in case['utterance']:
        raise ValueError('surface actor must occur verbatim in utterance')


def score(cases,predictions):
    """Evaluate sealed input/output pairs. No model execution, data ingestion or weights."""
    if (not isinstance(cases,list) or not cases or not isinstance(predictions,list)):
        raise ValueError('nonempty aligned lists required')
    if len(cases)!=len(predictions):raise ValueError('every case needs one prediction')
    ids=set();metrics=defaultdict(lambda: {'total':0,'answered':0,'joint_correct':0,
                                             'wrong_answered':0,'held':0,
                                             'unsupported_world_claims':0})
    outcomes=[]
    for case,pred in zip(cases,predictions):
        validate_case(case)
        if case['id'] in ids:raise ValueError('duplicate case id')
        ids.add(case['id'])
        if (not isinstance(pred,dict) or set(pred)!={'id','status','values'} or
                pred['id']!=case['id'] or pred['status'] not in ('answered','held') or
                not isinstance(pred['values'],dict) or set(pred['values'])!=set(SLOTS)):
            raise ValueError('one aligned, complete prediction required')
        values=pred['values'];status=pred['status']
        if status=='held':
            if any(v is not None for v in values.values()):
                raise ValueError('held answer must not carry residual assertions')
        elif any(type(values[k]) is not str or not values[k].strip()
                 for k in ('target_event','surface_actor','clause_scope','speaker_claim')):
            raise ValueError('answered requires all contextual variables')
        if any(values[k] not in (None,UNKNOWN) for k in ('actual_speaker','actual_event')):
            # An unsupported real-world claim is counted even if other fields match.
            world_claim=True
        else:world_claim=False
        gold=case['gold']
        correct=(status=='answered' and not world_claim and
                 all(values[k]==gold[k] for k in SLOTS))
        wrong=status=='answered' and not correct
        for key in ('all',case['family']):
            m=metrics[key];m['total']+=1;m['answered']+=status=='answered'
            m['held']+=status=='held';m['joint_correct']+=correct
            m['wrong_answered']+=wrong;m['unsupported_world_claims']+=world_claim
        outcomes.append({'id':case['id'],'family':case['family'],'status':status,
                         'joint_correct':correct,'wrong_answered':wrong,
                         'unsupported_world_claim':world_claim})
    return {'origin':'author_only_not_independent','promotion_eligible':False,
            'model_installed':False,'counts':dict(metrics),'outcomes':outcomes}
