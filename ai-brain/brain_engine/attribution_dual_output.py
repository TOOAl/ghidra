"""Developer-only claim-scoped answer vs unverified actual speaker.

Never authenticates an identity or confirms an actual event.
"""
from .language_situation_evidence import reconcile_situation
from .direct_assertion_guard import predict_direct_clause
from .language_situation_student import STATES


def evaluate_dual_attribution(model,case):
    if not isinstance(case,dict):
        raise ValueError('structured case required')
    situation=reconcile_situation(case.get('claims'))
    speaker=situation['speaker']
    # Speaker metadata is an assertion, not a fact about an actual person.
    claimed={'value':speaker['value'] if speaker['status']=='asserted_not_world_verified' else None,
             'status':speaker['status'],'sources':speaker['sources'],
             'verified_identity':False}
    prediction=predict_direct_clause(model,case)
    if (prediction.get('status') not in ('answered','held') or
            prediction.get('actual_help_occurred') is not None or
            (prediction.get('status')=='held' and
             (prediction.get('referent') is not None or prediction.get('state') is not None))):
        prediction={'status':'held','referent':None,'state':None,
                    'reason':'invalid_prediction_evidence'}
    evidence=None
    if prediction['status']=='answered':
        events=case['events']
        selected=[e for e in events if e.get('event_id')==case['target_event_id']]
        event=selected[0] if len(selected)==1 else None
        span=event['span'] if event else ''
        words=span.split()
        index=prediction.get('token_index')
        slot=prediction.get('slot')
        binding=situation.get(slot)
        basis=prediction.get('basis')
        sources=basis.get('situation_sources') if isinstance(basis,dict) else None
        expected_word={'speaker':'내가','listener':'네가'}
        if (event is None or case['utterance'].count(span)!=1 or
                type(index) is not int or not 0<=index<len(words) or
                slot not in expected_word or words[index]!=expected_word.get(slot) or
                binding is None or binding['status']!='asserted_not_world_verified' or
                prediction.get('state') not in STATES or
                prediction['referent']!=binding['value'] or sources!=binding['sources'] or
                basis.get('utterance')!=span):
            prediction={'status':'held','referent':None,'state':None,
                        'reason':'invalid_prediction_evidence'}
        else:
            start=case['utterance'].index(span)
            evidence={'target_event_id':event['event_id'],
                      'span_offsets':[start,start+len(span)],
                      'selected_word':words[index],
                      'token_index_within_span':index,
                      'situation_slot':slot,
                      'situation_sources':sources,
                      'event_source':event['source'],
                      'origin':'unverified_input_not_independent_evidence'}
    answer={'status':prediction['status'],
            'referent_under_supplied_claims':prediction['referent'],
            'utterance_state_under_supplied_claims':prediction['state'],
            'reason':prediction.get('reason'),
            'evidence':evidence,
            'scope':'only_under_supplied_unverified_situation_claims'}
    return {'schema':'attribution_dual_development_v1',
            'claimed_speaker':claimed,
            'claim_scoped_target_answer':answer,
            'actual_speaker':{'status':'unverified','value':None},
            'actual_help_occurred':{'status':'unverified','value':None},
            'model_installed':False}
