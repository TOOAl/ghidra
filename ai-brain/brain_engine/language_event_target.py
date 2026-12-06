"""Development-only explicit event-target contract, not automatic language parsing."""
from .language_situation_evidence import reconcile_situation


def report_contradicts_direct(utterance, span):
    # Conservative surface conflict: a fragment ending in a quotative
    # connective is not itself a complete direct event assertion. This does
    # not recognize all possible reported speech or authenticate the label.
    if span.endswith(('다고','라고')):
        return True
    start=utterance.find(span)
    left=utterance[start-1:start] if start else ''
    right=utterance[start+len(span):start+len(span)+1]
    return left in ("'",'"','“','‘') and right in ("'",'"','”','’')


def predict_target(model, case):
    def held(reason):
        return {'status':'held','referent':None,'state':None,
                'actual_help_occurred':None,'reason':reason}
    if not isinstance(case,dict) or not isinstance(case.get('utterance'),str):
        return held('invalid_event_contract')
    utterance=case['utterance']
    if not isinstance(case.get('events'),list) or not 1<=len(case['events'])<=8 or not isinstance(case.get('target_event_id'),str):
        return held('invalid_event_contract')
    events=case['events']
    for e in events:
        if (not isinstance(e,dict) or set(e)!={'event_id','span','attribution','source'} or
                not isinstance(e['event_id'],str) or not e['event_id'] or
                not isinstance(e['span'],str) or not e['span'] or
                not isinstance(e['source'],str) or not e['source'].strip() or
                e['attribution'] not in ('direct','reported','unknown') or
                utterance.count(e['span'])!=1):
            return held('invalid_or_unlinked_event_span')
    selected=[e for e in events if e['event_id']==case['target_event_id']]
    if len(selected)!=1:
        return held('missing_or_ambiguous_target_event')
    if selected[0]['attribution']!='direct':
        return held('target_not_directly_asserted')
    if report_contradicts_direct(utterance,selected[0]['span']):
        return held('surface_report_conflicts_with_direct_label')
    situation=reconcile_situation(case.get('claims'))
    if any(situation[key]['status']!='asserted_not_world_verified' for key in ('speaker','listener','utterance_attribution')):
        return held('missing_or_conflicting_deictic_context')
    if situation['utterance_attribution']['value']!='direct':
        return held('outer_utterance_not_direct')
    return model.predict(selected[0]['span'],case['claims'])
