"""Validate an EXTERNALLY supplied event graph; does not parse language."""
from .language_situation_evidence import reconcile_situation

ASSERTIONS={'direct','reported','negated','conditional'}
REFERENCES={'name','description','indefinite','deictic'}


def inspect_graph(case):
    def held(reason):
        return {'status':'held','reason':reason,'surface_mention':None,
                'claim_bound_referent':None,'actual_person':None,
                'actual_help_occurred':None,'evidence':None}
    if not isinstance(case,dict) or not isinstance(case.get('utterance'),str) or not isinstance(case.get('events'),list) or not isinstance(case.get('edges'),list):
        return held('invalid_graph')
    text=case['utterance'];events=case['events'];edges=case['edges']
    if not text or len(events)>8 or len(edges)>8 or len(events)==0:
        return held('invalid_graph_size')
    ids=set()
    for event in events:
        if not isinstance(event,dict) or set(event)!={'id','kind','span','actor_span','reference_class','assertion','source'}:
            return held('invalid_event')
        key=event['id'];span=event['span']
        if (type(key) is not str or not key or key in ids or
                type(event['kind']) is not str or event['kind'] not in ('help','speech') or
                type(event['assertion']) is not str or event['assertion'] not in ASSERTIONS or
                type(event['source']) is not str or not event['source'].strip()):
            return held('invalid_event_identity')
        ids.add(key)
        if not isinstance(span,list) or len(span)!=2 or any(type(i) is not int for i in span) or not 0<=span[0]<span[1]<=len(text):
            return held('unlinked_event_span')
        actor=event['actor_span']
        if event['kind']=='help':
            if type(event['reference_class']) is not str or event['reference_class'] not in REFERENCES or not isinstance(actor,list) or len(actor)!=2 or any(type(i) is not int for i in actor) or not span[0]<=actor[0]<actor[1]<=span[1]:
                return held('unlinked_actor')
        elif actor is not None or event['reference_class'] is not None:
            return held('speech_actor_not_supported')
    target=[e for e in events if e['id']==case.get('target_event_id')]
    if len(target)!=1 or target[0]['kind']!='help':return held('missing_help_target')
    target=target[0]
    reports=[]
    for edge in edges:
        if (not isinstance(edge,dict) or set(edge)!={'from','to','relation'} or
                edge['relation']!='reports' or type(edge['from']) is not str or
                type(edge['to']) is not str or edge['from'] not in ids or edge['to'] not in ids):
            return held('invalid_edge')
        source=next(e for e in events if e['id']==edge['from'])
        dest=next(e for e in events if e['id']==edge['to'])
        if source['kind']!='speech' or dest['kind']!='help' or source['span'][1]>dest['span'][0]:
            return held('invalid_reporting_relation')
        if edge['to']==target['id']:reports.append(edge)
    if (target['assertion']=='reported') != (len(reports)==1):
        return held('report_relation_mismatch')
    if len(reports)>1:return held('ambiguous_report_source')
    situation=reconcile_situation(case.get('claims'))
    attribution=situation['utterance_attribution']
    if attribution['status']!='asserted_not_world_verified' or attribution['value']!='direct':
        return held('outer_attribution_unresolved')
    actor=target['actor_span'];mention=text[actor[0]:actor[1]]
    binding=None
    if target['reference_class']=='deictic':
        if target['assertion']=='reported':return held('embedded_deictic_speaker_unresolved')
        slot={'내가':'speaker','네가':'listener'}.get(mention)
        if slot is None:return held('unresolved_deictic_form')
        entry=situation[slot]
        if entry['status']!='asserted_not_world_verified':return held('unresolved_deictic_source')
        binding=entry['value']
    return {'status':'described_under_supplied_graph','reason':None,
            'surface_mention':mention,'claim_bound_referent':binding,
            'actual_person':None,'actual_help_occurred':None,
            'evidence':{'event_span':target['span'],'actor_span':actor,
                        'assertion':target['assertion'],'source':target['source'],
                        'reference_class':target['reference_class'],
                        'origin':'author_supplied_graph_not_verified'}}
