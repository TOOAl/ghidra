"""Validate author-supplied nested event spans; never infer a parse or world fact."""


def inspect_nested_events(case):
    def held(reason):
        return {'status':'held','surface_actor':None,'actual_person':None,
                'actual_help_occurred':None,'reason':reason,'evidence':None}
    if not isinstance(case,dict) or not isinstance(case.get('utterance'),str) or not isinstance(case.get('events'),list) or not isinstance(case.get('relations'),list):
        return held('invalid_graph')
    text=case['utterance'];events=case['events'];relations=case['relations']
    if not text or not 1<=len(events)<=8 or len(relations)>8:return held('graph_budget')
    ids={}
    def bounds(value):
        return (isinstance(value,list) and len(value)==2 and all(type(i) is int for i in value)
                and 0<=value[0]<value[1]<=len(text))
    for e in events:
        if (not isinstance(e,dict) or set(e)!={'id','span','actor_span','source'} or
                type(e['id']) is not str or not e['id'] or e['id'] in ids or
                not bounds(e['span']) or not bounds(e['actor_span']) or
                not e['span'][0]<=e['actor_span'][0]<e['actor_span'][1]<=e['span'][1] or
                type(e['source']) is not str or not e['source'].strip()):
            return held('invalid_event_or_actor_span')
        ids[e['id']]=e
    relation_pairs=set()
    for relation in relations:
        if (not isinstance(relation,dict) or set(relation)!={'child','parent','type'} or
                relation['type']!='embedded_in' or type(relation['child']) is not str or
                type(relation['parent']) is not str or relation['child'] not in ids or
                relation['parent'] not in ids or relation['child']==relation['parent']):
            return held('invalid_relation')
        child,parent=ids[relation['child']],ids[relation['parent']]
        c,p=child['span'],parent['span']
        if not p[0]<=c[0]<c[1]<=p[1] or c==p:
            return held('relation_scope_conflict')
        relation_pairs.add((relation['child'],relation['parent']))
    if len(relation_pairs)!=len(relations):return held('duplicate_relation')
    for i,left in enumerate(events):
        for right in events[i+1:]:
            a,b=left['span'],right['span']
            if a[0]<b[1] and b[0]<a[1]:
                if (left['id'],right['id']) not in relation_pairs and (right['id'],left['id']) not in relation_pairs:
                    return held('overlap_without_relation')
    target=ids.get(case.get('target_event_id')) if type(case.get('target_event_id')) is str else None
    if target is None:return held('missing_target')
    for child_id,parent_id in relation_pairs:
        if target['id']==parent_id:
            actor=target['actor_span'];child=ids[child_id]['span']
            if actor[0]<child[1] and child[0]<actor[1]:
                return held('actor_inside_embedded_event')
    actor=target['actor_span']
    return {'status':'described_under_supplied_graph','surface_actor':text[actor[0]:actor[1]],
            'actual_person':None,'actual_help_occurred':None,'reason':None,
            'evidence':{'event_id':target['id'],'actor_span':actor,
                        'source':target['source'],'origin':'author_supplied_not_verified'}}
