"""Evidence-linked candidate adapter, not a natural-language interpreter.

Offsets and shape are checked. Entailment, entity resolution and tense are not.
No candidate is certified or sent to training/production by this adapter.
"""
from copy import deepcopy
from .evidence_relation_probe import EvidenceRelationProbe

ROLES={'help':('helper','recipient'),'open':('object',)}
MODES={'oracle_annotation','unverified_candidate'}


def _fields(obj,fields):
    if not isinstance(obj,dict) or set(obj)!=set(fields):
        raise ValueError('unexpected or missing fields')


def _span(span,text,container=None):
    _fields(span,{'start','end','quote'})
    a,b=span['start'],span['end']
    if type(a) is not int or type(b) is not int or not 0<=a<b<=len(text):
        raise ValueError('invalid codepoint offsets')
    if not isinstance(span['quote'],str) or text[a:b]!=span['quote']:
        raise ValueError('quote mismatch')
    if container is not None and not container['start']<=a<b<=container['end']:
        raise ValueError('argument outside evidence')
    return span['quote']


def _relation(relation,text,evidence):
    _fields(relation,{'predicate','arguments'})
    predicate=relation['predicate']
    if not isinstance(predicate,str) or predicate not in ROLES:raise ValueError('unsupported predicate')
    roles=ROLES[predicate]
    _fields(relation['arguments'],roles)
    return (predicate,)+tuple(_span(relation['arguments'][role],text,evidence) for role in roles)


def diagnose_candidate(document,records,query,*,mode):
    """Run a supplied interpretation; mode describes provenance, never correctness."""
    if mode not in MODES:raise ValueError('explicit candidate provenance mode required')
    _fields(document,{'source_id','text'})
    if any(not isinstance(document[k],str) or not document[k].strip() for k in document):
        raise ValueError('nonblank document strings required')
    if not isinstance(records,list):raise ValueError('records must be a list')
    text=document['text'];ids=set();prepared=[];links={}
    for record in records:
        if not isinstance(record,dict):raise ValueError('record must be an object')
        kind=record.get('kind')
        if kind not in {'asserted_positive','asserted_negative','conditional'}:raise ValueError('unsupported kind')
        fields={'id','kind','evidence'}|({'premise','conclusion'} if kind=='conditional' else {'relation'})
        _fields(record,fields)
        key=record['id']
        if not isinstance(key,str) or not key.strip() or key in ids:raise ValueError('unique nonblank record id required')
        ids.add(key)
        _span(record['evidence'],text)
        links[key]={'source_id':document['source_id'],'evidence':deepcopy(record['evidence'])}
        if kind=='conditional':
            prepared.append((key,kind,_relation(record['premise'],text,record['evidence']),
                              _relation(record['conclusion'],text,record['evidence'])))
        else:prepared.append((key,kind,_relation(record['relation'],text,record['evidence'])))
    # Build only after all candidate records pass shape/offset validation.
    probe=EvidenceRelationProbe()
    for item in prepared:
        key,kind=item[:2]
        if kind=='conditional':probe.add_rule(key,item[2],item[3])
        else:probe.add_fact(key,item[2],positive=kind=='asserted_positive')
    judgment=probe.query(query)
    # The underlying probe cannot establish whether its structured inputs came from text.
    judgment['mode']='candidate_interpretation_diagnostic'
    return {'candidate_provenance':mode,'structural_validation_passed':True,
            'semantic_validated':False,'evaluation_ready':False,'training_authorized':False,
            'judgment':judgment,'evidence_links':links,
            'limitations':['Quoted text exists, but does not certify scope, polarity or participant roles.',
                'Argument surface strings are atom identities; coreference, event identity, time and normalization unresolved.',
                'This adapter neither generates interpretations nor handles ambiguity coverage.',
                'No world verification, training or operational action authorization.']}
