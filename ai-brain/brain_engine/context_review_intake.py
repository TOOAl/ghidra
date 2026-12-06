"""Structural intake for independently authored context challenges.

Validation does NOT authenticate the reviewer, copyright, privacy, or semantics;
accepted structure cannot authorize training, evaluation claims or deployment.
"""
import hashlib
import json
from .context_benchmark import validate_case

REQUIRED_META=('author_affiliation','prior_exposure','rights_reference','source_reference',
               'privacy_review_reference','creation_method')


def inspect_packet(packet,exposed_utterances=()):
    if not isinstance(packet,dict) or set(packet)!= {'schema','metadata','cases'} or packet['schema']!='context_review_v1':
        raise ValueError('invalid packet schema')
    meta=packet['metadata']
    if not isinstance(meta,dict) or set(meta)!=set(REQUIRED_META) or any(
            type(meta[k]) is not str or not meta[k].strip() for k in REQUIRED_META):
        raise ValueError('complete provenance statements required')
    if meta['prior_exposure'] not in ('no','yes','unsure'):
        raise ValueError('prior exposure must be explicit')
    cases=packet['cases']
    if not isinstance(cases,list) or not 1<=len(cases)<=100:
        raise ValueError('bounded nonempty review required')
    ids=set();texts=set();exposed=set(exposed_utterances)
    if any(type(text) is not str for text in exposed):raise ValueError('invalid exposure list')
    for case in cases:
        validate_case(case)
        if case['id'] in ids:raise ValueError('duplicate case id')
        ids.add(case['id']);texts.add(case['utterance'])
    digest=hashlib.sha256(json.dumps(packet,ensure_ascii=False,sort_keys=True,
                                    separators=(',',':')).encode('utf-8')).hexdigest()
    return {'schema':'context_review_intake_result_v1','packet_sha256':digest,
            'case_count':len(cases),'prior_exposure_claim':meta['prior_exposure'],
            'known_utterance_overlap':len(texts & exposed),
            'structure_valid':True,'independence_verified':False,'rights_certified':False,
            'semantic_certified':False,'may_train':False,'may_install_weights':False,
            'eligible_for_blind_score':False,
            'next_action':'manual_reviewer_identity_rights_and_independent_labels_review'}
