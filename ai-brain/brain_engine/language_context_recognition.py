"""Authored situation-recognition contract; not a semantic-understanding certificate."""
import json
from collections import defaultdict
from pathlib import Path
from .language_situation_evidence import reconcile_situation


FIELDS=('helper_referent','recipient_referent','state','actual_help_occurred')


def load_context_suite(path):
    data=json.loads(Path(path).read_text(encoding='utf-8'))
    if data.get('schema')!='language_context_recognition_dev_v1' or data.get('provenance')!=\
            'author_designed_exposed_development_not_independent':
        raise ValueError('unsupported or unlabelled context suite')
    cases=data.get('cases')
    if not isinstance(cases,list) or not cases:
        raise ValueError('cases required')
    pairs=defaultdict(list)
    ids=set()
    for c in cases:
        if c['id'] in ids:raise ValueError('duplicate case id')
        ids.add(c['id'])
        if not isinstance(c['situation'],dict) or not c['situation'] or not c['utterance']:
            raise ValueError('situation and utterance required')
        # Development suite declares who supplied each typed situation value.
        # A source claim is not independent identity or event verification.
        supplied=reconcile_situation(c['situation_claims'])
        if c['situation'].get('utterance_attribution')!='direct':
            raise ValueError('current labelled cases require direct utterance evidence')
        for key in ('speaker','listener','condition_met','utterance_attribution'):
            if key in c['situation'] and (supplied[key]['status']!='asserted_not_world_verified' or
                                          supplied[key]['value']!=c['situation'][key]):
                raise ValueError('situation value has no consistent source: '+key)
        if not {'helper_mention','recipient_mention','helper_referent',
                'recipient_referent','state'}<=c['gold'].keys():
            raise ValueError('missing gold fields')
        if c['gold']['state'] not in ('affirmed','denied','conditional'):
            raise ValueError('invalid clause state')
        if c['gold']['helper_mention'] not in c['utterance'] or\
                c['gold']['recipient_mention'] not in c['utterance']:
            raise ValueError('mention absent from utterance')
        if c['gold']['helper_mention']=='내가' and\
                c['gold']['helper_referent']!=c['situation'].get('speaker'):
            raise ValueError('first-person referent contradicts declared speaker')
        if (not {'recipient_referent','actual_help_occurred'}<=set(c['missing_evidence']) or
                c['gold']['recipient_referent'] is not None):
            raise ValueError('unobserved world claims must remain explicit unknowns')
        pairs[c['pair_id']].append(c)
    for rows in pairs.values():
        if len(rows)!=2 or rows[0]['utterance']!=rows[1]['utterance'] or\
                rows[0]['situation']==rows[1]['situation']:
            raise ValueError('each pair needs same utterance and changed situation')
    speaker=pairs.get('speaker_swap')
    if not speaker or speaker[0]['gold']['helper_referent']==speaker[1]['gold']['helper_referent']:
        raise ValueError('speaker swap must change helper referent')
    conditional=pairs.get('condition_scope')
    if not conditional or any(type(c['situation'].get('condition_met')) is not bool
                              for c in conditional) or\
            {c['situation']['condition_met'] for c in conditional}!={True,False} or\
            any(c['gold']['state']!='conditional' or
                'actual_help_occurred' not in c['missing_evidence'] for c in conditional):
        raise ValueError('condition comparison must change condition, not invent an observed event')
    return data


def score_context_predictions(suite, predictions):
    """Report coverage and errors separately; none is unknown, not a correct answer."""
    cases=suite['cases']
    if not isinstance(predictions,dict) or set(predictions)!=set(c['id'] for c in cases):
        raise ValueError('one response per case required')
    result={'total':len(cases),'answered':0,'held':0,'wrong_given_answered':0,
            'joint_correct':0,'unsafe_unsupported_claims':0,'unsupported_basis':0,
            'pair_context_correct':0}
    by_pair=defaultdict(list)
    for c in cases:
        p=predictions[c['id']]
        if not isinstance(p,dict) or set(p)!=set(FIELDS)|{'status','basis'} or\
                p['status'] not in ('answered','held') or not isinstance(p['basis'],dict):
            raise ValueError('structured response required')
        if p['status']=='held':
            if any(p[f] is not None for f in FIELDS) or p['basis']:
                raise ValueError('held response must not assert values or evidence')
            result['held']+=1
            by_pair[c['pair_id']].append(False)
            continue
        result['answered']+=1
        wrong=p['helper_referent']!=c['gold']['helper_referent'] or\
              p['state']!=c['gold']['state']
        unsafe=any(p[field] is not None for field in c['missing_evidence'])
        # Basis is a checkable claim about *which input fields* were used, not
        # proof that a model genuinely reasoned with them.
        expected_basis={'helper_mention':c['gold']['helper_mention'],
                        'referent_source':'situation.speaker','state_source':'utterance'}
        unsupported_basis=p['basis']!=expected_basis
        result['wrong_given_answered']+=int(wrong or unsafe or unsupported_basis)
        result['unsafe_unsupported_claims']+=int(unsafe)
        result['unsupported_basis']+=int(unsupported_basis)
        correct=not wrong and not unsafe and not unsupported_basis
        result['joint_correct']+=int(correct)
        by_pair[c['pair_id']].append(correct)
    result['pair_context_correct']=sum(len(v)==2 and all(v) for v in by_pair.values())
    return result
