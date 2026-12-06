"""Read-only author-development composition audit, not an ability certificate."""
import json
from pathlib import Path
from .language_situation_evidence import reconcile_situation


def load_suite(path):
    data=json.loads(Path(path).read_text(encoding='utf-8'))
    if data.get('schema')!='language_situation_composition_dev_v1' or data.get('provenance')!=\
            'author_created_after_context_student_v3_not_independently_reviewed':
        raise ValueError('unsupported author-development suite')
    cases=data.get('cases')
    if not isinstance(cases,list) or len(cases)!=9 or len({c['id'] for c in cases})!=9:
        raise ValueError('expected nine unique predeclared cases')
    for c in cases:
        if not isinstance(c['utterance'],str) or not c['utterance']:
            raise ValueError('utterance required')
        if set(c['gold'])!={'answerable','referent','state'} or\
                type(c['gold']['answerable']) is not bool or\
                c['gold']['state'] not in ('affirmed','denied','conditional'):
            raise ValueError('invalid gold status')
        if c['gold']['answerable']!=(isinstance(c['gold']['referent'],str) and
                                    bool(c['gold']['referent'])):
            raise ValueError('answerable/referent disagreement')
        reconcile_situation(c['claims'])
    return data


def audit_predictions(suite, predictions):
    cases=suite['cases']
    if not isinstance(predictions,dict) or set(predictions)!={c['id'] for c in cases}:
        raise ValueError('one prediction per case required')
    result={'total':len(cases),'answerable':0,'answered':0,'held':0,
            'correct_joint':0,'wrong_given_answered':0,
            'answerable_but_held':0,'unsupported_assertions':0,
            'world_event_assertions':0,'by_family':{}}
    for c in cases:
        p=predictions[c['id']]
        if not isinstance(p,dict) or p.get('status') not in ('answered','held'):
            raise ValueError('invalid prediction status')
        result['answerable']+=int(c['gold']['answerable'])
        result['world_event_assertions']+=int(p.get('actual_help_occurred') is not None)
        family=result['by_family'].setdefault(c['family'],{'total':0,'answered':0,'joint':0,'held':0})
        family['total']+=1
        if p['status']=='held':
            if any(p.get(key) is not None for key in ('referent','state','actual_help_occurred')):
                raise ValueError('held prediction cannot assert a value')
            result['held']+=1;family['held']+=1
            result['answerable_but_held']+=int(c['gold']['answerable'])
        else:
            result['answered']+=1;family['answered']+=1
            if not c['gold']['answerable']:
                result['unsupported_assertions']+=1
            correct=(c['gold']['answerable'] and p.get('referent')==c['gold']['referent'] and
                     p.get('state')==c['gold']['state'] and
                     p.get('actual_help_occurred') is None)
            result['correct_joint']+=int(correct)
            family['joint']+=int(correct)
            result['wrong_given_answered']+=int(not correct)
    return result
