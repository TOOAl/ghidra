"""Single help-clause candidate output, component scoring and restricted adapter.

No parsing or learned prediction. This contract is not semantic certification.
Multiple clauses/events and a conditional consequent are out of scope.
"""
from copy import deepcopy
from .relation_interpretation_contract import _fields, _span

STATES={'affirmed','denied','conditional','unresolved'}


def validate_output(text,output):
    if not isinstance(text,str) or not text:raise ValueError('nonempty source text required')
    _fields(output,{'helper','recipient','clause_state','evidence'})
    state=output['clause_state']
    if not isinstance(state,str) or state not in STATES:raise ValueError('unsupported clause state')
    evidence=output['evidence']
    if evidence is not None:_span(evidence,text)
    for role in ['helper','recipient']:
        span=output[role]
        if span is not None:
            if evidence is None:raise ValueError('roles require evidence')
            _span(span,text,evidence)
    if state!='unresolved' and evidence is None:raise ValueError('resolved state requires evidence')
    complete=state!='unresolved' and all(output[role] is not None for role in ['helper','recipient'])
    return {'structural_validation_passed':True,'complete':complete,
            'semantic_validated':False,'world_truth_verified':False}


def to_fact_records(text,output,*,record_id):
    """Candidate facts only. Conditional roles are retained but no fact is emitted."""
    validation=validate_output(text,output)
    if not isinstance(record_id,str) or not record_id.strip():raise ValueError('record id required')
    state=output['clause_state']
    records=[]
    if not validation['complete']:reason='incomplete_interpretation'
    elif state=='conditional':reason='conditional_role_not_asserted_occurrence_no_consequent_supplied'
    else:
        reason='unverified_candidate_fact_not_world_fact'
        records=[{'id':record_id,'kind':'asserted_positive' if state=='affirmed' else 'asserted_negative',
                  'evidence':deepcopy(output['evidence']),
                  'relation':{'predicate':'help','arguments':{role:deepcopy(output[role]) for role in ['helper','recipient']}}}]
    return {'records':records,'reason':reason,'retained_interpretation':deepcopy(output),
            'validation':validation,'training_authorized':False,'evaluation_ready':False}


def compare_outputs(text,prediction,target):
    """Exact authored-target agreement, not an independent meaning judgment.

None is unannotated/abstained, never an automatically correct role answer.
Unresolved state targets are not supervised in this restricted scorer.
"""
    validate_output(text,prediction);validate_output(text,target)
    metrics={}
    for role in ['helper','recipient']:
        metrics[role]={'supervised':target[role] is not None,
                       'correct':target[role] is not None and prediction[role]==target[role]}
    metrics['clause_state']={'supervised':target['clause_state']!='unresolved',
                            'correct':target['clause_state']!='unresolved' and prediction['clause_state']==target['clause_state']}
    metrics['evidence']={'supervised':target['evidence'] is not None,
                         'correct':target['evidence'] is not None and prediction['evidence']==target['evidence']}
    supervised_complete=all(metrics[field]['supervised'] for field in ['helper','recipient','clause_state'])
    return {'components':metrics,'joint_supervised':supervised_complete,
            'joint_correct':supervised_complete and all(metrics[field]['correct'] for field in ['helper','recipient','clause_state']),
            'joint_definition':'helper, recipient and clause state exact; evidence scored separately',
            'semantic_certified':False}
