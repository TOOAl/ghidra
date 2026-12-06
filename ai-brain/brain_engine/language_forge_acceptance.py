"""Fail-closed acceptance checklist for language experiments; no installation API.

Receipts are descriptions of evidence, not an authority to certify copyright,
independent review, or genuine meaning. Missing proof remains missing.
"""
import json
from pathlib import Path

STAGES=('P0','P1','P2','P3','P4')
BASE_CRITICAL={
    'P0':{'training_sources_and_rights_review','baseline_checkpoint_sha256'},
    'P1':{'independent_label_review_record','exposure_inventory'},
    'P2':{'baseline_and_candidate_same_cases','checkpoint_and_prediction_replay'},
    'P3':{'total_answered_wrong_held_per_arm','no_role_scope_joint_regression'},
    'P4':{'independent_reviewer_signoff','rollback_plan','explicit_user_approval'},
}
CONTEXT_REQUIRED={
    'P0':{'situation_variables_claims_and_sources_defined'},
    'P1':{'context_attribution_and_family_sealed_before_outputs'},
    'P2':{'situation_input_and_checkpoint_replay'},
    'P3':{'joint_context_reference_scope_and_coverage_counts',
          'unsupported_world_claim_rate_and_conflict_holds'},
    'P4':{'cross_language_and_code_context_review'},
}


def load_contract(path):
    contract=json.loads(Path(path).read_text(encoding='utf-8'))
    if not isinstance(contract,dict) or contract.get('schema') not in (
            'language_forge_acceptance_v1','language_forge_acceptance_v2'):
        raise ValueError('unsupported contract')
    stages=contract.get('stages')
    if not isinstance(stages,list) or tuple(s.get('id') for s in stages if isinstance(s,dict))!=STAGES or len(stages)!=len(STAGES):
        raise ValueError('stage inventory must be P0..P4')
    names=set()
    for stage in stages:
        required=stage.get('required')
        if not isinstance(required,list) or not required or any(not isinstance(x,str) or not x or x in names for x in required):
            raise ValueError('required evidence names must be unique and nonempty')
        names.update(required)
        if (contract['schema']=='language_forge_acceptance_v2' and
                not (CONTEXT_REQUIRED[stage['id']]|BASE_CRITICAL[stage['id']])<=set(required)):
            raise ValueError('context evidence cannot be omitted from v2: '+stage['id'])
    return contract


def assess_receipt(contract, verified_evidence):
    """Require actual reviewer/validator receipts; caller statements never install.

    `verified_evidence` maps criterion name to {status, reference}. `status`
    can only be verified/blocked/missing. An unchecked string cannot pass.
    External certification must be done outside this function.
    """
    if not isinstance(verified_evidence,dict):raise ValueError('evidence mapping required')
    required={x for s in contract['stages'] for x in s['required']}
    if set(verified_evidence)-required:raise ValueError('unknown evidence criterion')
    stages=[]
    for stage in contract['stages']:
        problems=[]
        for key in stage['required']:
            value=verified_evidence.get(key)
            if value is None:
                problems.append({'criterion':key,'reason':'missing_receipt'})
            elif (not isinstance(value,dict) or set(value)!={'status','reference'} or
                  value['status'] not in ('verified','blocked','missing') or
                  not isinstance(value['reference'],str) or not value['reference'].strip()):
                raise ValueError('structured receipt with reference required: '+key)
            elif value['status']!='verified':
                problems.append({'criterion':key,'reason':value['status']})
        stages.append({'id':stage['id'],'status':'ready_for_review' if not problems else 'blocked',
                       'problems':problems})
    return {'stages':stages,'unresolved_count':sum(len(s['problems']) for s in stages),
            'decision':'halt_and_collect_evidence' if any(s['problems'] for s in stages)
                       else 'requires_external_audit_and_user_approval',
            'may_install_weights':False,'semantic_understanding_certified':False}
