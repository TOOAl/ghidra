#!/usr/bin/env python3
"""Read-only prerequisite review for the existing developmental experiment."""
import json
import sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from brain_engine.language_forge_acceptance import load_contract,assess_receipt
from review_language_forge_dev_run import review


def inspect():
    contract=load_contract(ROOT/'evaluation/language_forge_acceptance_v2.json')
    result_path=ROOT/'state/language_understanding/forge_stop_state_encoder_20261108/result.json'
    observed=json.loads(result_path.read_text())
    if observed['status']!='complete' or observed['promotion_eligible'] is not False:
        raise ValueError('expected complete development-only run')
    axes=review(result_path)
    receipt={
        'seed_and_update_budget':{'status':'verified','reference':'recorded development config and training updates in '+str(result_path)},
        'updates_and_exposures_logged':{'status':'verified','reference':'recorded per-condition training counters in '+str(result_path)},
        'role_pair_and_scope_and_joint_counts':{'status':'verified','reference':'read-only axis audit in tools/review_language_forge_dev_run.py'},
        'total_answered_wrong_held_per_arm':{'status':'verified','reference':'development counts and 6-case probe in '+str(result_path)},
        'no_role_scope_joint_regression':{'status':'blocked','reference':'development axis regressions in tools/review_language_forge_dev_run.py'},
        'joint_gain_observed':{'status':'blocked','reference':'baseline joint 17/24; both variants below baseline'},
        'evaluation_cases_sha256_before_prediction':{'status':'missing','reference':'exposed development set; no independent precommit proof'},
        'independent_label_review_record':{'status':'missing','reference':'case labels are author proposals'},
        'explicit_user_approval':{'status':'missing','reference':'no language checkpoint promotion approval'}
    }
    assessed=assess_receipt(contract,receipt)
    return {'case':'state_weight_and_state_encoder_development',
            'baseline_axes':axes['baseline'], 'candidates':axes['reviews'],
            'acceptance':assessed,'evidence_is_partial':True}


if __name__=='__main__':
    print(json.dumps(inspect(),ensure_ascii=False,indent=2))
