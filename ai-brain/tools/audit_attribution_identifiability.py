#!/usr/bin/env python3
"""Two hypothetical worlds, one observable claim set; not measured accuracy."""
import json
from audit_language_event_evidential_challenge import ROOT
from reproduce_language_source import reproduce_source
from run_language_negation_scope_trial import rows
from brain_engine.language_negation_scope_trial import RightNeighborEvidenceStudent
from brain_engine.direct_assertion_guard import predict_direct_clause


def audit():
    model=RightNeighborEvidenceStudent(reproduce_source(ROOT),True)
    model.fit(rows())
    text='내가 선배를 도왔다.'
    observed={'utterance':text,'events':[{'event_id':'e1','span':text,
              'attribution':'direct','source':'unverified_capture'}],
              'target_event_id':'e1',
              'claims':[{'variable':'speaker','value':'하린','source':'unverified_capture'},
                        {'variable':'listener','value':'준호','source':'unverified_capture'},
                        {'variable':'utterance_attribution','value':'direct','source':'unverified_capture'}]}
    prediction=predict_direct_clause(model,observed)
    # These are *hypotheses* inaccessible to the predictor, not verified cases.
    worlds=[{'possible_world':'capture_correct','actual_speaker':'하린'},
            {'possible_world':'capture_misattributed','actual_speaker':'서아'}]
    return {'origin':'logical_counterexample_not_real_world_observation',
            'same_observable_input_for_both':True,
            'model_installed':False,
            'prediction_status':prediction['status'],
            'predicted_referent_from_unverified_claim':prediction['referent'],
            'worlds':[dict(w,correct_if_answered=prediction['status']=='answered' and
                               prediction['referent']==w['actual_speaker']) for w in worlds],
            'always_hold_worlds_correctly_answered':0}


if __name__=='__main__':print(json.dumps(audit(),ensure_ascii=False,indent=2))
