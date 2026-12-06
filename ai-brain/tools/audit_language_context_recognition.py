#!/usr/bin/env python3
"""Expose the existing text-only model's situation-recognition limitation, without pretending to solve it."""
import json
import sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from brain_engine.language_context_recognition import load_context_suite, score_context_predictions
from brain_engine.language_workshop import LanguageWorkshop
from brain_engine.help_inference_snapshot import load_snapshot


def main():
    suite=load_context_suite(ROOT/'evaluation/language_context_recognition_dev_v1.json')
    job=LanguageWorkshop(ROOT).status()
    if job['status']!='complete' or not job.get('restored_receipt'):
        raise SystemExit('validated local workshop receipt required')
    folder=ROOT/'state/language_understanding/workshop_runs'/job['id']
    receipt=json.loads((folder/'result.json').read_text())
    arm=next(a for a in receipt['conditions'] if a['state_weight']==0.3)
    model,_=load_snapshot(folder/arm['snapshot']['filename'])
    seen={}
    for c in suite['cases']:
        if c['utterance'] not in seen:
            p=model.predict_components(c['utterance'])
            seen[c['utterance']]={'helper_mention':p['helper']['quote'],
                                  'recipient_mention':p['recipient']['quote'],
                                  'state':p['clause_state']}
    # No referent inference is implemented: a raw span or a confident sentence
    # is never promoted to a person-in-the-situation without evidence.
    held={c['id']:{'status':'held','helper_referent':None,'recipient_referent':None,
                    'state':None,'actual_help_occurred':None,'basis':{}} for c in suite['cases']}
    print(json.dumps({'source':'exposed_authored_development_not_independent',
                      'model_received_situation':False,'referent_recognition_supported':False,
                      'same_utterance_predictions':seen,
                      'safe_interface_score':score_context_predictions(suite,held),
                      'note':'Text-only model has no situation input; held is a coverage failure, not understanding.'},
                     ensure_ascii=False,indent=2))


if __name__=='__main__':main()
