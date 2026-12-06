#!/usr/bin/env python3
"""Read-only structural evidence review of saved V5-Joint before/after traces."""
import hashlib
import json
import sys
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from brain_engine.language_forge_evidence import review_recorded_trial
from verify_v5_prediction_binding import verify


def run(root=ROOT):
    cases_path = root/'state/language_understanding/single_help_trial02/cases.json'
    run_path = root/'state/language_understanding/help_role_token_v5_run01/result.json'
    record = json.loads(run_path.read_text())
    if record['status'] != 'complete' or record['semantic_certified']:
        raise ValueError('expected recorded uncertified complete run')
    if hashlib.sha256(cases_path.read_bytes()).hexdigest() != record['source_sha256'][
            'state/language_understanding/single_help_trial02/cases.json']:
        raise ValueError('data hash differs from recorded run')
    cases = json.loads(cases_path.read_text())
    train = [{'id':c['case_id'],'text':c['text'],'family':c['family_id']}
             for c in cases if c['split']=='train']
    dev = [{'id':c['case_id'],'text':c['text'],'family':c['family_id'],
            'gold':json.dumps([c['helper'],c['recipient']],separators=(',',':'))}
           for c in cases if c['split']=='observed_development']
    condition = next(c for c in record['conditions'] if c['id']=='V5-Joint')
    def preds(stage):
        return [{'id':p['case_id'], 'answer':json.dumps([p['helper'],p['recipient']],separators=(',',':'))
                if p['helper'] is not None and p['recipient'] is not None else None}
                for p in condition['training'][stage]['development']['predictions']]
    base = run_path.parent
    review = review_recorded_trial(train,dev,preds('before'),preds('after'),
                                   (base/'V5-Joint_initial.npz').read_bytes(),
                                   (base/'V5-Joint_final.npz').read_bytes())
    binding = verify(root)
    review['prediction_replay'] = binding['stages']
    review['predictions_bound_to_checkpoints'] = all(
        stage['matches_recorded_predictions'] for stage in binding['stages'].values())
    return review


if __name__=='__main__':
    print(json.dumps(run(),ensure_ascii=False,indent=2))
