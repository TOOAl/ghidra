#!/usr/bin/env python3
"""Re-run stored V5 snapshots against the exact recorded development texts.

Read-only; no training, new labels, or promotion. Requires local NPZ artifacts.
"""
import hashlib
import json
import sys
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from brain_engine.help_inference_snapshot import load_snapshot


def verify(root=ROOT):
    cases_path = root/'state/language_understanding/single_help_trial02/cases.json'
    run_dir = root/'state/language_understanding/help_role_token_v5_run01'
    report = json.loads((run_dir/'result.json').read_text())
    if report['status'] != 'complete' or report['semantic_certified']:
        raise ValueError('expected complete uncertified report')
    digest = hashlib.sha256(cases_path.read_bytes()).hexdigest()
    if report['source_sha256']['state/language_understanding/single_help_trial02/cases.json'] != digest:
        raise ValueError('case file differs from recorded trial')
    cases = [c for c in json.loads(cases_path.read_text()) if c['split']=='observed_development']
    entry = next(c for c in report['conditions'] if c['id']=='V5-Joint')
    stages = {}
    for stage in ('initial','final'):
        snapshot_path = run_dir/('V5-Joint_'+stage+'.npz')
        if hashlib.sha256(snapshot_path.read_bytes()).hexdigest() != entry['snapshots'][stage]['sha256']:
            raise ValueError('snapshot hash differs from recorded run')
        model, meta = load_snapshot(snapshot_path)
        if (meta['provenance'].get('dataset_sha256') != digest or
            meta['provenance'].get('condition') != 'V5-Joint' or
            meta['provenance'].get('stage') != stage):
            raise ValueError('snapshot provenance mismatch')
        label = 'before' if stage == 'initial' else 'after'
        recorded = entry['training'][label]['development']['predictions']
        if [p['case_id'] for p in recorded] != [c['case_id'] for c in cases]:
            raise ValueError('prediction IDs/order mismatch')
        differences = []
        for c, row in zip(cases, recorded):
            output = model.predict_components(c['text'])
            rerun = {'helper':output['helper']['span'], 'recipient':output['recipient']['span'],
                     'state':output['clause_state']}
            if any(rerun[key] != row[key] for key in rerun):
                differences.append(c['case_id'])
        stages[stage] = {'total':len(cases), 'mismatched_case_ids':differences,
                         'matches_recorded_predictions': not differences}
    return {'cases_sha256':digest, 'stages':stages, 'read_only':True,
            'independent_evaluation_proven':False,
            'training_provenance_proven':False}


if __name__ == '__main__':
    print(json.dumps(verify(),ensure_ascii=False,indent=2))
