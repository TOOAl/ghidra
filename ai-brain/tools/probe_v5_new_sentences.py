#!/usr/bin/env python3
"""Read-only, author-labelled probe of the existing V5 snapshot; no training."""
import hashlib
import json
import sys
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from brain_engine.help_inference_snapshot import load_snapshot
from brain_engine.transfer_audit import audit_transfer
from brain_engine.model_candidate_review import review_role_span


def run():
    path = ROOT/'evaluation/v5_new_sentence_probe_20261108.json'
    snapshot = ROOT/'state/language_understanding/help_role_token_v5_run01/V5-Joint_final.npz'
    raw = path.read_bytes()
    manifest = json.loads(raw)
    model, meta = load_snapshot(snapshot)
    prior_path = ROOT/'state/language_understanding/single_help_trial02/cases.json'
    if hashlib.sha256(prior_path.read_bytes()).hexdigest() != meta['provenance']['dataset_sha256']:
        raise ValueError('training dataset differs from snapshot provenance')
    cases = manifest['cases']
    predictions = []
    rows = []
    for c in cases:
        for role in ('helper', 'recipient'):
            if c['text'].count(c[role]) != 1:
                raise ValueError('expected unique annotated phrase')
        result = model.predict_components(c['text'])
        pred = {role: result[role]['quote'] if result[role]['span'] is not None else None
                for role in ('helper', 'recipient')}
        pred['state'] = result['clause_state']
        pred['id'] = c['id']
        pred['reviews'] = {role: review_role_span(c['text'], {'span': result[role]['span'], 'role': role})
                           for role in ('helper', 'recipient')}
        predictions.append(pred)
        rows.append({'id': c['id'], 'text': c['text'], 'family': c['family'],
                     'gold': json.dumps([c['helper'], c['recipient'], c['state']], ensure_ascii=False)})
    prior = json.loads(prior_path.read_text())
    train = [{'id': c['case_id'], 'text': c['text'], 'family': c['family_id']}
             for c in prior if c['split'] == 'train']
    audit = audit_transfer(train, rows, [{'id': p['id'], 'answer': json.dumps([p['helper'], p['recipient'], p['state']], ensure_ascii=False)
                                      if p['helper'] is not None and p['recipient'] is not None else None}
                                     for p in predictions])
    return {'manifest_sha256': hashlib.sha256(raw).hexdigest(),
            'snapshot_sha256': hashlib.sha256(snapshot.read_bytes()).hexdigest(),
            'predictions': predictions, 'audit': audit, 'author_labels_only': True,
            'no_training_or_selection': True}


if __name__ == '__main__':
    print(json.dumps(run(), ensure_ascii=False, indent=2))
