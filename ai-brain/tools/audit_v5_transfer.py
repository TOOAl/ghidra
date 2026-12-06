#!/usr/bin/env python3
"""Re-audit recorded V5 predictions; does not train or generate new predictions."""
import hashlib
import json
import sys
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from brain_engine.transfer_audit import audit_transfer


def audit(cases_path, result_path):
    cases = json.loads(cases_path.read_text())
    results = json.loads(result_path.read_text())
    if results['status'] != 'complete' or results['semantic_certified']:
        raise ValueError('expected complete uncertified run')
    recorded = results['source_sha256']['state/language_understanding/single_help_trial02/cases.json']
    if hashlib.sha256(cases_path.read_bytes()).hexdigest() != recorded:
        raise ValueError('case data differs from recorded run')
    train = [{'id': c['case_id'], 'text': c['text'], 'family': c['family_id']}
             for c in cases if c['split'] == 'train']
    dev = [c for c in cases if c['split'] == 'observed_development']
    rows = [{'id': c['case_id'], 'text': c['text'], 'family': c['family_id'],
             'gold': json.dumps([c['helper'], c['recipient']], separators=(',', ':'))}
            for c in dev]
    summary = {}
    for condition in results['conditions']:
        predictions = condition['training']['after']['development']['predictions']
        proposed = [{'id': p['case_id'], 'answer': json.dumps([p['helper'], p['recipient']], separators=(',', ':'))}
                    for p in predictions]
        summary[condition['id']] = audit_transfer(train, rows, proposed)
    return {'cases_sha256': recorded, 'development_label_review': 'author_proposal_not_independently_reviewed',
            'already_observed_development': True, 'conditions': summary}


if __name__ == '__main__':
    print(json.dumps(audit(ROOT/'state/language_understanding/single_help_trial02/cases.json',
                           ROOT/'state/language_understanding/help_role_token_v5_run01/result.json'),
                     ensure_ascii=False, indent=2))
