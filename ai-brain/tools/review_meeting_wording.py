#!/usr/bin/env python3
"""Wording audit using unchanged parser. No accuracy or naturalness score."""
import hashlib
import json
from pathlib import Path
import sys
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from brain_engine.meeting_request import parse_meeting_request


def audit(cases):
    ids = [item['id'] for item in cases]
    if len(set(ids)) != len(ids):
        raise ValueError('duplicate case IDs')
    rows = []
    for item in cases:
        if item['origin'] != 'assistant_authored_synthetic':
            raise ValueError('this audit contains author-written cases only')
        if item['naturalness_review'] not in ('pending_user', 'user_flagged_duration_expression'):
            raise ValueError('no approved naturalness labels exist in this audit')
        # Predictor receives the original text, not category, notes or review labels.
        result = parse_meeting_request(item['text'])
        rows.append({'case': item, 'prediction': result,
                     'observation': 'parsed_in_supported_grammar' if result['status'] == 'parsed_within_request_grammar'
                     else 'unresolved_not_understanding_success'})
    return {'status': 'public_author_written_wording_audit', 'cases': rows,
            'naturalness_accuracy': None, 'semantic_accuracy': None,
            'real_user_utterance_count': 0, 'naturalness_approved_count': 0,
            'learning_or_generalization_proven': False,
            'limits': ['No corpus frequency study or independent naturalness review',
                       'W01/W02 differ in duration wording only',
                       'W03 adds approximation; do not equate with exact duration',
                       'W04 is a grammar control, not an everyday-usage benchmark']}


def main():
    inputs = ROOT / 'evaluation/meeting_wording_review_inputs.json'
    report = audit(json.loads(inputs.read_text(encoding='utf-8')))
    report['provenance'] = {str(p.relative_to(ROOT)): hashlib.sha256(p.read_bytes()).hexdigest()
                            for p in (inputs, Path(__file__), ROOT/'brain_engine/meeting_request.py')}
    path = ROOT / 'evaluation/MEETING_WORDING_REVIEW.json'
    path.write_text(json.dumps(report,ensure_ascii=False,indent=2)+'\n', encoding='utf-8')
    for row in report['cases']:
        print(row['case']['id'],row['observation'])


if __name__ == '__main__':
    main()
