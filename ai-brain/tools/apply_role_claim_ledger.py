"""Development-only application to the received three-sentence ledger.

A narrow recognizer now proposes clause/scope spans; unsupported inputs are
abstained, never silently segmented by a sentence ID. No gold certification.
"""
import json
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from brain_engine.role_claim_pipeline import apply_role_claims
from brain_engine.automatic_help_scope import analyze_help_scope


def apply_ledger(path):
    data = json.loads(Path(path).read_text(encoding='utf-8'))
    if data.get('purpose') != 'developmental_disagreement_preservation_not_gold':
        raise ValueError('not a development ledger')
    results = {}
    for case in data['sentences']:
        text = case['text']
        analysis = analyze_help_scope(text)
        if analysis['status'] != 'partial':
            results[case['id']] = {'status': 'abstain', 'reason': analysis['reason']}
            continue
        result = apply_role_claims(text, analysis['predicate_span'], analysis['clauses'],
            [{'id': c['answer_block'], 'direct_argument_surface': c['direct_argument_surface'],
              'outcome_goal_surface': c['outcome_goal_surface']} for c in case['claims']])
        result['scope'] = analysis['scope']
        result['scope_verified'] = False
        result['clauses'] = analysis['clauses']
        results[case['id']] = result
    return results


if __name__ == '__main__':
    print(json.dumps(apply_ledger(sys.argv[1]), ensure_ascii=False, indent=2))
