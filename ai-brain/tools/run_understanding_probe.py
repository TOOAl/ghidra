#!/usr/bin/env python3
"""Public diagnostic baseline. References are draft labels, not certified truth.

Predictor gets inputs only. It never receives reference labels. This is process
separation, not blind/independent evaluation: both code and public cases are visible.
"""
import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]


def predict(inputs):
    sys.path.insert(0, str(ROOT))
    from brain_engine.availability_language import parse_availability
    predictions = []
    for item in inputs:
        # Current baseline cannot combine context; expose this instead of inventing understanding.
        parsed = parse_availability(item['text'])
        predictions.append({'id': item['id'], 'scope': parsed.get('quantifier', 'unknown'),
                            'purpose': 'unmeasured', 'plan': None,
                            'status': parsed['status'], 'context_used': False})
    return predictions


def evaluate(cases, predictions, references):
    ids = [c['id'] for c in cases]
    if len(set(ids)) != len(ids) or [p['id'] for p in predictions] != ids or set(references) != set(ids):
        raise ValueError('unique matching case/prediction/reference IDs required')
    rows = []
    for case, prediction in zip(cases, predictions):
        reference = references[case['id']]
        matched = prediction['scope'] == reference['scope']
        rows.append({'id': case['id'], 'input': case, 'prediction': prediction,
                     'draft_reference': reference, 'scope_matches_draft': matched,
                     'failure_kind': None if matched else ('abstention_on_answerable_draft_case' if prediction['scope'] == 'unknown' else 'scope_error')})
    return {'schema': 1, 'evaluation_status': 'provisional_against_assistant_draft_labels',
            'split': 'public_diagnostic_not_holdout', 'cases': rows,
            'scope_matches_draft': sum(r['scope_matches_draft'] for r in rows), 'total': len(rows),
            'answerable_under_draft_reference': sum(r['draft_reference']['scope'] != 'unknown' for r in rows),
            'resolved_answerable_cases': sum(r['scope_matches_draft'] and r['draft_reference']['scope'] != 'unknown' for r in rows),
            'abstentions': sum(r['prediction']['scope'] == 'unknown' for r in rows),
            'purpose_evaluated': False, 'planning_evaluated': False, 'learning_evaluated': False,
            'context_combination_implemented': False, 'human_verified_accuracy': None,
            'training_or_model_execution': False, 'ability_improvement_proven': False}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--predict', action='store_true')
    parser.add_argument('--output', type=Path, default=ROOT / 'evaluation/UNDERSTANDING_PROBE_BASELINE.json')
    args = parser.parse_args()
    if args.predict:
        print(json.dumps(predict(json.load(sys.stdin)), ensure_ascii=False))
        return
    input_path = ROOT / 'evaluation/understanding_probe_inputs.json'
    ref_path = ROOT / 'evaluation/understanding_probe_references.json'
    cases = json.loads(input_path.read_text(encoding='utf-8'))
    result = subprocess.run([sys.executable, str(Path(__file__).resolve()), '--predict'],
                            input=json.dumps([{k: c[k] for k in ('id', 'text', 'context')} for c in cases]), text=True, capture_output=True, timeout=15, check=True)
    predictions = json.loads(result.stdout)
    refs = json.loads(ref_path.read_text(encoding='utf-8'))
    report = evaluate(cases, predictions, refs)
    report['provenance'] = {str(p.relative_to(ROOT)): hashlib.sha256(p.read_bytes()).hexdigest()
                            for p in (input_path, ref_path, Path(__file__).resolve(), ROOT / 'brain_engine/availability_language.py')}
    report['limits'] = 'Public author-written diagnostic; parser sees no labels in subprocess, but not independent or blinded evaluation.'
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
    print(f"Draft-reference scope matches: {report['scope_matches_draft']}/{report['total']}. Not human-verified accuracy.")


if __name__ == '__main__':
    main()
