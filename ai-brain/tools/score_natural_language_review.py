#!/usr/bin/env python3
"""Score externally supplied predictions only after explicit human review.

This validates review records, not a person's identity. It cannot prove that
review occurred. Never manufacture approval records or call this model inference.
"""
import argparse
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from brain_engine.learning_lab import digest

LABELS = ('compatible', 'contradiction', 'context_difference', 'needs_context')


def content_digest(case):
    return digest({k: case[k] for k in ('id', 'family', 'a', 'b', 'evaluation_assumption')})


def score(dataset, predictions):
    cases = dataset['cases']
    if not cases:
        raise ValueError('No cases to score')
    ids = [c['id'] for c in cases]
    if len(ids) != len(set(ids)):
        raise ValueError('Duplicate case IDs')
    for case in cases:
        review = case['review']
        if review.get('status') != 'approved' or not str(review.get('reviewer') or '').strip():
            raise ValueError(f"{case['id']}: pending human review; draft labels cannot be scored")
        if review.get('approved_label') not in LABELS:
            raise ValueError(f"{case['id']}: invalid approved label")
        if case['content_digest'] != content_digest(case) or review.get('content_digest') != content_digest(case):
            raise ValueError(f"{case['id']}: changed case; human re-review required")
    items = predictions['predictions']
    predicted_ids = [p['id'] for p in items]
    if len(predicted_ids) != len(set(predicted_ids)) or set(predicted_ids) != set(ids):
        raise ValueError('Predictions must match all case IDs exactly, once each')
    if any(p.get('label') not in LABELS for p in items):
        raise ValueError('Invalid prediction label')
    by_id = {p['id']: p['label'] for p in items}
    matrix = [[0] * len(LABELS) for _ in LABELS]
    for c in cases:
        matrix[LABELS.index(c['review']['approved_label'])][LABELS.index(by_id[c['id']])] += 1
    supported = [row[i] / sum(row) for i, row in enumerate(matrix) if sum(row)]
    negatives = sum(sum(row) for i, row in enumerate(matrix) if i != 1)
    return {'scope': 'review pilot, not held-out; externally supplied predictions, not inference proof',
            'cases': len(cases), 'accuracy': sum(matrix[i][i] for i in range(4)) / len(cases),
            'macro_supported_class_accuracy': sum(supported) / len(supported),
            'false_contradiction_rate': sum(row[1] for i, row in enumerate(matrix) if i != 1) / negatives if negatives else None,
            'labels': LABELS, 'confusion': matrix, 'dataset_digest': digest(dataset),
            'predictions_digest': digest(predictions), 'production_promoted': False}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--dataset', type=Path, default=ROOT / 'evaluation/natural_language_review.json')
    parser.add_argument('--predictions', type=Path, required=True)
    args = parser.parse_args()
    try:
        result = score(json.loads(args.dataset.read_text()), json.loads(args.predictions.read_text()))
    except (ValueError, KeyError, TypeError) as exc:
        parser.exit(2, f'Blocked: {exc}\n')
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()
