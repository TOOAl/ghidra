#!/usr/bin/env python3
"""Score supplied bilingual predictions only after review; never run a model.

Review records are declarations, not identity authentication. Approval must come
from a real person's response, not from the author of the candidate labels.
"""
import argparse
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from brain_engine.learning_lab import digest

RELATIONS = {'entailment', 'contradiction', 'neutral', 'undetermined'}
SUFFICIENCY = {'sufficient', 'needs_context'}
DIFFERENCES = {'none', 'time', 'entity', 'environment', 'unknown'}
SLOTS = {'program_identity', 'environment', 'time', 'person_identity', 'utterance_date'}


def content_digest(case):
    return digest({k: case[k] for k in ('id', 'contrast_group', 'variant', 'texts', 'assumptions')})


def validate_decision(decision):
    if decision.get('relation') not in RELATIONS or decision.get('sufficiency') not in SUFFICIENCY:
        raise ValueError('Invalid relation or sufficiency')
    for key, allowed in (('context_difference', DIFFERENCES), ('missing_slots', SLOTS)):
        values = decision.get(key)
        if not isinstance(values, list) or any(not isinstance(v, str) for v in values):
            raise ValueError(f'Invalid {key}')
        if len(values) != len(set(values)) or not set(values) <= allowed:
            raise ValueError(f'Invalid {key}')
    differences = set(decision['context_difference'])
    if not differences or (len(differences) > 1 and differences & {'none', 'unknown'}):
        raise ValueError('Exclusive context marker mixed with another marker')
    needs = decision['sufficiency'] == 'needs_context'
    if needs != (decision['relation'] == 'undetermined'):
        raise ValueError('Undetermined must accompany needs_context in this pilot')
    if needs != bool(decision['missing_slots']):
        raise ValueError('Missing slots must accompany needs_context')


def score(dataset, supplied):
    if dataset.get('schema') != 2 or dataset.get('relation_direction') != 'A_to_B':
        raise ValueError('Unsupported schema or inference direction')
    cases = dataset['cases']
    ids = [c['id'] for c in cases]
    if not cases or len(ids) != len(set(ids)):
        raise ValueError('Empty dataset or duplicate IDs')
    for case in cases:
        review = case['review']
        if (review.get('status') != 'approved' or not str(review.get('reviewer') or '').strip()
                or review.get('translation_equivalence') != 'approved'):
            raise ValueError(f"{case['id']}: human label AND translation review required")
        if case['content_digest'] != content_digest(case) or review.get('content_digest') != content_digest(case):
            raise ValueError(f"{case['id']}: changed bilingual content; re-review required")
        validate_decision(review['approved'])
    rows = supplied['predictions']
    keys = [(r['id'], r['language']) for r in rows]
    expected = {(id, language) for id in ids for language in ('ko', 'en')}
    if len(keys) != len(set(keys)) or set(keys) != expected:
        raise ValueError('Exactly one prediction per ID/language is required; no missing/extra/duplicates')
    predictions = {}
    for row in rows:
        validate_decision(row)
        predictions[(row['id'], row['language'])] = row
    metrics = {}
    fields = ('relation', 'sufficiency', 'context_difference', 'missing_slots')

    def equal(a, b, field):
        return set(a[field]) == set(b[field]) if field in fields[2:] else a[field] == b[field]

    for language in ('ko', 'en'):
        counts = {field: 0 for field in fields}
        joint = false_conflicts = negative_count = 0
        for case in cases:
            gold, pred = case['review']['approved'], predictions[(case['id'], language)]
            results = [equal(gold, pred, field) for field in fields]
            for field, hit in zip(fields, results):
                counts[field] += int(hit)
            joint += int(all(results))
            if gold['relation'] != 'contradiction':
                negative_count += 1
                false_conflicts += int(pred['relation'] == 'contradiction')
        metrics[language] = {field + '_accuracy': count / len(cases) for field, count in counts.items()}
        metrics[language].update(joint_accuracy=joint / len(cases), false_contradiction_rate=
                                 false_conflicts / negative_count if negative_count else None)
    agreement = sum(all(equal(predictions[(id, 'ko')], predictions[(id, 'en')], f) for f in fields) for id in ids)
    return {'scope': 'Reviewed bilingual development pilot; externally supplied predictions, not inference proof',
            'cases_per_language': len(cases), 'metrics': metrics,
            'cross_language_decision_agreement': agreement / len(cases),
            'agreement_warning': 'Agreement can include shared errors; not translation quality or correctness proof.',
            'dataset_digest': digest(dataset), 'predictions_digest': digest(supplied), 'production_promoted': False}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--dataset', type=Path, default=ROOT / 'evaluation/bilingual_context_review.json')
    parser.add_argument('--predictions', type=Path, required=True)
    args = parser.parse_args()
    try:
        report = score(json.loads(args.dataset.read_text()), json.loads(args.predictions.read_text()))
    except (ValueError, KeyError, TypeError) as exc:
        parser.exit(2, f'Blocked: {exc}\n')
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()
