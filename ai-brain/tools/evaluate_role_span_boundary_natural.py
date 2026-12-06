#!/usr/bin/env python3
"""Evaluate guarded role-span boundary repair on natural Korean NER text.

Input is the Konec development TSV (CC BY-SA 4.0), which must be obtained
separately. Only aggregate metrics and hashes are written; raw corpus text is
never copied to the output artifact. NER boundary compatibility is NOT a gold
helper/recipient or semantic-role evaluation.
"""
import argparse
import hashlib
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from brain_engine.help_inference_snapshot import load_snapshot
from brain_engine.role_span_boundary_repair import repair_one_character_person_fragment

KONEC_DEV_SHA256 = '5345b4a62802307c71070c0666a04b454525dd1d13035b3853d883c62d4a7195'
KONEC_REPO = 'https://github.com/korean-named-entity/konec'
KONEC_COMMIT = 'b6c98a457f9b13379a815bb153ae94dee2872cd4'
KONEC_LICENSE = 'Konec repository License.md: CC BY-SA 4.0; upstream KLUE/Wikitree/NSMC rights not independently resolved'


def load_konec_dev(path):
    rows = []
    case_id = text = None
    chars, tags = [], []

    def flush():
        nonlocal case_id, text, chars, tags
        if case_id is None:
            return
        reconstructed = ''.join(chars)
        if reconstructed != text or len(tags) != len(text):
            raise ValueError(f'character/tag alignment mismatch: {case_id}')
        spans = []
        i = 0
        while i < len(tags):
            label = tags[i]
            if label.startswith('B-PS_'):
                end, kind = i + 1, label[2:]
                while end < len(tags) and tags[end] == 'I-' + kind:
                    end += 1
                spans.append([i, end])
                i = end
            else:
                i += 1
        rows.append({'case_id': case_id, 'text': text, 'person_spans': spans})
        case_id = text = None
        chars, tags = [], []

    for line in Path(path).read_text(encoding='utf-8').splitlines():
        if line.startswith('## klue-ner-v1_'):
            flush()
            metadata = line[3:]
            case_id, text = metadata.split('\t', 1)
        elif line.startswith('##') or not line:
            if not line:
                flush()
        elif '\t' in line and case_id is not None:
            char, tag = line.split('\t', 1)
            chars.append(char)
            tags.append(tag)
    flush()
    return rows


def evaluate_v5(model, rows, max_bytes):
    totals = {'sentences': 0, 'role_spans': 0, 'raw_exact_any_person': 0,
              'raw_overlaps_person': 0, 'repaired_exact_any_person': 0,
              'repaired_overlaps_person': 0, 'repair_attempts': 0,
              'repairs_matching_person': 0, 'repairs_not_matching_person': 0,
              'no_person_mentions': 0, 'over_byte_limit': 0}
    for row in rows:
        text, persons = row['text'], row['person_spans']
        if len(text.encode('utf-8')) > max_bytes:
            totals['over_byte_limit'] += 1
            continue
        totals['sentences'] += 1
        if not persons:
            totals['no_person_mentions'] += 1
        person_tuples = [tuple(s) for s in persons]
        for question in (model.helper_question, model.recipient_question):
            pred = model.predict(text, question)['span']
            if pred is None:
                continue
            totals['role_spans'] += 1
            p = tuple(pred)
            overlaps = any(p[0] < q[1] and q[0] < p[1] for q in person_tuples)
            exact = p in person_tuples
            totals['raw_overlaps_person'] += int(overlaps)
            totals['raw_exact_any_person'] += int(exact)
            repaired = repair_one_character_person_fragment(text, pred)
            out = tuple(repaired) if repaired is not None else p
            totals['repair_attempts'] += int(repaired is not None)
            if repaired is not None:
                totals['repairs_matching_person'] += int(out in person_tuples)
                totals['repairs_not_matching_person'] += int(out not in person_tuples)
            out_overlap = any(out[0] < q[1] and q[0] < out[1] for q in person_tuples)
            totals['repaired_overlaps_person'] += int(out_overlap)
            totals['repaired_exact_any_person'] += int(out in person_tuples)
    return totals


def natural_crop_stress(rows):
    result = {'eligible_person_mentions': 0, 'one_char_edge_crops': 0,
              'recovered_exactly': 0, 'abstained': 0, 'incorrect_repairs': 0,
              'full_gold_span_changes': 0}
    for row in rows:
        text = row['text']
        for a, b in row['person_spans']:
            if b - a < 2:
                continue
            result['eligible_person_mentions'] += 1
            if repair_one_character_person_fragment(text, [a, b]) is not None:
                result['full_gold_span_changes'] += 1
            for crop in ([a, a + 1], [b - 1, b]):
                result['one_char_edge_crops'] += 1
                fixed = repair_one_character_person_fragment(text, crop)
                if fixed is None:
                    result['abstained'] += 1
                elif list(fixed) == [a, b]:
                    result['recovered_exactly'] += 1
                else:
                    result['incorrect_repairs'] += 1
    return result


def evaluate_known_v5_dev(model, cases):
    dev = [c for c in cases if c['split'] == 'observed_development']
    rows = {'raw': {'helper': 0, 'recipient': 0, 'role_pair': 0},
            'repaired': {'helper': 0, 'recipient': 0, 'role_pair': 0}, 'total': len(dev)}
    for c in dev:
        outputs = {}
        for role, question in (('helper', model.helper_question), ('recipient', model.recipient_question)):
            pred = model.predict(c['text'], question)['span']
            raw_ok = pred == c[role]
            fixed = repair_one_character_person_fragment(c['text'], pred)
            out = list(fixed) if fixed is not None else pred
            rows['raw'][role] += int(raw_ok)
            rows['repaired'][role] += int(out == c[role])
            outputs[role] = (pred, out)
        rows['raw']['role_pair'] += int(outputs['helper'][0] == c['helper'] and outputs['recipient'][0] == c['recipient'])
        rows['repaired']['role_pair'] += int(outputs['helper'][1] == c['helper'] and outputs['recipient'][1] == c['recipient'])
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--corpus', type=Path, required=True, help='Konec konec-dev.tsv; no automatic download')
    parser.add_argument('--snapshot', type=Path, required=True, help='V5 inference-only snapshot')
    parser.add_argument('--cases', type=Path, required=True, help='v2 cases.json')
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    corpus_sha = hashlib.sha256(args.corpus.read_bytes()).hexdigest()
    if corpus_sha != KONEC_DEV_SHA256:
        raise SystemExit('Konec dev file hash mismatch; expected pinned public version')
    rows = load_konec_dev(args.corpus)
    model, snapshot_meta = load_snapshot(args.snapshot)
    cases = json.loads(args.cases.read_text(encoding='utf-8'))
    report = {
        'status': 'complete',
        'purpose': 'boundary compatibility stress test; not semantic-role evaluation',
        'natural_source': {'repository': KONEC_REPO, 'commit': KONEC_COMMIT,
                           'file': 'konec/konec-dev.tsv', 'sha256': corpus_sha,
                           'license': KONEC_LICENSE,
                           'attribution': 'korean-named-entity contributors; KLUE benchmark contributors',
                           'raw_text_saved': False},
        'snapshot_sha256': hashlib.sha256(args.snapshot.read_bytes()).hexdigest(),
        'snapshot_provenance': snapshot_meta['provenance'],
        'corpus_rows_parsed': len(rows),
        'v5_observed_development_before_after_guarded_repair': evaluate_known_v5_dev(model, cases),
        'natural_ner_one_character_crop_stress': natural_crop_stress(rows),
        'v5_predictions_on_natural_ner_text': evaluate_v5(model, rows, model.max_text_bytes),
        'limitations': [
            'Konec supplies natural person-entity spans, not helper/recipient semantic-role labels.',
            'NER exact-boundary matches are only a boundary-compatibility signal; a person entity need not be the requested helper or recipient.',
            'The repair is limited to a one-codepoint edge fragment in the first whitespace token with a unique 2-3-codepoint suffix-derived stem.',
            'The Konec corpus has its own annotation conventions and is not independent human review of the synthetic role labels.',
            'Konec repository licenses its contribution CC BY-SA 4.0; original-sentence rights and any additional conditions have not been independently cleared. Do not redistribute raw text or adopt its data for training.'
        ]
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
    print(json.dumps({'status': report['status'], 'rows': len(rows), 'output': str(args.output)}))


if __name__ == '__main__':
    main()
