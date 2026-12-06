#!/usr/bin/env python3
"""Post-hoc frozen-checkpoint diagnostic, never a new holdout or training run."""
import hashlib
import json
import sys
from pathlib import Path
import numpy as np
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from brain_engine.compositional_student import Student, encode, target


def summarize(predictions, gold, ids):
    if not ids:
        return {'count': 0}
    p, y = predictions[ids], gold[ids]
    lengths = (y != 2).sum(axis=1)
    content = np.arange(12)[None, :] < lengths[:, None]
    return {'count': len(ids), 'exact_count': int(np.all(p == y, axis=1).sum()),
            'gold_content_exact_count': int(np.all((p == y) | ~content, axis=1).sum()),
            'gold_content_position_accuracy': float((p[content] == y[content]).mean()),
            'nonpad_length_equal_count': int(((p != 2).sum(axis=1) == lengths).sum()),
            'predicted_nonpad_lengths': {str(n): int(((p != 2).sum(axis=1) == n).sum()) for n in range(13)}}


def main():
    folder = ROOT / 'state/language_understanding/compositional_student01'
    output = folder / 'length_diagnostic_v2.json'
    if output.exists():
        raise FileExistsError(output)
    results = json.loads((folder / 'results.json').read_text())
    rows = json.loads((folder / 'cases.json').read_text())
    x = np.array([encode([s['output'] for s in r['support']], r['query']) for r in rows])
    y = np.array([target(r['target']) for r in rows])
    report = []
    for run in results['runs']:
        used = [i for i, count in enumerate(run['exposure_counts']) if count]
        max_length = max(len(rows[i]['target']) for i in used)
        checkpoint = folder / f"{run['seed']}_{run['arm']}_final.npz"
        before = hashlib.sha256(checkpoint.read_bytes()).hexdigest()
        model = Student(run['seed'])
        with np.load(checkpoint, allow_pickle=False) as archive:
            model.params = {k: archive[k].copy() for k in model.params}
        predictions = model.forward(x)[1].argmax(axis=2)
        # Verify replay against all previously recorded group predictions.
        for name, ids in results['groups'].items():
            np.testing.assert_array_equal(predictions[ids], run['metrics'][name]['predictions'])
        groups = {}
        for family in ('familiar', 'excluded'):
            for mapping in ('XY', 'YX'):
                for length in sorted({len(r['target']) for r in rows}):
                    for kind in ('familiar', 'held'):
                        ids = [i for i, r in enumerate(rows) if (r['family_kind'], r['mapping'], r['query_kind'], len(r['target'])) == (family, mapping, kind, length)]
                        if ids:
                            groups[f'{family}_{mapping}_{kind}_len{length}'] = summarize(predictions, y, ids)
        held_short = [i for i, r in enumerate(rows) if r['query_kind'] == 'held' and len(r['target']) <= max_length]
        held_long = [i for i, r in enumerate(rows) if r['query_kind'] == 'held' and len(r['target']) > max_length]
        assert before == hashlib.sha256(checkpoint.read_bytes()).hexdigest()
        training_lengths_by_family = {}
        for i in used:
            g = rows[i]['grammar']
            key = f"{g['repeat']}_{g['order']}"
            training_lengths_by_family.setdefault(key, set()).add(len(rows[i]['target']))
        same_family_length_held = [i for i, r in enumerate(rows) if r['query_kind'] == 'held' and
            len(r['target']) in training_lengths_by_family.get(f"{r['grammar']['repeat']}_{r['grammar']['order']}", set())]
        item = {'seed': run['seed'], 'arm': run['arm'], 'max_training_output_length': max_length,
                'training_lengths_by_family': {k: sorted(v) for k, v in training_lengths_by_family.items()},
                'held_matching_same_family_training_length': summarize(predictions, y, same_family_length_held),
                'checkpoint_sha256': before, 'replay_exact': True,
                'held_within_training_length_range': summarize(predictions, y, held_short),
                'held_beyond_training_length_range': summarize(predictions, y, held_long), 'groups': groups}
        report.append(item)
        print(run['seed'], run['arm'], 'within', item['held_within_training_length_range'], 'beyond exact', item['held_beyond_training_length_range']['exact_count'])
    output.write_text(json.dumps({'status': 'post_hoc_diagnostic_no_updates', 'runs': report,
        'source_sha256': hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        'limitations': ['same inspected cases', 'length-range matching is not causal isolation',
                        'content exact uses gold length only for diagnosis, not inference',
                        'nonpad count does not prove well-formed termination']}, indent=2) + '\n')


if __name__ == '__main__':
    main()
