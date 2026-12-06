#!/usr/bin/env python3
import hashlib
import json
import sys
from pathlib import Path
import numpy as np
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from brain_engine.compositional_audit import candidate_space, evaluate, identify
from brain_engine.compositional_student import Student, encode, target
from brain_engine.gradient_updates import AdamUpdates


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def make_rows():
    atoms = [['atom', name] for name in ('a', 'b')]
    queries = atoms + [['repeat', a] for a in atoms]
    queries += [['pair', a, b] for a in atoms for b in atoms]
    queries += [['pair', ['repeat', a], b] for a in atoms for b in atoms]
    queries += [['pair', a, ['repeat', b]] for a in atoms for b in atoms]
    held = [['repeat', ['pair', a, b]] for a in atoms for b in atoms]
    held += [['repeat', ['repeat', a]] for a in atoms]
    support_inputs = [atoms[0], atoms[1], ['repeat', atoms[0]], ['pair', *atoms]]
    space = candidate_space()
    rows = []
    for g in space:
        support = [{'input': q, 'output': list(evaluate(g, q))} for q in support_inputs]
        for kind, qs in [('familiar', queries), ('held', held)]:
            for qi, query in enumerate(qs):
                result = identify(space, support, query)
                assert result['status'] == 'identifiable'
                rows.append({'grammar': g, 'support': support, 'query': query, 'query_index': qi,
                             'query_kind': kind, 'family_kind': 'excluded' if (g['repeat'], g['order']) == (3, 'RL') else 'familiar',
                             'mapping': 'XY' if g['atoms']['a'] == 'X' else 'YX',
                             'target': list(evaluate(g, query))})
    assert not {json.dumps(q) for q in queries} & {json.dumps(q) for q in held}
    return rows


def measure(model, x, y, ids):
    _, logp = model.forward(x[ids])
    prediction = logp.argmax(axis=2)
    gold = y[ids]
    return {'count': len(ids), 'exact': float(np.all(prediction == gold, axis=1).mean()),
            'position': float((prediction == gold).mean()),
            'ce': float(-logp[np.arange(len(ids))[:, None], np.arange(12), gold].mean()),
            'predictions': prediction.tolist()}


def main():
    protocol_path = ROOT / 'evaluation/compositional_student_protocol.json'
    protocol = json.loads(protocol_path.read_text())
    output = ROOT / 'state/language_understanding/compositional_student01'
    output.mkdir(exist_ok=False)
    rows = make_rows()
    (output / 'cases.json').write_text(json.dumps(rows, ensure_ascii=False, indent=2) + '\n')
    x = np.array([encode([s['output'] for s in r['support']], r['query']) for r in rows])
    y = np.array([target(r['target']) for r in rows])
    pools = {arm: [i for i, r in enumerate(rows) if r['family_kind'] == 'familiar' and r['query_kind'] == 'familiar'
                   and (arm == 'variable_mapping' or r['mapping'] == 'XY')] for arm in protocol['arms']}
    groups = {f'{family}_{kind}_{mapping}': [i for i, r in enumerate(rows) if
              (r['family_kind'], r['query_kind'], r['mapping']) == (family, kind, mapping)]
              for family in ('familiar', 'excluded') for kind in ('familiar', 'held') for mapping in ('XY', 'YX')}
    runs = []
    for seed in protocol['seeds']:
        # Same family/query/mapping-choice stream; fixed ignores only the mapping choice.
        rng = np.random.default_rng(seed + 21000)
        choices = np.stack([rng.integers(0, 3, (1500, 64)), rng.integers(0, 16, (1500, 64)), rng.integers(0, 2, (1500, 64))], axis=2)
        for arm in protocol['arms']:
            model = Student(seed)
            opt = AdamUpdates(model.params, rate=0.003)
            tag = f'{seed}_{arm}'
            model.save(output / (tag + '_initial.npz'))
            counts = np.zeros(len(rows), dtype=int)
            sampled = hashlib.sha256()
            lookup = {(r['grammar']['repeat'], r['grammar']['order'], r['mapping'], r['query_index']): i
                      for i, r in enumerate(rows) if r['family_kind'] == 'familiar' and r['query_kind'] == 'familiar'}
            losses = []
            for step, batch in enumerate(choices, 1):
                ids = np.array([lookup[(*protocol['training_families'][f], 'YX' if arm == 'variable_mapping' and m else 'XY', int(q))] for f, q, m in batch])
                sampled.update(ids.astype('<i8').tobytes())
                np.add.at(counts, ids, 1)
                loss, grads = model.loss_grad(x[ids], y[ids])
                opt.apply(model.params, grads)
                if step == 1 or step % 100 == 0:
                    losses.append({'step': step, 'loss': loss})
            assert counts.sum() == 96000
            assert all(not counts[i] for i in range(len(rows)) if i not in pools[arm])
            model.save(output / (tag + '_final.npz'))
            opt.save(output / (tag + '_adam.npz'))
            metrics = {name: measure(model, x, y, ids) for name, ids in groups.items()}
            metrics['training_inputs'] = measure(model, x, y, pools[arm])
            run = {'seed': seed, 'arm': arm, 'parameters': sum(v.size for v in model.params.values()),
                   'sample_sha256': sampled.hexdigest(), 'exposure_counts': counts.tolist(), 'losses': losses, 'metrics': metrics}
            runs.append(run)
            print(seed, arm, {k: round(v['exact'], 4) for k, v in metrics.items()}, flush=True)
    # Baselines predict without consulting grammar at inference: PAD or fixed reference lookup by query.
    reference = {json.dumps(r['query']): target(r['target']) for r in rows if r['grammar'] == {'atoms': {'a': 'X', 'b': 'Y'}, 'repeat': 2, 'order': 'LR'}}
    baselines = {}
    for name, ids in groups.items():
        predicted = np.array([reference[json.dumps(rows[i]['query'])] for i in ids])
        baselines[name] = {'constant_pad_exact': float(np.all(y[ids] == 2, axis=1).mean()),
                           'query_only_reference_exact': float(np.all(predicted == y[ids], axis=1).mean())}
    result = {'protocol': protocol, 'runs': runs, 'groups': groups, 'baselines': baselines,
              'source_sha256': {str(p.relative_to(ROOT)): digest(p) for p in [Path(__file__), protocol_path, ROOT / 'brain_engine/compositional_student.py', ROOT / 'brain_engine/compositional_audit.py', ROOT / 'brain_engine/gradient_updates.py']},
              'artifact_sha256': {p.name: digest(p) for p in sorted(output.iterdir())}}
    (output / 'results.json').write_text(json.dumps(result, ensure_ascii=False, indent=2) + '\n')


if __name__ == '__main__':
    main()
