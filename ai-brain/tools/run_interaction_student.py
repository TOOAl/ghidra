#!/usr/bin/env python3
"""Equal-parameter intermediate context comparison, fixed enriched data."""
import hashlib
import json
import sys
from pathlib import Path
import numpy as np
from run_compositional_length_control import build, pool, audit
from run_compositional_student import measure, digest
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from brain_engine.compositional_student import encode, target
from brain_engine.interaction_student import InteractionStudent
from brain_engine.gradient_updates import AdamUpdates


def run_gate(rows, x, y, protocol, output):
    grammar = {'atoms': {'a': 'X', 'b': 'Y'}, 'repeat': 2, 'order': 'RL'}
    witness_ids = [27, 28, 31, 32, 35, 36]
    assert all(rows[i]['grammar'] == grammar for i in witness_ids)
    results = []
    for arm in protocol['arms']:
        model = InteractionStudent(7, arm)
        opt = AdamUpdates(model.params, rate=.003)
        model.save(output / ('gate_' + arm + '_initial.npz'))
        for _ in range(1500):
            loss, grad = model.loss_grad(x[witness_ids], y[witness_ids])
            opt.apply(model.params, grad)
        model.save(output / ('gate_' + arm + '_final.npz'))
        opt.save(output / ('gate_' + arm + '_adam.npz'))
        metric = measure(model, x, y, witness_ids)
        results.append({'arm': arm, 'seed': 7, 'rows': witness_ids, 'steps': 1500,
                        'last_loss': loss, 'metric': metric, 'passed': metric['exact'] == 1.})
        print('gate', arm, metric['exact'], flush=True)
    (output / 'gate.json').write_text(json.dumps(results, indent=2) + '\n')
    return results


def main():
    protocol_path = ROOT / 'evaluation/interaction_student_protocol.json'
    protocol = json.loads(protocol_path.read_text())
    output = ROOT / 'state/language_understanding/interaction_student01'
    output.mkdir(exist_ok=False)
    rows = build()
    x = np.array([encode([s['output'] for s in r['support']], r['query']) for r in rows])
    y = np.array([target(r['target']) for r in rows])
    (output / 'cases.json').write_text(json.dumps(rows, ensure_ascii=False, indent=2) + '\n')
    gate_results = run_gate(rows, x, y, protocol, output)
    if not next(r for r in gate_results if r['arm'] == 'nonlinear_readout')['passed']:
        print('gate failed; no full training')
        return
    audits = {arm: audit(rows, pool(rows, 'length_enriched_queries')) for arm in protocol['arms']}
    (output / 'split_audits.json').write_text(json.dumps(audits, indent=2) + '\n')
    runs = []
    for seed in protocol['full_training_if_gate_passes']['seeds']:
        rng = np.random.default_rng(seed + 30000)
        families = rng.integers(0, 3, (1500, 64))
        quantiles = rng.random((1500, 64))
        mappings = rng.integers(0, 2, (1500, 64))
        for arm in protocol['arms']:
            train = pool(rows, 'length_enriched_queries')
            lookup = {(rows[i]['grammar']['repeat'], rows[i]['grammar']['order'], rows[i]['mapping'], rows[i]['query_index']): i for i in train}
            size = 20
            qids = np.floor(quantiles * size).astype(int)
            model = InteractionStudent(seed, arm)
            opt = AdamUpdates(model.params, rate=.003)
            tag = f'{seed}_{arm}'
            model.save(output / (tag + '_initial.npz'))
            counts = np.zeros(len(rows), dtype=int)
            stream = hashlib.sha256()
            logs = []
            for step in range(1500):
                ids = np.array([lookup[(*[[2, 'LR'], [2, 'RL'], [3, 'LR']][int(f)], 'YX' if m else 'XY', int(q))]
                                for f, q, m in zip(families[step], qids[step], mappings[step])])
                np.add.at(counts, ids, 1)
                stream.update(ids.astype('<i8').tobytes())
                loss, grad = model.loss_grad(x[ids], y[ids])
                opt.apply(model.params, grad)
                if step == 0 or (step + 1) % 100 == 0:
                    logs.append({'step': step + 1, 'loss': loss})
            assert counts.sum() == 96000 and all(counts[i] == 0 for i in range(len(rows)) if i not in train)
            model.save(output / (tag + '_final.npz'))
            opt.save(output / (tag + '_adam.npz'))
            controlled = [a['row'] for a in audits['affine_readout'] if a['family_kind'] == 'familiar' and a['template'] == 'repeat_pair' and a['same_family_length_match'] and not a['same_grammar_target_overlap']]
            groups = {'training': train, 'controlled_same_rows_target_novel': controlled}
            for family in ('familiar', 'excluded'):
                groups[family + '_familiar_queries'] = [i for i, r in enumerate(rows) if r['family_kind'] == family and r['query_kind'] == 'familiar']
                for template in ('repeat_pair', 'repeat_repeat'):
                    base = [a for a in audits[arm] if a['family_kind'] == family and a['template'] == template]
                    groups[family + '_' + template] = [a['row'] for a in base]
                    for label, duplicate in [('target_novel', False), ('target_duplicate', True)]:
                        groups[family + '_' + template + '_' + label] = [a['row'] for a in base if a['same_grammar_target_overlap'] == duplicate]
            metrics = {k: measure(model, x, y, ids) if ids else {'count': 0, 'exact': None} for k, ids in groups.items()}
            runs.append({'seed': seed, 'arm': arm, 'sample_sha256': stream.hexdigest(), 'exposures': counts.tolist(),
                         'groups': groups, 'metrics': metrics, 'losses': logs})
            print(seed, arm, {k: v['exact'] for k, v in metrics.items()}, flush=True)
    paths = [Path(__file__), protocol_path, ROOT / 'tools/run_compositional_student.py', ROOT / 'tools/run_compositional_length_control.py', ROOT / 'brain_engine/interaction_student.py', ROOT / 'brain_engine/compositional_student.py', ROOT / 'brain_engine/compositional_audit.py', ROOT / 'brain_engine/gradient_updates.py']
    result = {'protocol': protocol, 'gate': gate_results, 'runs': runs, 'source_sha256': {str(p.relative_to(ROOT)): digest(p) for p in paths},
              'artifact_sha256': {p.name: digest(p) for p in sorted(output.iterdir())}}
    (output / 'results.json').write_text(json.dumps(result, indent=2) + '\n')


if __name__ == '__main__':
    main()
