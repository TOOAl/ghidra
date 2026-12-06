#!/usr/bin/env python3
"""Fixed-budget length-enrichment comparison; inference stays fully learned."""
import hashlib
import json
import sys
from pathlib import Path
import numpy as np
from run_compositional_student import make_rows, measure, digest
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from brain_engine.compositional_audit import candidate_space, evaluate, identify
from brain_engine.compositional_student import Student, encode, target
from brain_engine.gradient_updates import AdamUpdates


def build():
    rows = make_rows()
    atoms = [['atom', a] for a in ('a', 'b')]
    queries = [['pair', ['repeat', a], ['repeat', b]] for a in atoms for b in atoms]
    for g in candidate_space():
        example = next(r for r in rows if r['grammar'] == g)
        for qi, q in enumerate(queries, 16):
            assert identify(candidate_space(), example['support'], q)['status'] == 'identifiable'
            rows.append({'grammar': g, 'support': example['support'], 'query': q, 'query_index': qi,
                         'query_kind': 'enrichment', 'family_kind': example['family_kind'],
                         'mapping': example['mapping'], 'target': list(evaluate(g, q))})
    return rows


def pool(rows, arm):
    kinds = ('familiar', 'enrichment') if arm == 'length_enriched_queries' else ('familiar',)
    return [i for i, r in enumerate(rows) if r['family_kind'] == 'familiar' and r['query_kind'] in kinds]


def audit(rows, train):
    result = []
    for i, r in enumerate(rows):
        if r['query_kind'] != 'held':
            continue
        # Same exact grammar: family AND mapping; labels cannot hide target overlap.
        same = [rows[j] for j in train if rows[j]['grammar'] == r['grammar']]
        family = [rows[j] for j in train if (rows[j]['grammar']['repeat'], rows[j]['grammar']['order']) == (r['grammar']['repeat'], r['grammar']['order'])]
        result.append({'row': i, 'family_kind': r['family_kind'],
                       'template': 'repeat_pair' if r['query'][1][0] == 'pair' else 'repeat_repeat',
                       'same_family_length_match': len(r['target']) in {len(s['target']) for s in family},
                       'same_grammar_target_overlap': any(s['target'] == r['target'] for s in same),
                       'query_overlap': any(rows[j]['query'] == r['query'] for j in train)})
    assert not any(r['query_overlap'] for r in result)
    return result


def main():
    protocol_path = ROOT / 'evaluation/compositional_length_control_protocol.json'
    protocol = json.loads(protocol_path.read_text())
    output = ROOT / 'state/language_understanding/compositional_length_control01'
    output.mkdir(exist_ok=False)
    rows = build()
    x = np.array([encode([s['output'] for s in r['support']], r['query']) for r in rows])
    y = np.array([target(r['target']) for r in rows])
    (output / 'cases.json').write_text(json.dumps(rows, ensure_ascii=False, indent=2) + '\n')
    audits = {arm: audit(rows, pool(rows, arm)) for arm in protocol['arms']}
    (output / 'split_audits.json').write_text(json.dumps(audits, indent=2) + '\n')
    runs = []
    for seed in protocol['seeds']:
        rng = np.random.default_rng(seed + 24000)
        families = rng.integers(0, 3, (1500, 64))
        quantiles = rng.random((1500, 64))
        mappings = rng.integers(0, 2, (1500, 64))
        for arm in protocol['arms']:
            train = pool(rows, arm)
            lookup = {(rows[i]['grammar']['repeat'], rows[i]['grammar']['order'], rows[i]['mapping'], rows[i]['query_index']): i for i in train}
            size = 20 if arm == 'length_enriched_queries' else 16
            qids = np.floor(quantiles * size).astype(int)
            model = Student(seed)
            opt = AdamUpdates(model.params, rate=.003)
            tag = f'{seed}_{arm}'
            model.save(output / (tag + '_initial.npz'))
            counts = np.zeros(len(rows), dtype=int)
            stream = hashlib.sha256()
            logs = []
            for step in range(1500):
                ids = np.array([lookup[(*protocol['training_families'][int(f)], 'YX' if m else 'XY', int(q))]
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
            controlled = [a['row'] for a in audits['length_enriched_queries'] if a['family_kind'] == 'familiar' and a['template'] == 'repeat_pair' and a['same_family_length_match'] and not a['same_grammar_target_overlap']]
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
    paths = [Path(__file__), protocol_path, ROOT / 'tools/run_compositional_student.py', ROOT / 'brain_engine/compositional_student.py', ROOT / 'brain_engine/compositional_audit.py', ROOT / 'brain_engine/gradient_updates.py']
    result = {'protocol': protocol, 'runs': runs, 'source_sha256': {str(p.relative_to(ROOT)): digest(p) for p in paths},
              'artifact_sha256': {p.name: digest(p) for p in sorted(output.iterdir())}}
    (output / 'results.json').write_text(json.dumps(result, indent=2) + '\n')


if __name__ == '__main__':
    main()
