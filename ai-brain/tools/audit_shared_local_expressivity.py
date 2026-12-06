#!/usr/bin/env python3
"""Additive-logit upper-model audit; exact rational certificates for infeasibility.

Only shared_local is bounded by this additive model, NOT mean-context or all
neural models. SciPy proposes solutions; fractions independently verify a
nonnegative sum of impossible margin inequalities.
"""
import hashlib
import json
import sys
from fractions import Fraction
from pathlib import Path
import numpy as np
from scipy.optimize import linprog
import scipy
from run_compositional_length_control import build, pool
from brain_engine.compositional_student import encode, target
ROOT = Path(__file__).resolve().parents[1]


def constraints(rows, ids, position):
    matrix, metadata = [], []
    for i in ids:
        row = rows[i]
        f = encode([s['output'] for s in row['support']], row['query'])[144:].astype(int)
        label = int(target(row['target'])[position])
        for other in range(3):
            if label == other:
                continue
            a = np.zeros((3, 35), dtype=int)
            a[label], a[other] = -f, f
            matrix.append(a.ravel())
            metadata.append({'row': i, 'correct': label, 'competitor': other})
    return np.array(matrix), metadata


def verify_certificate(matrix, weights):
    """No floating point: nonnegative weights sum to1 and cancel every column."""
    if len(matrix) != len(weights) or not weights:
        return False
    w = [Fraction(x) for x in weights]
    if any(x < 0 for x in w) or sum(w) != 1:
        return False
    return all(sum(w[i] * int(matrix[i, j]) for i in range(len(w))) == 0
               for j in range(matrix.shape[1]))


def rational_certificate(matrix):
    n, d = matrix.shape
    result = linprog(np.zeros(n), A_eq=np.vstack([matrix.T, np.ones(n)]),
                     b_eq=np.r_[np.zeros(d), 1], bounds=(0, None), method='highs')
    if not result.success:
        raise RuntimeError('no proposed certificate')
    weights = [str(Fraction(float(v)).limit_denominator(100000)) for v in result.x]
    if not verify_certificate(matrix, weights):
        raise AssertionError('numerical proposal failed exact rational verification')
    return weights


def main():
    folder = ROOT / 'state/language_understanding/shared_local_expressivity01'
    folder.mkdir(exist_ok=False)
    rows = build()
    groups = {}
    for i in pool(rows, 'length_enriched_queries'):
        key = json.dumps(rows[i]['grammar'], sort_keys=True)
        groups.setdefault(key, []).append(i)
    records = []
    for key, ids in groups.items():
        for position in range(12):
            a, metadata = constraints(rows, ids, position)
            solution = linprog(np.zeros(a.shape[1]), A_ub=a, b_ub=-np.ones(len(a)),
                               bounds=[(None, None)] * a.shape[1], method='highs')
            record = {'grammar': json.loads(key), 'position_zero_based': position,
                      'rows': ids, 'solver_status': solution.status}
            if solution.success:
                margin = float(np.min(-a @ solution.x))
                assert margin >= 1 - 1e-7
                record.update(status='numerically_feasible_upper_model_only', min_margin=margin,
                              additive_coefficients=solution.x.tolist())
            elif solution.status == 2:
                weights = rational_certificate(a)
                active = [dict(meta, weight=w) for meta, w in zip(metadata, weights) if Fraction(w)]
                # Actual np.argmax uses lowest class on ties. All these active
                # inequalities are X versus Y; some require strict Y > X.
                tie_contradiction = (all({m['correct'], m['competitor']} == {0, 1} for m in active)
                                     and any(m['correct'] == 1 for m in active))
                record.update(status='exact_positive_margin_infeasibility_certificate',
                              weights=weights, active_constraints=active, exact_verified=True,
                              lowest_index_argmax_contradiction=tie_contradiction)
            else:
                raise RuntimeError(solution.message)
            records.append(record)
    (folder / 'cases.json').write_text(json.dumps(rows, indent=2) + '\n')
    output = {'status': 'post_hoc_architecture_audit_no_training',
              'scope': 'same-grammar additive position-token logits, a relaxation of shared_local only',
              'scipy': scipy.__version__, 'numpy': np.__version__, 'records': records,
              'source_sha256': {str(p.relative_to(ROOT)): hashlib.sha256(p.read_bytes()).hexdigest() for p in
                               [Path(__file__), ROOT / 'brain_engine/shared_context_student.py',
                                ROOT / 'tools/run_compositional_length_control.py',
                                ROOT / 'tools/run_compositional_student.py', ROOT / 'brain_engine/compositional_student.py',
                                ROOT / 'brain_engine/compositional_audit.py']}}
    (folder / 'results.json').write_text(json.dumps(output, indent=2) + '\n')
    bad = [r for r in records if r.get('exact_verified')]
    print('grammar-position tasks', len(records), 'exact certificates', len(bad))
    for r in bad:
        print(r['grammar'], 'position', r['position_zero_based'], 'active', len(r['active_constraints']),
              'argmax contradiction', r['lowest_index_argmax_contradiction'])


if __name__ == '__main__':
    main()
