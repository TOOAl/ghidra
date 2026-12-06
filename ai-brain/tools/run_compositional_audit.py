#!/usr/bin/env python3
"""Run fixed audit demonstrations, not a model benchmark."""
import hashlib
import json
import sys
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from brain_engine.compositional_audit import candidate_space, identify, overlap


def main():
    a, b = ['atom', 'a'], ['atom', 'b']
    primitives = [{'input': a, 'output': ['X']}, {'input': b, 'output': ['Y']}]
    repeat = {'input': ['repeat', a], 'output': ['X', 'X']}
    pair = {'input': ['pair', a, b], 'output': ['X', 'Y']}
    cases = [
        ('repetition_underdetermined', primitives, ['repeat', a], 'ambiguous'),
        ('query_unique_grammar_not_unique', primitives, a, 'identifiable'),
        ('order_underdetermined', primitives + [repeat], ['pair', a, b], 'ambiguous'),
        ('nested_composition_determined', primitives + [repeat, pair], ['repeat', ['pair', b, a]], 'identifiable'),
        ('contradictory_support', primitives + [{'input': a, 'output': ['Y']}], a, 'inconsistent')]
    space = candidate_space()
    rows = []
    for name, support, query, expected in cases:
        result = identify(space, support, query)
        if result['status'] != expected:
            raise AssertionError(name)
        rows.append({'name': name, 'support': support, 'query': query, 'expected_status': expected, 'result': result})
    g = space[0]
    split = overlap([{'grammar': g, 'inputs': [a]}],
                    [{'grammar': dict(g, atoms={'new': 'Z'}), 'inputs': [['atom', 'new']]}])
    output = {'status': 'fixed_formal_audit_demonstration_not_learning', 'model_updates': 0,
              'external_model_calls': 0, 'candidate_space': space, 'cases': rows,
              'surface_disjoint_family_shared': split,
              'limitations': ['finite declared hypothesis space only', 'no natural-language parsing',
                              'no learned model accuracy or paper reproduction',
                              'family signature is not general structural equivalence checking'],
              'source_sha256': {str(p.relative_to(ROOT)): hashlib.sha256(p.read_bytes()).hexdigest()
                                for p in [Path(__file__), ROOT / 'brain_engine/compositional_audit.py']}}
    path = ROOT / 'state/language_understanding/compositional_audit01.json'
    if path.exists():
        raise FileExistsError(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(output, ensure_ascii=False, indent=2) + '\n')
    for row in rows:
        print(row['name'], row['result']['status'], 'compatible', row['result']['compatible_count'])
    print('surface overlap', len(split['surface_input_overlap']), 'family overlap', len(split['operator_family_overlap']))


if __name__ == '__main__':
    main()
