"""Finite toy-grammar audit, NOT a learned language interpreter.

Grammar space is explicitly limited to atom mappings, one repetition operator,
and one binary ordering operator. Identifiability holds only in that space.
"""
import itertools
import json


def evaluate(grammar, tree):
    if not isinstance(tree, (list, tuple)) or not tree:
        raise ValueError('expected nonempty tagged expression')
    tag, *args = tree
    if tag == 'atom' and len(args) == 1:
        return (grammar['atoms'][args[0]],)
    if tag == 'repeat' and len(args) == 1:
        return evaluate(grammar, args[0]) * grammar['repeat']
    if tag == 'pair' and len(args) == 2:
        left, right = (evaluate(grammar, arg) for arg in args)
        if grammar['order'] == 'LR':
            return left + right
        if grammar['order'] == 'RL':
            return right + left
    raise ValueError('invalid expression or grammar')


def candidate_space():
    return [{'atoms': dict(zip(('a', 'b'), values)), 'repeat': repeat, 'order': order}
            for values, repeat, order in itertools.product(
                itertools.permutations(('X', 'Y')), (2, 3), ('LR', 'RL'))]


def identify(candidates, support, query):
    if not candidates:
        raise ValueError('declare a nonempty candidate space')
    compatible = [g for g in candidates if all(
        evaluate(g, row['input']) == tuple(row['output']) for row in support)]
    outputs = sorted({evaluate(g, query) for g in compatible})
    status = ('inconsistent' if not compatible else
              'identifiable' if len(outputs) == 1 else 'ambiguous')
    return {'status': status, 'candidate_count': len(candidates),
            'compatible_count': len(compatible),
            'possible_query_outputs': [list(out) for out in outputs],
            'scope': 'declared_finite_candidate_space_only'}


def family_signature(grammar):
    """Forget atom names/assignments, retain repetition count and operand order.

This is a declared family grouping, not general grammar equivalence checking.
"""
    if grammar['repeat'] not in (2, 3) or grammar['order'] not in ('LR', 'RL'):
        raise ValueError('outside declared grammar family')
    return (grammar['repeat'], grammar['order'])


def overlap(train, evaluation):
    def inputs(rows):
        return {json.dumps(tree, separators=(',', ':')) for row in rows
                for tree in row['inputs']}
    def families(rows):
        return {family_signature(row['grammar']) for row in rows}
    shared_inputs = sorted(inputs(train) & inputs(evaluation))
    shared_families = sorted(families(train) & families(evaluation))
    return {'surface_input_overlap': shared_inputs,
            'operator_family_overlap': [list(x) for x in shared_families],
            'note': 'surface inputs and declared operator families are separate axes; not a universal equivalence proof'}
