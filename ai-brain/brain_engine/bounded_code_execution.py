"""Evaluate a certified tiny AST subset with exact rational arithmetic.

This is NOT Python execution: only a previously audited return of the product
of two named parameters is interpreted. Arbitrary Python and side effects are
never evaluated. It provides input/output evidence only for that numeric domain.
"""
from fractions import Fraction
from .code_semantic_review import audit_binary_return


def evaluate_numeric_product(source, contract, inputs):
    if not isinstance(contract, dict) or contract.get('input_domain') != 'numeric operands only':
        raise ValueError('numeric contract required')
    checked = audit_binary_return(source, **{k: contract[k]
                                            for k in ('function', 'left', 'right', 'operation')})
    if checked['decision'] != 'supported_under_ast_subset':
        return {'status': 'not_evaluated', 'reason': checked['decision'], 'executed_python': False}
    if not isinstance(inputs, list) or not inputs:
        raise ValueError('explicit nonempty inputs required')
    observed = []
    for item in inputs:
        if (not isinstance(item, (list, tuple)) or len(item) != 2 or
                any(type(x) not in (int, Fraction) for x in item)):
            raise ValueError('only exact int/Fraction pairs supported; bool and float excluded')
        left, right = map(Fraction, item)
        if max(abs(left.numerator), abs(left.denominator), abs(right.numerator), abs(right.denominator)) > 10**9:
            raise ValueError('numeric audit budget exceeded')
        product = left * right
        observed.append({'inputs': [str(left), str(right)], 'exact_product': str(product)})
    return {'status': 'evaluated_under_rational_subset', 'observations': observed,
            'executed_python': False, 'arbitrary_python_semantics_verified': False}
