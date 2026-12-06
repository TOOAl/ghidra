"""Execute an intentionally tiny Python-shaped AST without exec/eval/import.

Only the already-audited function + literal call + print example is accepted.
This interpreter is NOT a secure sandbox for arbitrary Python and never runs
objects, imports, filesystem access, network calls, user-defined operators, or
actual Python bytecode from the supplied source.
"""
import ast
from .complete_code_review import review_printed_product

LIMIT = 10**18


def run_numeric_example(source):
    if not isinstance(source, str) or len(source.encode('utf-8')) > 4096:
        raise ValueError('source must fit the small audit budget')
    review = review_printed_product(source)
    if review['decision'] != 'supported_under_module_subset':
        return {'status': 'refused', 'reason': review['reason'], 'python_source_executed': False}
    tree = ast.parse(source)
    if sum(1 for _ in ast.walk(tree)) > 40:
        return {'status': 'refused', 'reason': 'AST budget exceeded', 'python_source_executed': False}
    fn, call_assignment, output = tree.body
    # Review restricts the inputs to literal integers, and the function to a
    # return expression or a single local assignment followed by that return.
    values = dict(zip((a.arg for a in fn.args.args),
                      (arg.value for arg in call_assignment.value.args)))

    def evaluate(node):
        if isinstance(node, ast.Name) and node.id in values:
            return values[node.id]
        if isinstance(node, ast.Constant) and type(node.value) is int and abs(node.value) <= 10**9:
            return node.value
        if isinstance(node, ast.BinOp) and isinstance(node.op, ast.Mult):
            result = evaluate(node.left) * evaluate(node.right)
            if abs(result) > LIMIT:
                raise ValueError('result exceeds budget')
            return result
        raise ValueError('unsupported expression')

    try:
        if len(fn.body) == 2:
            local = fn.body[0].targets[0].id
            values[local] = evaluate(fn.body[0].value)
            outcome = evaluate(fn.body[1].value)
        else:
            outcome = evaluate(fn.body[0].value)
    except ValueError as exc:
        return {'status': 'refused', 'reason': str(exc), 'python_source_executed': False}
    return {'status': 'interpreted_subset', 'captured_print': str(outcome),
            'matches_static_expectation': str(outcome) == review['predicted_printed_value'],
            'python_source_executed': False, 'interpreter_operations_executed': True,
            'arbitrary_python_safe': False}
