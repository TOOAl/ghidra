"""Static review of one function, one call, and one printed result.

This is a tiny *whole-module* AST fragment, not arbitrary Python execution.
If any extra statement or unsupported expression appears, refuse to infer the
module's behavior. Exact rational arithmetic is evaluated separately.
"""
import ast
from .code_semantic_review import audit_binary_return
from .bounded_code_execution import evaluate_numeric_product


def review_printed_product(source, *, function='calculate_total', left='price', right='quantity'):
    def abstain(why):
        return {'decision': 'abstain', 'reason': why, 'executed_python': False}
    try:
        tree = ast.parse(source)
    except (TypeError, ValueError, SyntaxError):
        return abstain('invalid Python module')
    if len(tree.body) != 3 or not isinstance(tree.body[0], ast.FunctionDef):
        return abstain('module is not function, assignment, print')
    fn, assignment, output = tree.body
    # Audit just the function structure without executing it; do not mistake
    # this for certification of the surrounding module.
    fn_source = ast.unparse(fn)
    contract = {'function': function, 'left': left, 'right': right,
                'operation': 'multiply', 'input_domain': 'numeric operands only'}
    fn_report = audit_binary_return(fn_source, function=function, left=left, right=right)
    if fn_report['decision'] != 'supported_under_ast_subset':
        return abstain('function not a supported pure product')
    if (not isinstance(assignment, ast.Assign) or len(assignment.targets) != 1 or
            not isinstance(assignment.targets[0], ast.Name) or
            not isinstance(assignment.value, ast.Call) or
            not isinstance(assignment.value.func, ast.Name) or
            assignment.value.func.id != function or assignment.value.keywords or
            len(assignment.value.args) != 2):
        return abstain('top-level call outside subset')
    arguments = []
    for arg in assignment.value.args:
        if not isinstance(arg, ast.Constant) or type(arg.value) is not int:
            return abstain('top-level arguments must be literal integers')
        arguments.append(arg.value)
    result_name = assignment.targets[0].id
    if (not isinstance(output, ast.Expr) or not isinstance(output.value, ast.Call) or
            not isinstance(output.value.func, ast.Name) or output.value.func.id != 'print' or
            output.value.keywords or len(output.value.args) != 1 or
            not isinstance(output.value.args[0], ast.Name) or
            output.value.args[0].id != result_name):
        return abstain('print does not show exactly the computed variable')
    try:
        observed = evaluate_numeric_product(fn_source, contract, [arguments])
    except ValueError:
        return abstain('top-level numeric audit budget exceeded')
    return {'decision': 'supported_under_module_subset',
            'predicted_printed_value': observed['observations'][0]['exact_product'],
            'evidence': ['pure function AST', 'literal integer call', 'print same result variable'],
            'executed_python': False, 'general_correctness_verified': False}
