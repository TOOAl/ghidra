"""Narrow Python AST audit of an explicitly supplied computation contract.

No code execution and no automatic Korean/English intent understanding.
The caller specifies parameter names and intended operation; unsupported syntax
abstains instead of being declared correct or safe.
"""
import ast


def audit_binary_return(source, *, function, left, right, operation='multiply'):
    if not all(isinstance(v, str) and v.isidentifier() for v in (function, left, right)):
        raise ValueError('explicit function and parameter names required')
    if operation != 'multiply':
        raise ValueError('only multiplication contract supported')
    try:
        tree = ast.parse(source)
    except (SyntaxError, TypeError, ValueError):
        return {'decision': 'abstain', 'reason': 'invalid Python source', 'executed': False}
    if len(tree.body) != 1 or not isinstance(tree.body[0], ast.FunctionDef):
        return {'decision': 'abstain', 'reason': 'not a single function', 'executed': False}
    fn = tree.body[0]
    args = fn.args
    if (fn.name != function or args.posonlyargs or args.vararg or args.kwarg or args.kwonlyargs
            or args.defaults or args.kw_defaults or
            [a.arg for a in args.args] != [left, right] or
            any(a.annotation is not None for a in args.args) or fn.decorator_list or
            fn.returns is not None or getattr(fn, 'type_params', [])):
        return {'decision': 'abstain', 'reason': 'function signature outside reviewed subset', 'executed': False}
    if len(fn.body) == 1 and isinstance(fn.body[0], ast.Return):
        expr = fn.body[0].value
    elif (len(fn.body) == 2 and isinstance(fn.body[0], ast.Assign) and
          len(fn.body[0].targets) == 1 and isinstance(fn.body[0].targets[0], ast.Name) and
          fn.body[0].targets[0].id not in (left, right) and
          isinstance(fn.body[1], ast.Return) and
          isinstance(fn.body[1].value, ast.Name) and
          fn.body[1].value.id == fn.body[0].targets[0].id):
        # One local assignment followed by returning that exact local variable.
        # The expression below must still be only a binary operation on the two
        # parameters; calls, comprehensions, attributes etc. abstain.
        expr = fn.body[0].value
    else:
        return {'decision': 'abstain', 'reason': 'statements outside reviewed subset', 'executed': False}
    if not isinstance(expr, ast.BinOp) or not all(isinstance(x, ast.Name) for x in (expr.left, expr.right)):
        return {'decision': 'abstain', 'reason': 'return expression outside reviewed subset', 'executed': False}
    operands = {expr.left.id, expr.right.id}
    if operands != {left, right} or left == right:
        return {'decision': 'abstain', 'reason': 'unmatched operands', 'executed': False}
    if isinstance(expr.op, ast.Mult):
        return {'decision': 'supported_under_ast_subset', 'evidence': 'return combines the two parameters with AST Mult',
                'executed': False, 'general_correctness_verified': False}
    if isinstance(expr.op, (ast.Add, ast.Sub, ast.Div)):
        return {'decision': 'contradicted_under_ast_subset', 'evidence': type(expr.op).__name__,
                'executed': False, 'general_correctness_verified': False}
    return {'decision': 'abstain', 'reason': 'operator outside reviewed subset', 'executed': False}
