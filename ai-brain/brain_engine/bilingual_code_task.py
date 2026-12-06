"""Controlled Korean/English arithmetic request -> code contract -> AST review.

This is an intentionally small, auditable language fragment, not free-form
bilingual understanding. Never executes the supplied code. Unsupported requests
are rejected rather than guessed into a program.
"""
import re
from .code_semantic_review import audit_binary_return

_KO = re.compile(r'^가격과 수량을 곱(?:해|해서) 총액을 (?:구해 ?줘|구한다)[.]?$')
_EN = re.compile(r'^(?:calculate the total by multiplying price (?:and|by) quantity|return the product of price and quantity)[.]?$', re.I)


def interpret_arithmetic_request(request, *, function='calculate_total'):
    if not isinstance(request, str) or not request.strip():
        raise ValueError('request required')
    text = request.strip()
    language = 'ko' if _KO.fullmatch(text) else 'en' if _EN.fullmatch(text) else None
    if language is None:
        return {'status': 'need_clarification', 'reason': 'outside controlled bilingual fragment',
                'contract': None}
    return {'status': 'partial_contract', 'language': language,
            'contract': {'function': function, 'left': 'price', 'right': 'quantity',
                         'operation': 'multiply', 'input_domain': 'numeric operands only'},
            'semantic_completeness_verified': False}


def review_request_against_code(request, source):
    parsed = interpret_arithmetic_request(request)
    if parsed['status'] != 'partial_contract':
        return {'decision': 'need_clarification', 'reason': parsed['reason'],
                'code_executed': False}
    result = audit_binary_return(source, **{k: parsed['contract'][k]
                                            for k in ('function', 'left', 'right', 'operation')})
    return {'decision': result['decision'], 'language': parsed['language'],
            'contract': parsed['contract'], 'evidence': result.get('evidence', result.get('reason')),
            'code_executed': False, 'semantic_completeness_verified': False}
