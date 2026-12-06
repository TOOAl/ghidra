"""Small automatic clause/scope recognizer with an explicit abstain path.

It does not understand Korean in general. Only full-sentence, unambiguous
surface templates are recognized; it NEVER treats matrix negation of saying
as negation of a quoted help event.
"""
import re

_HELP = r'(?:도왔다|도움이 되었다)'
_CONDITIONAL = re.compile(r'^(.+?)(?P<predicate>도왔다)면 (?P<result>.+?것이다)[.]?$')
_QUOTED = re.compile(r'^(.+?)(?P<predicate>도왔다)고 말한 사람은 없었다[.]?$')
_SIMPLE = re.compile(r'^.+?(?P<predicate>' + _HELP + r')[.]?$')
_SIMPLE_NEGATED = re.compile(r'^.+?(?P<predicate>도움이 되지 않았다|돕지 않았다)[.]?$')


def analyze_help_scope(text):
    if not isinstance(text, str) or not text.strip():
        raise ValueError('text required')
    m = _CONDITIONAL.fullmatch(text)
    if m:
        second = m.start('result')
        return {'status': 'partial', 'scope': 'conditional_help_not_asserted',
                'predicate_span': list(m.span('predicate')),
                'clauses': [[0, second], [second, len(text)]],
                'matrix_negation': False, 'semantic_truth_verified': False}
    m = _QUOTED.fullmatch(text)
    if m:
        # -고 is a reporting boundary, not part of the help predicate.
        boundary = m.end('predicate') + len('고')
        return {'status': 'partial', 'scope': 'quoted_help_not_asserted',
                'predicate_span': list(m.span('predicate')),
                'clauses': [[0, boundary], [boundary, len(text)]],
                'matrix_negation': True, 'help_negated': False,
                'semantic_truth_verified': False}
    # If another clause/contrast is visible, the simple one-clause fallback is
    # not licensed. This is a safety check, not a full connective parser.
    if any(cue in text for cue in ('지만', '다고', '다면', ', ', ';')):
        return {'status': 'abstain', 'reason': 'unresolved additional clause or contrast',
                'semantic_truth_verified': False}
    m = _SIMPLE_NEGATED.fullmatch(text)
    if m:
        return {'status': 'partial', 'scope': 'denied_help',
                'predicate_span': list(m.span('predicate')),
                'clauses': [[0, len(text)]], 'matrix_negation': False,
                'help_negated': True, 'semantic_truth_verified': False}
    m = _SIMPLE.fullmatch(text)
    if m:
        return {'status': 'partial', 'scope': 'affirmed_surface',
                'predicate_span': list(m.span('predicate')),
                'clauses': [[0, len(text)]], 'matrix_negation': False,
                'semantic_truth_verified': False}
    return {'status': 'abstain', 'reason': 'scope outside supported templates',
            'semantic_truth_verified': False}
