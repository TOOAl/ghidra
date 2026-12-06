"""Narrow, auditable Korean help-clause probe; NOT general language understanding.

Only single-NP simple clause shapes are supported. Anything else abstains.
Surface spans exclude the particle; no beneficiary/coreference is inferred.
"""
import re

_NP = r'(?P<np>[가-힣]+(?:의 [가-힣]+)?)'
_SUBJECT = re.compile(
    r'^' + _NP + r'(?P<particle>이|가) (?P<degree>많은 )?'
    r'(?P<predicate>도움이 되었다|도움이 되지 않았다)[.]?$')
_OBJECT = re.compile(r'^' + _NP + r'(?P<particle>을|를) '
                     r'(?P<predicate>도왔다|돕지 않았다)[.]?$')
# Separate two-phrase clause. Avoid guessing across modifiers or embedded clauses.
_TWO_PHRASE = re.compile(
    r'^(?P<actor>[가-힣]+(?:의 [가-힣]+)?)(?P<topic>은|는|이|가) '
    r'(?P<target>[가-힣]+(?:의 [가-힣]+)?)(?P<object_particle>을|를) '
    r'(?P<predicate>도왔다|돕지 않았다)[.]?$')


def probe_help_clause(text):
    if not isinstance(text, str) or not text.strip():
        raise ValueError('nonempty text required')
    pair = _TWO_PHRASE.fullmatch(text)
    if pair:
        predicate = pair.group('predicate')
        return {'status': 'partial', 'roles': {
                    'helper': {'surface': pair.group('actor'), 'span': list(pair.span('actor')),
                               'head': pair.group('actor').rsplit(' ', 1)[-1]},
                    'direct_target': {'surface': pair.group('target'), 'span': list(pair.span('target')),
                                      'head': pair.group('target').rsplit(' ', 1)[-1]}},
                'evidence': {'actor_particle': pair.group('topic'),
                             'target_particle': pair.group('object_particle'), 'predicate': predicate},
                'polarity': 'negated' if '지 않았다' in predicate else 'affirmative',
                'help_actually_occurred': 'not_verified', 'beneficiary': 'unknown',
                'scope': 'two adjacent noun phrases only; semantics not certified'}
    for pattern, role in ((_SUBJECT, 'helper'), (_OBJECT, 'direct_target')):
        match = pattern.fullmatch(text)
        if match:
            phrase = match.group('np')
            predicate = match.group('predicate')
            negative = '지 않았다' in predicate
            return {'status': 'partial', 'role': role, 'surface': phrase,
                    'span': list(match.span('np')), 'head': phrase.rsplit(' ', 1)[-1],
                    'evidence': {'particle': match.group('particle'), 'predicate': predicate,
                                 'degree': (match.groupdict().get('degree') or '').strip()},
                    'polarity': 'negated' if negative else 'affirmative',
                    'help_actually_occurred': 'not_verified',
                    'helper_if_unstated': 'unknown' if role == 'direct_target' else None,
                    'beneficiary': 'unknown',
                    'scope': 'only a simple single-clause surface template; semantics not certified'}
    return {'status': 'abstain', 'reason': 'unsupported clause shape or scope',
            'beneficiary': 'unknown'}
