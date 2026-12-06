"""Experimental compositional Korean scope interpreter, NOT production NLP.

Extracts a bounded clock phrase and explicit scope cue separately. Unsupported
clauses are rejected as a whole; matching a cue alone never licenses a plan.
No context combination, truth certification or model learning is implemented.
"""
import re


def interpret(text):
    result = {'status': 'unresolved', 'scope': 'unknown', 'interval': None,
              'source': text, 'anchors': [], 'planning_authorized': False,
              'experimental': True, 'context_used': False}
    if not isinstance(text, str):
        return {**result, 'reason': 'invalid_input'}
    # These blockers are deliberately conservative, including quoted examples.
    if re.search(r'아니|않|못|다만|제외|빼고|하지만|라면|겠|[?？「」“”"]', text):
        return {**result, 'reason': 'negation_exception_hypothesis_or_quotation'}
    clock = r'(?:정오|오후 세 시|\d{2}:\d{2})'
    match = re.fullmatch(rf'(?P<start>{clock})부터 (?P<end>{clock}) (?P<edge>직전까지|전까지)는? (?P<scope>어느 때라도|언제라도|내내|적어도 한 번은) (?P<predicate>시간이 돼요|시간이 됩니다|시간이 있어요)\.', text.strip())
    if not match:
        return {**result, 'reason': 'unsupported_composition'}
    def minute(value):
        if value == '정오':
            return 720
        if value == '오후 세 시':
            return 900
        hour, mins = map(int, value.split(':'))
        if hour > 24 or mins > 59 or hour == 24 and mins:
            raise ValueError('invalid clock')
        return hour * 60 + mins
    try:
        start, end = minute(match['start']), minute(match['end'])
        if start >= end:
            raise ValueError('invalid interval')
    except ValueError:
        return {**result, 'reason': 'invalid_interval'}
    result.update(status='interpreted_under_explicit_conventions',
                  scope='some' if match['scope'] == '적어도 한 번은' else 'throughout',
                  interval={'start': start, 'end': end, 'start_inclusive': True, 'end_inclusive': False},
                  assumptions=['same_person_and_date_unresolved', 'local_clock', '부터_inclusive_전까지_exclusive'],
                  reason='explicit_temporal_and_scope_composition')
    for name in ('start', 'end', 'edge', 'scope', 'predicate'):
        result['anchors'].append({'role': name, 'text': match[name], 'span': list(match.span(name))})
    return result
