"""Experimental, closed-grammar context interpretation. Not production NLP.

A rejected READING is not a negated availability fact. For example, rejecting
an existential-only reading does not deny existence implied by throughout.
Only explicit same-speaker/day narrative framing binds context to the body.
"""
import re

from .availability_interpretation import interpret

FRAME = '화자는 같은 날 자신의 일정을 설명한다. 이어서 다음을 명시했다: '
READINGS = {
    '그 구간에서 가능한 시간이 일부 있다는 뜻': 'some_only_reading',
    '그 구간 내내 가능하다는 뜻': 'throughout_reading',
}
ASSERTIONS = {
    '그 구간 전체에서 언제나 가능하다는 뜻이다.': 'throughout',
    '그 안에 가능한 시간대가 하나 이상 있다는 뜻이다.': 'some',
}


def interpret_context(text, context=''):
    base = interpret(text)
    result = {**base, 'context_source': context, 'context_used': False,
              'rejected_readings': [], 'context_anchors': [],
              'negative_availability_intervals': [],
              'purpose': 'unmeasured', 'plan': None}
    if not context:
        return result
    # Do not ignore unsupported context just because the body is interpretable.
    result.update(status='unresolved', scope='unknown', reason='unsupported_context_or_binding')
    if not isinstance(text, str) or not isinstance(context, str) or not context.startswith(FRAME):
        return result
    body = re.fullmatch(r'(\d{2}:\d{2})~(\d{2}:\d{2})에 시간이 됩니다\.', text)
    if not body:
        return result
    def minute(value):
        hour, mins = map(int, value.split(':'))
        if hour > 24 or mins > 59 or (hour == 24 and mins):
            raise ValueError('invalid clock')
        return hour * 60 + mins
    try:
        start, end = map(minute, body.groups())
        if start >= end:
            raise ValueError('invalid interval')
    except ValueError:
        return {**result, 'reason': 'invalid_interval'}
    # Parse the correction as two clauses, preserving what each one targets.
    tail = context[len(FRAME):]
    correction = re.fullmatch(r'(.+?)(이 아니라 |은 아니고, )(.+)', tail)
    if not correction or correction[1] not in READINGS or correction[3] not in ASSERTIONS:
        return result
    rejected, assertion = READINGS[correction[1]], ASSERTIONS[correction[3]]
    if ((rejected == 'some_only_reading' and assertion != 'throughout') or
            (rejected == 'throughout_reading' and assertion != 'some')):
        return {**result, 'reason': 'conflicting_or_unsupported_correction'}
    result.update(status='interpreted_under_explicit_context_conventions', scope=assertion,
                  reason='explicit_scope_correction', context_used=True,
                  interval={'start': start, 'end': end, 'start_inclusive': None, 'end_inclusive': None},
                  rejected_readings=[rejected],
                  assumptions=['same_speaker_day_binding_asserted_by_context_not_verified',
                               'local_clock', 'tilde_endpoint_inclusion_unresolved'],
                  binding={'status': 'asserted_in_supported_frame', 'anchor': FRAME},
                  negative_availability_intervals=[])
    # Offsets refer to the complete context, not just a stripped clause.
    for role, group in [('rejected_reading', 1), ('asserted_reading', 3)]:
        a, b = correction.span(group)
        result['context_anchors'].append({'role': role, 'text': correction[group],
                                          'span': [a + len(FRAME), b + len(FRAME)]})
    return result
