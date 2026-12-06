"""Explicit wording for interval reasoning; a tiny grammar, not general NLP."""
import re


def _minute(clock):
    hour, minute = map(int, clock.split(':'))
    if minute >= 60 or hour > 24 or (hour == 24 and minute):
        raise ValueError('invalid clock')
    return hour * 60 + minute


def parse_availability(text):
    """Only two complete sentence templates are understood. No substring inference."""
    if not isinstance(text, str) or not text.strip():
        raise ValueError('text required')
    patterns = [
        ('throughout', r'(\d{2}:\d{2})부터 (\d{2}:\d{2}) 직전까지 내내 시간이 됩니다\.'),
        ('some', r'(\d{2}:\d{2})부터 (\d{2}:\d{2}) 직전 사이에 가능한 시간대가 하나 이상 있습니다\.')]
    for quantifier, pattern in patterns:
        match = re.fullmatch(pattern, text.strip())
        if not match:
            continue
        try:
            start, end = map(_minute, match.groups())
            if start >= end:
                raise ValueError('invalid interval')
        except ValueError:
            return {'status': 'needs_clarification', 'reason': 'invalid_interval', 'source': text}
        return {'status': 'parsed_within_grammar', 'quantifier': quantifier,
                'start': start, 'end': end, 'source': text}
    return {'status': 'needs_clarification', 'reason': 'quantifier_or_expression_unresolved',
            'source': text, 'question': '해당 구간 내내 가능한가요, 아니면 구간 안에 가능한 시간대가 일부 있다는 뜻인가요?'}


def ingest_availability(judgment, evidence_id, person, date, text):
    parsed = parse_availability(text)
    if parsed['status'] == 'parsed_within_grammar':
        judgment.add_availability(evidence_id, person, date, parsed['start'], parsed['end'],
                                  text, quantifier=parsed['quantifier'])
    return parsed


def describe_availability(judgment):
    snapshot = judgment.snapshot()
    claim, current = snapshot['claim'], snapshot['current']
    def clock(value):
        return f'{value // 60:02d}:{value % 60:02d}'
    descriptions = {
        'supported_under_recorded_assumptions': '기록된 근거와 가정하에서 주장 구간 내내의 가용성을 지지합니다. 현실의 사실을 인증한 것은 아닙니다.',
        'contradicted_under_recorded_assumptions': '기록된 불가 구간이 전체 가용 주장에 대한 반례입니다. 근거의 진실성은 별도 확인해야 합니다.',
        'inconsistent_evidence_under_recorded_assumptions': '같은 시간에 가능·불가 근거가 충돌합니다. 어느 출처가 사실인지 확정하지 않습니다.',
        'unsupported_not_established_false': '주장 구간 내내 가능하다는 근거가 충분하지 않습니다. 불가능하다는 뜻은 아닙니다.'}
    evidence = []
    for key, item in current['evidence_snapshot'].items():
        if not item['active']:
            continue
        meaning = {'available': '구간 내내 가능', 'available_some': '구간 안에 가능한 시간대가 하나 이상 존재',
                   'available_unknown': '전체인지 일부인지 미확인', 'unavailable': '구간 내내 불가'}[item['kind']]
        evidence.append({'id': key, 'text': f"{item['person'] or '사람 미확인'} / {item['date'] or '날짜 미확인'} / {clock(item['start'])}부터 {clock(item['end'])} 직전까지: {meaning}", 'source': item['source']})
    return {'claim': f"{claim['person']} / {claim['date']} / {clock(claim['start'])}부터 {clock(claim['end'])} 직전까지 내내 시간이 된다는 주장",
            'conclusion': descriptions[current['verdict']], 'evidence': evidence,
            'clarification_required': bool(current['ambiguous_quantifier'] or current['unresolved_scope']),
            'limits': '명시 구간·동일 대상·같은 로컬 시계 가정. 일반 자연어 이해나 출처 인증이 아닙니다.'}
