"""Shared, deliberately narrow Korean availability wording guard.

Pattern detection is not comprehensive semantic understanding. No match is NOT
certification of unambiguity. Only the two explicit grammar forms are recognized.
"""
import re
from copy import deepcopy
from .availability_language import parse_availability

_TIME = r'(?:정오|자정|오전\s*\d{1,2}시|오후\s*\d{1,2}시|\d{1,2}:\d{2}|\d{1,2}시)'
_RANGE = re.compile(_TIME + r'\s*(?:~|〜|～|부터|에서|[-–—])\s*' + _TIME)
_AVAILABILITY = re.compile(r'가능|가용|시간이\s*(?:됩|된|되|된다|안)|시간대')


def inspect_availability(text):
    if not isinstance(text, str):
        raise ValueError('text required')
    findings = []
    # Keep unsupported exceptions in the same line; do not discard them after a period.
    for line in text.splitlines():
        if not _RANGE.search(line) or not _AVAILABILITY.search(line):
            continue
        parsed = parse_availability(line.strip())
        if parsed['status'] != 'parsed_within_grammar':
            findings.append({'quote': line, 'reason': parsed['reason']})
    return {'status': 'needs_clarification' if findings else 'no_issue_detected_in_supported_patterns',
            'findings': findings, 'coverage': 'Korean time-range availability patterns only; not semantic certification'}


def clarification_answer(report):
    quotes = '\n'.join('• ' + finding['quote'][:500] for finding in report['findings'][:3])
    return ('가용시간 표현의 범위를 확인해야 합니다.\n' + quotes +
            '\n해당 구간 내내 시간이 된다는 뜻인가요, 아니면 구간 안에 가능한 시간대가 하나 이상 있다는 뜻인가요?'
            '\n정확한 시작·끝 시각과 사람·날짜도 확인해 주세요. 아직 전체 가용 또는 불가로 판단하지 않았습니다.')


def input_clarification(text):
    report = inspect_availability(text)
    if report['status'] != 'needs_clarification':
        return None
    return {'answer': clarification_answer(report), 'availability_guard': {**report, 'stage': 'input'},
            'engine': {'online': False, 'engine_id': 'availability_clarification',
                       'engine_name': '가용시간 범위 확인', 'kind': 'clarification'},
            'recalled': [], 'saved_tokens_pct': 0,
            'hallucination_audit': {'grade': 'caution', 'badge': '가용시간 범위 확인 필요',
                                    'shield_triggered': True, 'reason': '일부 또는 전체인지 확인 전입니다.'}}


def guard_response(payload):
    """Top-level answer/reply only; do not rewrite code, stored notes or raw evidence."""
    if not isinstance(payload, dict) or not any(isinstance(payload.get(k), str) for k in ('answer', 'reply')):
        return payload
    if (isinstance(payload.get('availability_guard'), dict) and
            payload['availability_guard'].get('stage') == 'input' and
            any(payload.get(k) == clarification_answer(payload['availability_guard']) for k in ('answer', 'reply'))):
        return deepcopy(payload)
    guarded = deepcopy(payload)
    reports = {}
    for key in ('answer', 'reply'):
        if not isinstance(payload.get(key), str):
            continue
        prior_field = (payload.get('availability_output_guard') or {}).get('fields', {}).get(key)
        if (isinstance(prior_field, dict) and prior_field.get('status') == 'needs_clarification' and
                payload[key] == clarification_answer(prior_field)):
            reports[key] = prior_field
            continue
        report = inspect_availability(payload[key])
        reports[key] = report
        if report['status'] == 'needs_clarification':
            guarded[key] = clarification_answer(report)
    if any(r.get('status') == 'needs_clarification' for r in reports.values()):
        if 'known' in guarded:
            guarded['known'] = False
        if 'answer' in reports:
            guarded['hallucination_audit'] = {**(guarded.get('hallucination_audit') or {}),
                'grade': 'caution', 'badge': '가용시간 범위 확인 필요', 'shield_triggered': True,
                'reason': '답변의 범위 표현을 확인해야 하므로 원답변 대신 확인 질문을 표시합니다.'}
    if reports:
        # Preserve a prior blocked-output report when called by both bridge and HTTP boundary.
        prior = payload.get('availability_output_guard')
        guarded['availability_output_guard'] = prior or {'stage': 'output', 'fields': reports}
    return guarded
