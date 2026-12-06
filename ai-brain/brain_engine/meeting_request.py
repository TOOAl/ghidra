"""Experimental closed-grammar Korean request extraction, not general NLU.

Every character must match the supported request; never harvest slots from an
unsupported sentence or treat booking permission as a request to assess time.
"""
from copy import deepcopy
from datetime import date
import hashlib
import json
import re

from .availability_plan import assess_plan

PATTERN = re.compile(
    r'(?:(?P<person>[가-힣A-Za-z][가-힣A-Za-z0-9 ]{0,39})의 일정에서 )?'
    r'(?:(?P<date>\d{4}-\d{2}-\d{2})에 )?'
    r'(?:(?P<start>\d{2}:\d{2})에 시작하는 )?'
    r'(?:(?P<duration>\d{1,4})분 )?'
    r'(?P<purpose>회의가 가능한지 (?:검토해 주세요|확인해 주세요))\.'
)


def parse_meeting_request(text):
    result = {'status': 'unresolved', 'source': text, 'request': {}, 'anchors': [],
              'invalid_fields': [], 'experimental': True,
              'purpose_inference': 'closed_grammar_only', 'execution_authorized': False}
    if not isinstance(text, str):
        return {**result, 'reason': 'invalid_input'}
    match = PATTERN.fullmatch(text)
    if not match:
        return {**result, 'reason': 'unsupported_request_do_not_extract_partial_slots',
                'question': '하려는 작업이 회의 가능 시간 검토인지 알려주세요. 예약·취소는 이 실험에서 실행하지 않습니다.'}
    request = {'purpose': 'assess_meeting_time'}
    # Exact original spans are kept even when a numeric/date value is rejected.
    for group, field in [('person','person'), ('date','date'), ('start','requested_start'),
                         ('duration','duration_minutes'), ('purpose','purpose')]:
        value = match[group]
        if value is None:
            continue
        result['anchors'].append({'field': field, 'text': value, 'span': list(match.span(group))})
        try:
            if group == 'person':
                request[field] = value
            elif group == 'date':
                date.fromisoformat(value)
                request[field] = value
            elif group == 'start':
                hour, minute = map(int, value.split(':'))
                if hour > 23 or minute > 59:
                    raise ValueError('invalid clock')
                request[field] = hour * 60 + minute
            elif group == 'duration':
                duration = int(value)
                if not 0 < duration <= 1440:
                    raise ValueError('invalid duration')
                request[field] = duration
        except ValueError:
            result['invalid_fields'].append(field)
    result.update(status='parsed_within_request_grammar', request=request,
                  reason='explicit_meeting_assessment_request')
    return result


def interpretation_digest(interpretation):
    """Content link only, not authorship/truth authentication."""
    return hashlib.sha256(json.dumps(interpretation, ensure_ascii=False, sort_keys=True,
                                    separators=(',', ':')).encode('utf-8')).hexdigest()


def check_evidence_binding(interpretation, request, scope):
    """Exact recorded-name/date matching; no alias or real-world identity resolution."""
    if not isinstance(scope, dict) or any(not isinstance(scope.get(k), str) or not scope[k].strip()
                                          for k in ('person', 'date', 'source_id', 'interpretation_sha256')):
        return {'status': 'missing_evidence_scope', 'record_verified': False}
    try:
        date.fromisoformat(scope['date'])
    except ValueError:
        return {'status': 'invalid_evidence_date', 'record_verified': False}
    if scope['interpretation_sha256'] != interpretation_digest(interpretation):
        return {'status': 'stale_or_different_interpretation', 'record_verified': False}
    mismatches = [field for field in ('person', 'date') if field in request and scope[field] != request[field]]
    if mismatches:
        return {'status': 'recorded_scope_mismatch', 'fields': mismatches, 'record_verified': False}
    if any(field not in request for field in ('person', 'date')):
        return {'status': 'request_scope_incomplete', 'record_verified': False}
    return {'status': 'matches_caller_record_only', 'source_id': scope['source_id'],
            'record_verified': False, 'limits': ['names_are_not_identity_proof',
                                               'same_local_clock_assumed', 'source_id_not_authenticated']}


def assess_meeting_request(interpretation, text, *, evidence_scope=None):
    parsed = parse_meeting_request(text)
    # Failure is explicit; do not silently reinterpret an unsupported purpose.
    if parsed['status'] == 'unresolved':
        return {'status': 'request_interpretation_unresolved', 'request_interpretation': parsed,
                'assessment': None, 'execution_authorized': False, 'execution_performed': False}
    assessment = assess_plan(interpretation, parsed['request'])
    binding = check_evidence_binding(interpretation, parsed['request'], evidence_scope)
    if binding['status'] not in ('matches_caller_record_only', 'request_scope_incomplete'):
        assessment['proposal'] = None
        assessment['status'] = 'needs_clarification'
        assessment['temporal_fit'] = 'not_applied_due_to_evidence_binding'
        assessment['missing'].append('evidence_binding')
        assessment['questions'].append({'condition': 'evidence_binding',
                                        'question': '이 가용시간 근거가 누구의 어느 날짜 일정인지 원자료와 연결해 확인해주세요.'})
    return {'status': 'assessed_under_explicit_assumptions', 'request_interpretation': parsed,
            'assessment': assessment, 'evidence_binding': binding,
            'evidence_scope_record': deepcopy(evidence_scope),
            'execution_authorized': False, 'execution_performed': False}
