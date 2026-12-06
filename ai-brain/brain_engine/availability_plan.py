"""Experimental structured request -> conditional scheduling assessment.

No natural-language purpose inference, calendar access, learning, booking or
permission grant. Caller-provided facts are assumptions, not authenticated truth.
Every call recomputes the assessment; never mutates interpretation or request.
"""
from copy import deepcopy
from datetime import date

QUESTIONS = {
    'purpose': '시간 정보를 어떤 작업에 사용하려는지 알려주세요.',
    'person': '누구의 가용시간인지 알려주세요.',
    'date': '어느 날짜의 일정인지 YYYY-MM-DD로 알려주세요.',
    'duration_minutes': '회의에 필요한 연속 시간을 분 단위로 알려주세요.',
    'requested_start': '검토할 시작 시각을 자정 이후 분 단위로 지정해주세요.',
    'scope': '구간 내내 가능한가요? 일부라면 회의 길이를 수용하는 구체적인 연속 구간을 알려주세요.',
    'interval': '검토할 가용시간 구간을 명시해주세요.',
    'start_boundary': '희망 시작 시각이 구간의 시작점과 같습니다. 그 시작점도 가능한가요?',
}


def assess_plan(interpretation, request):
    evidence, conditions = deepcopy(interpretation), deepcopy(request)
    result = {'status': 'needs_clarification', 'missing': [], 'questions': [],
              'temporal_fit': 'unresolved', 'proposal': None,
              'execution_authorized': False, 'execution_performed': False,
              'experimental': True, 'evidence': evidence, 'conditions': conditions,
              'limits': ['caller_facts_not_verified', 'single_person_local_day_only',
                         'no_calendar_conflict_check', 'no_purpose_inference',
                         'meeting_occupies_half_open_interval', 'no_permission_evaluation']}
    missing = result['missing']
    if conditions.get('purpose') != 'assess_meeting_time':
        missing.append('purpose')
    if not isinstance(conditions.get('person'), str) or not conditions['person'].strip():
        missing.append('person')
    try:
        date.fromisoformat(conditions.get('date', ''))
    except (ValueError, TypeError):
        missing.append('date')
    duration, start = conditions.get('duration_minutes'), conditions.get('requested_start')
    if type(duration) is not int or not 0 < duration <= 1440:
        missing.append('duration_minutes')
    if type(start) is not int or not 0 <= start < 1440:
        missing.append('requested_start')
    # Some availability does not guarantee even a one-minute continuous meeting.
    if evidence.get('scope') != 'throughout' or not str(evidence.get('status', '')).startswith('interpreted_under_'):
        missing.append('scope')
    interval = evidence.get('interval')
    valid_interval = (isinstance(interval, dict) and
                      type(interval.get('start')) is int and type(interval.get('end')) is int and
                      0 <= interval['start'] < interval['end'] <= 1440)
    if not valid_interval:
        missing.append('interval')
    if not any(key in missing for key in ('scope', 'interval', 'duration_minutes', 'requested_start')):
        lower, upper = interval['start'], interval['end']
        if start < lower or start + duration > upper:
            result['temporal_fit'] = 'outside_supported_window'
        elif start == lower and interval.get('start_inclusive') is not True:
            if interval.get('start_inclusive') is False:
                result['temporal_fit'] = 'outside_supported_window'
            else:
                missing.append('start_boundary')
        else:
            # End equal to upper occupies no instant at upper (half-open meeting).
            result['temporal_fit'] = 'fits_under_recorded_assumptions'
    result['questions'] = [{'condition': key, 'question': QUESTIONS[key]} for key in missing]
    if not missing:
        if result['temporal_fit'] == 'fits_under_recorded_assumptions':
            result['status'] = 'conditional_proposal_only'
            result['proposal'] = {'person': conditions['person'], 'date': conditions['date'],
                                  'start': start, 'end': start + duration,
                                  'end_exclusive': True, 'booking_status': 'not_booked'}
        else:
            result['status'] = 'requested_time_not_supported'
    return result
