"""Experimental semantic decomposition of one reviewed Korean request family.

Not a general interpreter or an infallible understanding layer. No plan adapter:
participant names must not become availability owners without more evidence.
"""
from copy import deepcopy
from datetime import date, timedelta
import re
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError

PATTERN = re.compile(
    r'(?P<participant>[가-힣A-Za-z][가-힣A-Za-z0-9 ]{0,39})(?:와|과) '
    r'(?P<relative_date>내일) (?P<period>오전|오후) '
    r'(?P<hour>한|두|세|네|다섯|여섯|일곱|여덟|아홉|열|열한|열두|[0-9]{1,2}) 시에 '
    r'(?P<duration>[0-9]{1,4})분(?P<approx> 정도)? '
    r'(?P<act>회의할 수 있을까요\?)'
)
HOURS = dict(zip(['한','두','세','네','다섯','여섯','일곱','여덟','아홉','열','열한','열두'], range(1,13)))


def analyze_meeting(text, *, date_reference=None):
    result = {'status':'unresolved', 'source':text, 'experimental':True,
              'interpretation_review':'assistant_draft_pending_user',
              'anchors':[], 'asserted_conditions':{}, 'unresolved':[],
              'participant_structure':None,
              'planning_request':None, 'execution_authorized':False,
              'limits':['closed_grammar_development_case', 'no_general_language_guarantee',
                        'no_calendar_or_identity_verification', 'not_a_plan_or_booking']}
    match = PATTERN.fullmatch(text) if isinstance(text,str) else None
    if not match:
        return {**result,'reason':'unsupported_expression_no_partial_extraction'}
    hour_text = match['hour']
    hour = HOURS[hour_text] if hour_text in HOURS else int(hour_text)
    duration = int(match['duration'])
    if not 1 <= hour <= 12 or not 0 < duration <= 1440:
        return {**result,'reason':'invalid_numeric_condition'}
    for field in ('participant','relative_date','period','hour','duration','approx','act'):
        if match[field] is not None:
            result['anchors'].append({'field':field,'text':match[field], 'span':list(match.span(field))})
    result.update(status='candidate_semantic_decomposition', reason='explicit_roles_and_conditions')
    conditions = result['asserted_conditions']
    conditions.update(named_participant=match['participant'],
                      relative_date={'offset_days':1,'surface':match['relative_date']},
                      start_minute=(hour % 12 + (12 if match['period']=='오후' else 0))*60,
                      duration={'minutes':duration,'precision':'approximate' if match['approx'] else 'specified_minutes'},
                      speech_act={'candidate':'meeting_feasibility_question',
                                  'not_established':['booking_instruction','execution_permission']})
    # The omitted subject is not automatically the speaker, addressee or evidence owner.
    # Nor does this sentence establish that the meeting has exactly two participants.
    result['participant_structure'] = {
        'named_participant': match['participant'],
        'omitted_participant_identity': None,
        'speaker_identity': None, 'addressee_identity': None,
        'availability_owner_identity': None,
        'participant_list_complete': False,
        'participant_count': None,
        'basis': 'named_participant_explicit_others_not_resolved'}
    result['unresolved'].extend(['omitted_participant_identity', 'speaker_addressee_binding',
                                 'availability_owner_binding','other_participants_and_calendars'])
    result['date_reference_record'] = deepcopy(date_reference)
    try:
        if not isinstance(date_reference,dict):
            raise ValueError('reference missing')
        if not all(isinstance(date_reference.get(k),str) and date_reference[k].strip()
                   for k in ('local_date','timezone','source')):
            raise ValueError('reference incomplete')
        local_day = date.fromisoformat(date_reference['local_date'])
        ZoneInfo(date_reference['timezone'])
        conditions['date_under_supplied_reference']=(local_day+timedelta(days=1)).isoformat()
        result['limits'].append('reference_is_caller_asserted_not_authenticated')
    except (ValueError,TypeError,OverflowError,ZoneInfoNotFoundError):
        result['unresolved'].append('relative_date_reference')
    if match['approx']:
        result['unresolved'].append('duration_tolerance')
    return result
