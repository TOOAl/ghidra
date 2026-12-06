"""Small explicit grammar for an email-task pilot, not general comprehension.

Unsupported clauses are exposed rather than silently discarded. Interpretation
and plan are generated from supported clauses; no external model is consulted.
"""
import re
from .cognitive_cycle import CognitiveCycle

_PATTERNS = (
    ('request', re.compile(r'Write an email to the coordinator asking whether a (Monday|Tuesday|Wednesday|Thursday|Friday|Saturday|Sunday) slot is available', re.I)),
    ('unavailable', re.compile(r'State that you are unavailable before (noon|[1-9]|1[0-2])', re.I)),
    ('no_confirmation_claim', re.compile(r'Do not claim that a booking has been confirmed', re.I)),
)


def interpret_email_task(source):
    if not isinstance(source, str) or not source.strip():
        raise ValueError('nonempty task source required')
    clauses = [part.strip() for part in source.split('.') if part.strip()]
    parsed, anchors, unresolved = {}, [], []
    for clause in clauses:
        matches = [(kind, pattern.fullmatch(clause)) for kind, pattern in _PATTERNS]
        matches = [(kind, match) for kind, match in matches if match is not None]
        if len(matches) != 1:
            unresolved.append({'text': clause, 'reason': 'unsupported_clause'})
            continue
        kind, match = matches[0]
        if kind in parsed:
            unresolved.append({'text': clause, 'reason': 'duplicate_or_conflicting_directive'})
            continue
        parsed[kind] = match.group(1) if match.lastindex else True
        anchors.append({'kind': kind, 'quote': clause})
    missing = sorted({'request', 'unavailable', 'no_confirmation_claim'} - set(parsed))
    result = {'schema': 1, 'source': source, 'grammar': 'email_pilot_v1',
              'anchors': anchors, 'unresolved': unresolved, 'missing': missing,
              'status': 'needs_context', 'plan': None,
              'understanding_scope': 'explicit_grammar_only', 'human_review': 'pending'}
    if missing or unresolved:
        return result
    # Numeric clock times lack am/pm here; recognize ambiguity, never invent it.
    if parsed['unavailable'].lower() != 'noon':
        result['unresolved'].append({'text': parsed['unavailable'], 'reason': 'time_requires_am_pm_context'})
        return result
    day = parsed['request'].capitalize()
    result.update(status='interpreted_within_grammar',
                  goal=f'담당자에게 {day} 시간대의 이용 가능 여부를 문의한다',
                  conditions=['정오 이전 일정 불가를 보존한다', '예약이 확정됐다고 주장하지 않는다',
                              '정오 이후 모든 시간에 가능하다고 확대하지 않는다'],
                  unknowns=['실제 예약 상태', '정오 이후 개인의 전체 가용 시간', '구체 날짜·활동', '분량 제한'],
                  plan=['사정(정오 이전 불가)을 문의 이유와 연결한다',
                        f'{day}에 정오 또는 이후 시간대가 있는지 문의하는 초안을 작성한다',
                        '원문과 대조하여 조건 누락·가용 시간 확대·예약 확정 주장을 검토한다'],
                  assumptions=['정오 또는 이후를 문의 범위로 제안하며, 실제 개인 일정 확정으로 해석하지 않는다'])
    return result


def cycle_from_interpretation(interpretation):
    if interpretation.get('status') != 'interpreted_within_grammar':
        raise ValueError('unresolved interpretation cannot become an execution plan')
    return CognitiveCycle(interpretation['goal'], interpretation['conditions'], interpretation['plan'])
