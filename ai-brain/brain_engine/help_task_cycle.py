"""Bounded help-role exercise: delegate, inspect, revise, delegate again.

Candidates are supplied by caller; no actual worker is called. Template matches
never become certified semantic truth or an automatically accepted answer.
"""
from .cognitive_cycle import CognitiveCycle
from .help_claim_entailment import assess_help_claim


def _receive_and_review(cycle, sentence, claim):
    delegation_id = cycle.delegate('provided_candidate_worker', '원문 범위·역할·근거 제안')
    candidate_text = f"{claim.get('role')} {claim.get('span')} {claim.get('source_id')}"
    cycle.receive(candidate_text, 'caller_supplied_candidate', delegation_id=delegation_id)
    try:
        finding = assess_help_claim(sentence, claim)
    except ValueError as exc:
        return {'state': 'invalid_candidate', 'reason': str(exc)}
    decision = finding['decision']
    condition = 'violated' if decision == 'reject_under_template' else 'unknown'
    rationale = (finding['reason'] if condition == 'violated' else
                 '추가 문맥 또는 의미 검증 필요: ' + finding['reason'])
    checks = [{'condition_index': 0, 'status': 'satisfied',
               'source_quote': sentence[slice(*claim['span'])],
               'output_quote': str(claim['span']), 'rationale': '원문 해시와 범위 일치'},
              {'condition_index': 1, 'status': condition,
               'source_quote': sentence[slice(*claim['evidence_span'])],
               'output_quote': claim['role'], 'rationale': rationale}]
    cycle.review_grounded(cycle.review_identity(), 'revise', checks)
    return {'state': decision, 'finding': finding, 'rationale': rationale}


def review_help_task(sentence, claim, *, retry_claim=None):
    if not isinstance(sentence, str) or not sentence.strip():
        raise ValueError('sentence required')
    cycle = CognitiveCycle('문장 속 도운 쪽과 근거를 검토',
        ['후보가 현재 원문에 묶여 있다', '조사·서술어가 역할을 뒷받침한다'],
        ['원문과 후보의 필요한 근거를 지정', '후보 분석을 위임', '후보를 반박·보류·재계획'],
        task_source=sentence)
    first = _receive_and_review(cycle, sentence, claim)
    if first['state'] == 'invalid_candidate':
        return {**first, 'cycle': cycle.snapshot()}
    decision = first['state']
    if decision == 'reject_under_template':
        plan = ['역할 후보를 다시 요청', '새 후보를 원문 조사·서술어와 재검토',
                '지원하지 않는 구조면 별도 근거 요청']
    elif decision == 'ask_for_evidence':
        plan = ['부족한 문맥·역할 근거를 요청', '새 증거로 후보를 검토',
                '미확인 시 근거 부족으로 종료']
    else:
        plan = ['독립 문맥 근거를 확인', '의미 역할을 재검토',
                '증거 없으면 잠정 제안으로 종료']
    cycle.revise_plan(plan, first['rationale'])
    if retry_claim is None:
        return {'state': decision, 'finding': first['finding'], 'cycle': cycle.snapshot()}
    second = _receive_and_review(cycle, sentence, retry_claim)
    if second['state'] == 'invalid_candidate':
        return {'state': 'retry_invalid', 'first': first, 'retry': second,
                'cycle': cycle.snapshot()}
    # Stop after a bounded retry, with a recorded review. A template match is not
    # accepted as learned truth; the pending semantic gap is visible in the record.
    return {'state': 'retry_reviewed', 'first': first, 'retry': second,
            'semantic_decision': 'pending_independent_evidence', 'cycle': cycle.snapshot()}
