"""End-to-end pilot: question -> required evidence -> delegated claims -> revision.

A narrow Korean question recognizer, not unrestricted language understanding.
Unrecognised questions abstain. Caller supplies trusted role metadata; UI color
causes require independent UI evidence, never inferred from a screenshot.
"""
from .turn_provenance import check_attribution


def plan_provenance_question(question):
    if not isinstance(question, str) or not question.strip():
        raise ValueError('question required')
    sender = any(word in question for word in ('누가 보냈', '누가 썼', '발신자', '누가 한 말'))
    color_word = any(word in question for word in ('왜 빨간', '빨간색 이유', '왜 붉', '색이 변'))
    message_context = any(word in question for word in ('메시지', '글씨', '화면', '채팅', '빨간 부분'))
    color = color_word and message_context
    if not (sender or color):
        return {'status': 'abstain', 'reason': 'question intent not established'}
    needs = []
    if sender:
        needs.append('trusted_message_role')
    if color:
        needs.append('ui_rendering_evidence')
    return {'status': 'planned', 'needs': needs,
            'delegations': ([{'task': 'report current message role', 'required': 'trusted_message_role'}]
                            if sender else []) +
                           ([{'task': 'retrieve trusted UI rendering trace', 'required': 'ui_rendering_evidence'}]
                            if color else []),
            'unresolved': needs[:]}


def review_provenance_result(plan, *, turns, turn_index, claimed_sender=None,
                             ui_cause=None, ui_evidence=None):
    if not isinstance(plan, dict) or plan.get('status') != 'planned':
        raise ValueError('planned question required')
    needs = plan['needs']
    if not isinstance(needs, list) or not needs or any(x not in
            ('trusted_message_role', 'ui_rendering_evidence') for x in needs):
        raise ValueError('invalid plan needs')
    findings, missing, contradictions = {}, [], []
    if 'trusted_message_role' in needs:
        if claimed_sender is None:
            missing.append('worker_sender_claim')
        else:
            verdict = check_attribution(turns, turn_index, current_sender=claimed_sender)
            findings['sender'] = verdict
            if verdict['decision'] == 'revise':
                contradictions.append('sender_claim_vs_role_metadata')
    if 'ui_rendering_evidence' in needs:
        if ui_evidence is None:
            missing.append('ui_rendering_evidence')
        else:
            # Mere text labels are not trusted rendering traces.
            if not isinstance(ui_evidence, dict) or ui_evidence.get('kind') != 'trusted_render_trace' or not ui_evidence.get('reference'):
                missing.append('trusted_ui_render_trace')
            elif not isinstance(ui_cause, str) or not ui_cause.strip():
                missing.append('ui_cause_claim')
            else:
                findings['ui_cause'] = {'claim': ui_cause, 'reference': ui_evidence['reference'],
                                        'cause_verified': False}
    next_action = ('revise_plan' if contradictions else 'ask_for_evidence' if missing else
                   'review_claims_not_certified')
    return {'next_action': next_action, 'contradictions': contradictions, 'missing': missing,
            'findings': findings, 'world_truth_verified': False}
