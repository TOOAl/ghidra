"""Experimental dependency review around the actual meeting semantic analyzer.

Registered downstream notes are caller-written, NOT generated/verified reasoning.
Invalidation is conservative, sticky and in-memory; no production decisions are
revoked automatically. Callers must register all dependencies truthfully.
"""
from copy import deepcopy
from uuid import uuid4

from .meeting_semantics import analyze_meeting
from .meeting_explanation import render_analysis
from .meeting_clarification import clarify_participant


class MeetingUnderstandingReview:
    def __init__(self, text, *, date_reference=None):
        self._text = text
        self._reference = deepcopy(date_reference)
        self._version = 1
        self._analysis = analyze_meeting(text, date_reference=date_reference)
        self._notes = {}
        self._history = []
        self._question_id = uuid4().hex

    def _facts(self):
        facts = deepcopy(self._analysis['asserted_conditions'])
        # Date depends on the reference record, even when the computed day is identical.
        if 'date_under_supplied_reference' in facts:
            facts['date_under_supplied_reference'] = {
                'value': facts['date_under_supplied_reference'],
                'reference': deepcopy(self._reference)}
        roles = self._analysis.get('participant_structure') or {}
        if roles.get('omitted_participant_identity') is not None:
            facts['omitted_participant_identity'] = {
                'name': roles['omitted_participant_identity'],
                'basis': deepcopy(self._analysis['participant_clarification'])}
        # Speech-act certainty must not silently increase through this layer.
        return facts

    def record_downstream_note(self, key, text, *, fact_dependencies=(), note_dependencies=()):
        if not isinstance(key, str) or not key or key in self._notes:
            raise ValueError('new nonempty note key required')
        facts = tuple(fact_dependencies)
        notes = tuple(note_dependencies)
        current = self._facts()
        if not facts and not notes:
            raise ValueError('explicit dependencies required')
        if any(name not in current for name in facts):
            raise ValueError('cannot depend on an unresolved fact')
        if any(name not in self._notes for name in notes):
            raise ValueError('existing earlier notes required; cycles forbidden')
        stale = any(self._notes[name]['status'] == 'needs_reassessment' for name in notes)
        self._notes[key] = {
            'text': text, 'origin': 'caller_written_not_verified',
            'fact_dependencies': list(facts), 'note_dependencies': list(notes),
            'registered_at_version': self._version,
            'basis': {name: deepcopy(current[name]) for name in facts},
            'status': 'needs_reassessment' if stale else 'recorded_not_verified',
            'invalidated_at_version': self._version if stale else None,
            'execution_authorized': False}

    def revise(self, text, *, date_reference=None):
        old_facts = self._facts()
        old_analysis = deepcopy(self._analysis)
        self._text = text
        self._reference = deepcopy(date_reference)
        self._analysis = analyze_meeting(text, date_reference=date_reference)
        return self._record_revision(old_facts, old_analysis, 'original_or_reference_revised')

    def answer_participant(self, question_id, answer, *, speaker_reference=None):
        if question_id != self._question_id or self._analysis['status'] != 'candidate_semantic_decomposition':
            return {'status': 'rejected_stale_or_foreign_question', 'version': self._version,
                    'user_message': (
                        '현재 원문의 참석자 질문을 구성하지 못해 이 답변을 연결하지 않았습니다. 기록은 바꾸지 않았습니다.'
                        if self._analysis['status'] != 'candidate_semantic_decomposition' else
                        '이 답변에 붙은 질문 표시는 현재 질문과 일치하지 않습니다. 예전 질문이나 다른 대화의 답일 수 있어 현재 기록은 바꾸지 않았습니다. '
                        '지금 새로 정정하려는 답이라면 현재 참석자 확인 질문에 연결해 보내주세요. 답변 내용이 틀렸다고 판단한 것은 아닙니다.') }
        old_facts, old_analysis = self._facts(), deepcopy(self._analysis)
        self._analysis = clarify_participant(self._text, answer, date_reference=self._reference,
                                            speaker_reference=speaker_reference)['analysis']
        event = self._record_revision(old_facts, old_analysis, 'participant_answer_revised')
        identity = self._analysis['participant_structure']['omitted_participant_identity']
        message = (f'현재 질문에 연결된 답변을 반영해, 회의하려는 사람을 ‘{identity}’로 기록했습니다. '
                   '이는 답변에 따른 기록이며 실제 신원이나 회의 가능 여부를 확인한 것은 아닙니다.'
                   if identity is not None else
                   '현재 질문의 답변은 받았지만, 회의하려는 사람의 이름을 확정하지 못했습니다. '
                   '이전 답변에 이름이 있었더라도 이번 해석에서는 미확인으로 두었습니다. 추가 확인이 필요합니다.')
        count = len(event['newly_invalidated_notes'])
        if count:
            message += f' 바뀐 정보에 의존하는 등록 메모 {count}개를 새로 재검토 대상으로 표시했습니다.'
        return {'status': 'answer_processed_not_identity_verified', 'event': event,
                'user_message': message}

    def _record_revision(self, old_facts, old_analysis, reason):
        new_facts = self._facts()
        self._version += 1
        self._question_id = uuid4().hex
        changed = sorted(name for name in old_facts.keys() | new_facts.keys()
                         if name not in old_facts or name not in new_facts or old_facts[name] != new_facts[name])
        affected = []
        # Insertion order is topological because only earlier notes may be dependencies.
        for key, note in self._notes.items():
            if (set(changed).intersection(note['fact_dependencies']) or
                    any(self._notes[name]['status'] == 'needs_reassessment'
                        for name in note['note_dependencies'])):
                if note['status'] != 'needs_reassessment':
                    note['status'] = 'needs_reassessment'
                    note['invalidated_at_version'] = self._version
                    affected.append(key)
        event = {'version': self._version, 'reason': reason, 'changed_facts': changed,
                 'newly_invalidated_notes': affected, 'before': old_analysis,
                 'after': deepcopy(self._analysis)}
        self._history.append(event)
        return deepcopy(event)

    def snapshot(self):
        stale_count = sum(note['status'] == 'needs_reassessment' for note in self._notes.values())
        notice = (f'이전 해석에 의존하는 등록 메모 {stale_count}개를 다시 검토해야 합니다. '
                  '메모는 호출자가 작성한 것으로, 두뇌가 스스로 생성하거나 검증한 판단은 아닙니다.'
                  if stale_count else
                  '현재 등록 메모 중 재검토 표시가 붙은 것은 없습니다. 메모의 내용이 옳다고 검증됐다는 뜻은 아닙니다.')
        return deepcopy({'version': self._version, 'analysis': self._analysis,
                         'notes': self._notes, 'history': self._history,
                         'user_explanation': render_analysis(self._analysis),
                         'participant_question': ({'id': self._question_id, 'version': self._version,
                             'text': f"{self._analysis['asserted_conditions']['named_participant']}와 회의하려는 사람은 누구인가요?",
                             'purpose': 'supply_or_correct_omitted_participant',
                             'identity_verified': False}
                             if self._analysis['status'] == 'candidate_semantic_decomposition' else None),
                         'review_notice': notice,
                         'execution_authorized': False,
                         'limits': ['in_memory_experimental_only', 'unregistered_dependencies_not_detected',
                                    'unchanged_notes_are_not_verified_true',
                                    'sticky_invalidation_no_automatic_reapproval',
                                    'no_global_revocation_or_learning']})
