"""Experimental follow-up to the omitted-participant question.

Only explicit synthetic-name answers and '저입니다.' are supported. Linkage to
the question is caller-asserted, not authenticated. Always reanalyze the original
sentence; never retain a previous answer silently. No calendar or plan adapter.
"""
from copy import deepcopy
import re
from .meeting_semantics import analyze_meeting
from .meeting_explanation import render_analysis


def clarify_participant(text, answer, *, date_reference=None, speaker_reference=None):
    analysis = analyze_meeting(text, date_reference=date_reference)
    record = {'answer': answer, 'speaker_reference': deepcopy(speaker_reference),
              'status': 'unsupported_answer', 'verified': False,
              'question_link': 'caller_asserted_answer_to_omitted_participant_question'}
    analysis['participant_clarification'] = record
    identity = None
    if analysis['status'] != 'candidate_semantic_decomposition':
        record['status'] = 'original_sentence_unresolved'
    elif answer == '저입니다.':
        if (isinstance(speaker_reference, dict) and
                all(isinstance(speaker_reference.get(k), str) and speaker_reference[k].strip()
                    for k in ('name', 'source'))):
            identity = speaker_reference['name']
            record['status'] = 'speaker_reference_asserted'
        else:
            record['status'] = 'speaker_reference_required'
    elif isinstance(answer, str):
        # Deliberately bounded fixtures, not a general person-name recognizer.
        match = re.fullmatch(r'(가상인물 [A-Z])입니다\.', answer)
        if match:
            identity = match[1]
            record['answer_anchor'] = {'text': identity, 'span': list(match.span(1))}
            record['status'] = 'name_asserted_in_answer'
    if identity is not None:
        roles = analysis['participant_structure']
        if identity == roles['named_participant']:
            # Same written name does not establish self-meeting or distinct people.
            record['status'] = 'same_name_requires_disambiguation'
        else:
            roles['omitted_participant_identity'] = identity
            if answer == '저입니다.':
                roles['speaker_identity'] = identity
            roles['basis'] = 'original_sentence_plus_caller_linked_unverified_answer'
            analysis['unresolved'].remove('omitted_participant_identity')
            analysis['limits'].append('participant_answer_not_identity_authentication')
    return {'analysis': analysis, 'explanation': render_analysis(analysis),
            'execution_authorized': False, 'execution_performed': False}
