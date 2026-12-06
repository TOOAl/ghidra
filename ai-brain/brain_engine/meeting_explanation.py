"""User-facing explanation for the limited experimental meeting analyzer.

Deterministic rendering is not general language generation or proof of correct
understanding. Only call render_analysis with this analyzer's internal results.
"""
from .meeting_semantics import analyze_meeting


def render_analysis(analysis):
    if analysis.get('status') != 'candidate_semantic_decomposition':
        return {'text': '현재 실험 기능으로는 이 문장을 해석하지 못했습니다. 문장에 뜻이 없거나 잘못됐다는 뜻은 아닙니다. 어떤 회의를 검토하려는지 설명해 주세요. 예약이나 실행은 하지 않았습니다.',
                'sections': [], 'execution_performed': False}
    facts = analysis['asserted_conditions']
    start = facts['start_minute']
    duration = facts['duration']
    length = f"{duration['minutes']}분" + (' 정도' if duration['precision'] == 'approximate' else '')
    length_with_particle = length + ('로' if duration['precision'] == 'approximate' else '으로')
    understood = [
        f"참석자로 이름이 나온 사람은 ‘{facts['named_participant']}’입니다.",
        f"희망 시작 시각은 {start // 60:02d}:{start % 60:02d}, 회의 길이는 {length_with_particle} 읽었습니다.",
        '회의가 가능한지 묻는 말로 우선 해석했습니다. 대화 맥락에 따른 구체적인 의도는 더 확인해야 합니다.'
    ]
    unresolved = [f"‘{facts['named_participant']}’와 회의하려는 사람이 누구인지는 이 문장만으로 확정할 수 없습니다.",
                  '말하는 사람이나 질문받는 사람이 그 참석자인지도 확정하지 않았습니다.',
                  '참석자가 모두 누구인지, 누구의 일정을 확인해야 하는지, 각자의 실제 일정은 어떤지도 확인하지 않았습니다.']
    questions = [f"{facts['named_participant']}와 회의하려는 사람은 누구인가요? 질문하신 분 본인인가요, 아니면 다른 사람인가요?"]
    # Identity clarification comes before choosing whose calendar/evidence to query.
    deferred_questions = ['참석자가 확인되면, 누구의 일정을 어떤 자료로 확인할 수 있는지 알려주세요.']
    roles = analysis.get('participant_structure') or {}
    clarification = analysis.get('participant_clarification') or {}
    other = roles.get('omitted_participant_identity')
    if other is not None:
        understood.append(f"추가 답변에서는 {facts['named_participant']}와 회의하려는 사람을 ‘{other}’로 제시했습니다.")
        unresolved = ['추가 답변의 이름과 실제 사람이 일치하는지는 검증하지 않았습니다.',
                      '전체 참석자 명단과 누구의 일정을 확인해야 하는지, 실제 가능한 시간은 아직 확인하지 않았습니다.']
        if roles.get('speaker_identity') is not None:
            understood.append('‘저입니다’라는 답변을 제공된 발화자 정보와 연결했습니다. 그 정보의 실제 신원은 검증하지 않았습니다.')
        questions = [f"{facts['named_participant']}와 {other} 외에 회의에 참석하는 사람이 더 있나요?"]
    elif clarification.get('status') == 'speaker_reference_required':
        questions = ['‘저입니다’라고 답하신 분을 어떤 이름으로 구분하면 될까요?']
    elif clarification.get('status') == 'same_name_requires_disambiguation':
        questions = ['원문에 나온 사람과 답변에 나온 사람이 같은 사람인가요, 이름이 같은 다른 사람인가요?']
    elif clarification:
        unresolved.append('참석자를 묻는 질문에 대한 추가 답변은 현재 실험 기능으로 연결하지 못했습니다.')
    if 'date_under_supplied_reference' in facts:
        ref = analysis['date_reference_record']
        understood.append(f"제공된 기준 날짜 {ref['local_date']}와 시간대 {ref['timezone']}를 적용하면, ‘내일’은 {facts['date_under_supplied_reference']}입니다.")
        unresolved.append('제공된 날짜·시간대가 실제 발화 상황에 맞는지는 검증하지 않았습니다.')
    else:
        unresolved.append('‘내일’의 기준 날짜와 시간대가 확인되지 않아 실제 날짜를 정하지 않았습니다.')
        deferred_questions.append('이 문장에서 ‘내일’은 어느 날짜·시간대를 기준으로 하나요?')
    if duration['precision'] == 'approximate':
        unresolved.append('‘정도’가 허용하는 시간 차이는 확인되지 않았습니다.')
        deferred_questions.append(f"회의 길이가 {duration['minutes']}분 안팎이라면 어느 정도 차이까지 괜찮나요?")
    sections = [{'title': '문장에서 읽은 내용', 'items': understood},
                {'title': '아직 확인하지 못한 점', 'items': unresolved},
                {'title': '추가로 필요한 확인', 'items': questions}]
    text = '아래는 제한된 실험 기능의 해석이며, 정확한 이해가 검증된 결과는 아닙니다.\n\n'
    text += '\n\n'.join(section['title'] + '\n' + '\n'.join('- ' + item for item in section['items']) for section in sections)
    text += '\n\n이 설명은 회의가 실제로 가능하다는 판단이나 예약 확정이 아닙니다. 예약이나 실행은 하지 않았습니다.'
    return {'text': text, 'sections': sections, 'deferred_questions': deferred_questions,
            'execution_performed': False}


def explain_meeting(text, *, date_reference=None):
    analysis = analyze_meeting(text, date_reference=date_reference)
    return {'analysis': analysis, 'explanation': render_analysis(analysis)}
