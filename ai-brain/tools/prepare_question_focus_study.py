#!/usr/bin/env python3
"""Build assistant-authored, source-traceable focus annotations, NOT model output.

One supplied passage; four questions are not four independent passages.
Selection is manual metadata, not an automatic relevance or truth checker.
"""
import hashlib
import json
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]


def span(text, begin, end, start=0):
    a = text.index(begin, start)
    b = text.index(end, a) + len(end)
    return {'start_character': a, 'end_character_exclusive': b, 'quote': text[a:b]}


def build(root=ROOT):
    source = root / 'state/external_exams/2026/2026-csat-english-q.pdf.pdf.plain.txt'
    text = source.read_text()
    # Explicitly select the first (odd-form) letter, not its later even-form copy.
    passage = span(text, 'Dear students,', 'Best regards,\nAmanda Clark')
    first = passage['start_character']
    anchors = {
        'speaker': ('I am Amanda Clark,', 'writing to you about our school clubs.'),
        'background': ('Over the last few', 'the number of clubs for extracurricular activities.'),
        'opportunity': ('This \nprovides students', 'clubs.'),
        'examples': ('Students can make any type', 'such as hip-hop, K-pop dancing, or coding.'),
        'request': ('Therefore, I am encouraging', 'new club that you would like to create.'),
        'procedure': ('Please turn this in', 'to my office by the end of this week.')}
    spans = {key: span(text, begin, end, first) for key, (begin, end) in anchors.items()}
    questions = [
        {'id': 'purpose', 'origin': 'provided_exam_question_18', 'question': '이 글의 주된 목적은?',
         'candidate_answer': '학생들에게 새 동아리 개설 제안서 제출을 독려하는 것.',
         'focus': ['request'], 'supporting_context': ['background', 'opportunity', 'procedure', 'speaker'],
         'lower_priority_for_this_question': ['examples'],
         'preserve': ['요청 대상은 제안서 제출이며 개설 승인 통지가 아니다.'],
         'evidence_status': 'supported_in_passage'},
        {'id': 'action', 'origin': 'assistant_authored_diagnostic_not_exam_item',
         'question': '학생이 해야 할 제출 행동과 그 조건은?',
         'candidate_answer': '만들고 싶은 새 동아리의 제안서를 이번 주가 끝날 때까지 글쓴이의 사무실에 제출하도록 요청받았다.',
         'focus': ['request', 'procedure'], 'supporting_context': ['speaker'],
         'lower_priority_for_this_question': ['examples', 'background'],
         'preserve': ['this는 문맥상 제안서를 가리킨다.', 'my office를 글쓴이의 사무실로 연결한다.',
                      '이번 주 말을 임의의 날짜·금요일·시각으로 바꾸지 않는다.'],
         'evidence_status': 'supported_in_passage'},
        {'id': 'reason', 'origin': 'assistant_authored_diagnostic_not_exam_item',
         'question': '학교가 동아리 수를 확대하기로 한 배경은?',
         'candidate_answer': '지난 몇 학기 동안 더 다양한 동아리를 원하는 요청이 있었기 때문이다.',
         'focus': ['background'], 'supporting_context': ['opportunity'],
         'lower_priority_for_this_question': ['examples', 'procedure'],
         'preserve': ['배경을 묻는 질문에서는 배경 문장이 핵심으로 바뀐다.', '여기서 제시된 이유를 모든 현실 원인의 완전한 목록으로 일반화하지 않는다.'],
         'evidence_status': 'supported_in_passage'},
        {'id': 'approval', 'origin': 'assistant_authored_diagnostic_not_exam_item',
         'question': '어떤 특정 제안서의 개설 승인이 이미 확정되었다고 알 수 있는가?',
         'candidate_answer': '이 글만으로는 특정 제안서의 개설 승인 확정을 알 수 없다.',
         'focus': ['opportunity', 'request'], 'supporting_context': ['background'],
         'lower_priority_for_this_question': ['examples', 'procedure'],
         'preserve': ['제출 독려와 특정 제안 승인 확정은 다르다.', '승인 확정 근거가 없다는 것을 현실에서 모두 미승인·거절되었다는 주장으로 바꾸지 않는다.'],
         'evidence_status': 'insufficient_for_specific_approval'}]
    explanation = root / 'state/external_exams/2026/supplement/2026학년도 수능_영어 정답,해설.txt'
    solution = explanation.read_text()
    solspan = span(solution, '18. [출제 의도] 목적 파악', '[Words and Phrases]', solution.index('18. [출제 의도] 목적 파악'))
    result = {'status': 'assistant_annotation_pending_semantic_review', 'purpose': 'study_only',
              'model_inference': False, 'weight_updates': 0, 'independent_evaluation': False,
              'source': {'path': str(source.relative_to(root)), 'sha256': hashlib.sha256(source.read_bytes()).hexdigest(),
                         'passage': passage, 'spans': spans},
              'explanation': {'path': str(explanation.relative_to(root)),
                              'sha256': hashlib.sha256(explanation.read_bytes()).hexdigest(), 'span': solspan,
                              'scope': 'provided answer supports purpose item only; diagnostic answers authored separately'},
              'questions': questions,
              'limits': ['one inspected passage, not four independent items',
                         'manual focus selection, not learned understanding',
                         'training-use rights unresolved, no weight training',
                         'lower priority is question-specific, never global permission to delete source',
                         'approval uncertainty depends on whole passage inspection, not proof from selected snippets alone']}
    return result


def main():
    path = ROOT / 'state/language_understanding/question_focus_study01.json'
    if path.exists():
        raise FileExistsError(path)
    result = build()
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(result, ensure_ascii=False, indent=2) + '\n')
    print('Prepared one passage, one exam question and three assistant diagnostic questions; no training.')


if __name__ == '__main__':
    main()
