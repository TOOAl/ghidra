"""Do not present an experimental span as a person without local type evidence.

This is a conservative *presentation* gate, not a general entity recognizer.
The tiny appositional pattern is evidence of what a sentence CALLS someone,
not proof of real-world identity, correct helper role or truth.
"""
import re
from .help_role_output_guard import guard_person_name_span

_PERSON_CUE = re.compile(r'(?:이라는|라는) (?:사람|인물)(?:이|은|가|는) ')
_NAME = re.compile(r'[가-힣]{2,5}\Z')


def gate_person_answer(text, prediction):
    if not isinstance(text, str) or not isinstance(prediction, dict):
        raise ValueError('text and prediction required')
    span = prediction.get('span')
    if (not isinstance(span, (tuple, list)) or len(span) != 2 or
            any(type(i) is not int for i in span) or not 0 <= span[0] < span[1] <= len(text)):
        return {'status': 'withhold', 'reason': 'invalid_or_missing_span', 'person_verified': False}
    a, b = span
    word = text[a:b]
    if not _NAME.fullmatch(word) or (a and '가' <= text[a-1] <= '힣'):
        return {'status': 'withhold', 'reason': 'unsafe_name_boundary', 'person_verified': False}
    # A bounded, overt apposition: '이름이라는 사람이 ...'. No lexicon-based
    # permanent decision about a string; the same word can be used differently.
    cue = _PERSON_CUE.match(text, b)
    if cue and text[cue.end():].strip() and not any(x in text for x in ('아니다', '아니었다', '라고 했다')):
        return {'status': 'context_says_person', 'span': [a, b], 'quote': word,
                'evidence': text[b:cue.end()].strip(), 'person_verified': False,
                'semantic_role_verified': False, 'world_identity_verified': False}
    shape = guard_person_name_span(text, prediction)
    return {'status': 'withhold', 'reason': 'no_supported_person_context',
            'shape_status': shape['status'], 'person_verified': False}
