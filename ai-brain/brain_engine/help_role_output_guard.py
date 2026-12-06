"""Conservative presentation guard for experimental V5 role spans.

Rejects structurally impossible person-name spans, not semantic-role mistakes.
No model updates, post-hoc role replacement, or performance calibration.
"""
import re

_NAME = re.compile(r'[가-힣]{2,5}\Z')
# Structural suffix cues only. These do not prove personhood or semantic role.
_CASE_SUFFIXES = frozenset(('이', '가', '은', '는', '을', '를', '에', '에게', '께',
                             '한테', '의', '도', '만', '와', '과', '에서', '에게서'))
_END_PUNCTUATION = '.,!?;:…)]}”’'


def guard_person_name_span(text, prediction):
    """Return a report; rejected outputs must not be presented as a person name.

    A passing output is still *not* certified as a person or the correct role.
    Null and unsupported outputs remain null. A prior 1-character repair must
    never be applied automatically to a rejected span.
    """
    span = prediction.get('span') if isinstance(prediction, dict) else None
    if span is None:
        return {'span': None, 'status': 'model_null_or_missing', 'semantic_validated': False}
    if (not isinstance(text, str) or not isinstance(span, (list, tuple)) or len(span) != 2
            or any(type(i) is not int for i in span) or not 0 <= span[0] < span[1] <= len(text)):
        return {'span': None, 'status': 'invalid_span', 'semantic_validated': False}
    quote = text[span[0]:span[1]]
    if not _NAME.fullmatch(quote):
        return {'span': None, 'status': 'unsupported_name_shape', 'semantic_validated': False}
    start, end = span
    # A name cannot start inside a Hangul run. Nor may it end before arbitrary
    # Hangul text: allow only a whole eojeol or a fixed case/postposition tail.
    if start > 0 and '가' <= text[start - 1] <= '힣':
        return {'span': None, 'status': 'partial_word', 'semantic_validated': False}
    token_end = end
    while token_end < len(text) and '가' <= text[token_end] <= '힣':
        token_end += 1
    suffix = text[end:token_end]
    if suffix and suffix not in _CASE_SUFFIXES:
        return {'span': None, 'status': 'partial_word', 'semantic_validated': False}
    if token_end < len(text) and not (text[token_end].isspace() or text[token_end] in _END_PUNCTUATION):
        return {'span': None, 'status': 'partial_word', 'semantic_validated': False}
    # No claim about name identity, personhood, or requested semantic role.
    return {'span': list(span), 'status': 'shape_only_accepted', 'semantic_validated': False}
