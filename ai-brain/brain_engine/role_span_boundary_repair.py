"""Guarded one-character Korean person-span boundary repair.

This is an optional postprocessor, not a general Korean morphological analyzer.
It repairs only a first-eojeol, one-codepoint edge fragment when stripping a
known case particle yields a two- or three-codepoint alphabetic stem. All other
inputs are left untouched; no role selection or semantic inference occurs.
"""
import unicodedata

# Korean case particles/postpositions used only as a narrow suffix cue.
# Longer compounds precede their shorter suffixes; candidates are length-checked.
_PARTICLES = tuple(sorted((
    '에게서는', '한테서는', '으로부터', '에게서', '한테서', '에게는', '에게도',
    '에서는', '에서도', '으로는', '한테는', '한테도', '께서는', '께서',
    '이라서', '이라는', '이라도', '이라', '라는', '이란', '라고', '으로',
    '에게', '에서', '에는', '에도', '에만', '로부터', '로는', '로도',
    '한테', '께', '의', '은', '는', '을', '를', '와', '과', '도', '만',
    '부터', '까지', '보다', '처럼', '만큼', '조차', '마저', '로', '이', '가',
), key=len, reverse=True))
_OPEN_PUNCT = frozenset('"\'“”‘’([{<「『')
_CLOSE_PUNCT = frozenset('"\'“”‘’)]}>」』.,!?…·:;')


def repair_one_character_person_fragment(text, span):
    """Return a candidate repaired [start,end], or None if not safely repairable.

    Conditions are intentionally strict: a predicted one-codepoint span must
    be the first or last codepoint of a two/three-codepoint stem at sentence
    start, and a known particle must directly follow that stem in the same
    whitespace-delimited token. This does not verify that the stem is a person
    name or the requested semantic role.
    """
    if not isinstance(text, str) or not isinstance(span, (tuple, list)) or len(span) != 2:
        return None
    a, b = span
    if type(a) is not int or type(b) is not int or b - a != 1 or not 0 <= a < b <= len(text):
        return None
    token_start = a
    while token_start > 0 and not text[token_start - 1].isspace():
        token_start -= 1
    if any(not ch.isspace() and ch not in _OPEN_PUNCT for ch in text[:token_start]):
        return None
    token_end = b
    while token_end < len(text) and not text[token_end].isspace():
        token_end += 1
    core_start, core_end = token_start, token_end
    while core_start < core_end and text[core_start] in _OPEN_PUNCT:
        core_start += 1
    while core_end > core_start and text[core_end - 1] in _CLOSE_PUNCT:
        core_end -= 1
    raw = text[core_start:core_end]
    if not raw or any(unicodedata.category(ch)[0] != 'L' for ch in raw):
        return None

    candidates = set()
    for particle in _PARTICLES:
        if raw.endswith(particle) and len(raw) > len(particle):
            stem = raw[:-len(particle)]
            if 2 <= len(stem) <= 3 and all(unicodedata.category(ch)[0] == 'L' for ch in stem):
                candidates.add((core_start, core_start + len(stem)))
    containing = [candidate for candidate in candidates if candidate[0] <= a < b <= candidate[1]]
    # Reject competing suffix parses even when only one happens to put the
    # fragment at an edge (e.g. 보라라는 could parse as 보라+라는 or 보라라+는).
    if len(containing) != 1:
        return None
    candidate = containing[0]
    is_edge = (a, b) in ((candidate[0], candidate[0] + 1),
                         (candidate[1] - 1, candidate[1]))
    return candidate if is_edge and candidate != (a, b) else None
