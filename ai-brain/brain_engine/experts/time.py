"""시간(TIME) 추출 전문가 - 영어 전용.

기존 binding_base.py EnglishBinding 섹션 4 로직을 이관.
"""

from __future__ import annotations

import re

from .base import VariableExpert


class TimeExpert(VariableExpert):
    """영어 시간 추출 전문가.

    전치사(at/on/in/during/before/after/since) 뒤의 표현을 캡처하며,
    전치사/접속사 이후의 비시간 단서를 자른다 (예: 'in Seoul by bus' → 'Seoul'만).
    """

    VARIABLE_TYPE = '시간'

    def extract(self, text: str) -> None:
        patterns = self.patterns
        text_lower = text.lower()
        place_keywords = tuple(patterns.get('place_keywords', []))
        place_exclude_words = tuple(patterns.get('place_exclude_words', []))
        time_keywords = tuple(patterns.get('time_keywords', []))

        en_sentences = self._split_sentences(text)

        # 시간 표현 캡처 시 전치사/접속사 이후의 비시간 단서는 자른다
        en_time_trailing_stop = {
            'by', 'to', 'for', 'and', 'or', 'with', 'from', 'at', 'in', 'on',
            'of', 'a', 'an', 'the',
        }
        en_time_place_hints = set(list(place_keywords) + list(place_exclude_words))

        time_pattern_str = patterns.get('time_pattern', '')
        if time_pattern_str:
            time_pattern = self._compile(time_pattern_str, re.IGNORECASE)
            if time_pattern:
                for i in range(0, len(en_sentences) - 1, 2):
                    sentence = (en_sentences[i] + (en_sentences[i + 1] if i + 1 < len(en_sentences) else '')).strip()
                    if not sentence:
                        continue
                    for m in time_pattern.finditer(sentence):
                        time_val = m.group(2).strip()
                        if not time_val:
                            continue
                        time_words = time_val.split()
                        # 전치사/접속사로 시작하는 뒷부분을 잘라내어 순수 시간 표현만 유지
                        cut = len(time_words)
                        for j in range(1, len(time_words)):
                            if time_words[j].lower() in en_time_trailing_stop:
                                cut = j
                                break
                        time_val = ' '.join(time_words[:cut])
                        if not time_val:
                            continue
                        # 장소 표현이 포함되면 시간에서 제외
                        if any(w.lower() in en_time_place_hints for w in time_val.split()):
                            continue
                        first_word = time_val.split()[0].lower() if time_val.split() else ''
                        if time_val in place_keywords:
                            continue
                        if time_val.lower() in place_exclude_words:
                            continue
                        if first_word in place_exclude_words:
                            continue
                        # Exclude capitalized proper nouns (likely places, not times)
                        if time_val.split()[0][0].isupper() and len(time_val.split()) == 1:
                            continue
                        self._add_unique('시간', time_val)

        for kw in time_keywords:
            if kw in text_lower:
                self._add_unique('시간', kw)
