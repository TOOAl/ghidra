"""장소(PLACE) 추출 전문가 - 영어 전용.

기존 binding_base.py EnglishBinding 섹션 2 로직을 이관.
"""

from __future__ import annotations

import re

from .base import VariableExpert


class PlaceExpert(VariableExpert):
    """영어 장소 추출 전문가.

    전치사 뒤의 명사구 + 장소 키워드 직접 매칭.
    """

    VARIABLE_TYPE = '장소'

    def extract(self, text: str) -> None:
        patterns = self.patterns
        place_keywords = tuple(patterns.get('place_keywords', []))
        time_exclude_words = tuple(patterns.get('time_exclude_words', []))

        place_pattern_str = patterns.get('place_pattern', '')
        if place_pattern_str:
            place_pattern = self._compile(place_pattern_str, re.IGNORECASE)
            if place_pattern:
                for m in place_pattern.finditer(text):
                    place_val = m.group(2).strip() if m.lastindex >= 2 else m.group(1).strip()
                    if self._is_meaningful(place_val):
                        if place_val.lower() in time_exclude_words:
                            continue
                        self._add_unique('장소', place_val)

        for kw in place_keywords:
            if kw in text:
                self._add_unique('장소', kw)
