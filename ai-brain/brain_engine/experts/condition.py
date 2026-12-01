"""조건(CONDITION) 추출 전문가 - 영어 전용.

기존 binding_base.py EnglishBinding 섹션 5 로직을 이관.
"""

from __future__ import annotations

import re

from .base import VariableExpert


class ConditionExpert(VariableExpert):
    """영어 조건 추출 전문가.

    if/when/unless 뒤의 절을 캡처.
    원본 로직: 패턴 매칭만 사용 (키워드 직접 매칭 없음).
    """

    VARIABLE_TYPE = '조건'

    def extract(self, text: str) -> None:
        patterns = self.patterns

        en_sentences = self._split_sentences(text)

        condition_pattern_str = patterns.get('condition_pattern', '')
        if condition_pattern_str:
            condition_pattern = self._compile(condition_pattern_str, re.IGNORECASE)
            if condition_pattern:
                for i in range(0, len(en_sentences) - 1, 2):
                    sentence = (en_sentences[i] + (en_sentences[i + 1] if i + 1 < len(en_sentences) else '')).strip()
                    if not sentence:
                        continue
                    for m in condition_pattern.finditer(sentence):
                        condition_val = m.group(2).strip()
                        # 원본과 동일하게 정제 전 의미성 검사 (min_len=3)
                        if not self._is_meaningful(condition_val, min_len=3):
                            continue
                        cleaned = self._clean(condition_val)
                        if cleaned and cleaned not in self.binding.조건:
                            self.binding.조건.append(cleaned)
                            self.ctx.add_captured('조건', cleaned)
