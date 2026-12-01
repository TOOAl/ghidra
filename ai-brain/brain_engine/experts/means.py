"""수단(MEANS) 추출 전문가 - 영어 전용.

기존 binding_base.py EnglishBinding 섹션 3, 3b 로직을 이관.
"""

from __future__ import annotations

import re

from .base import VariableExpert


class MeansExpert(VariableExpert):
    """영어 수단 추출 전문가.

    추출 전략:
    3. 전치사(by/with/using/via) 뒤의 명사구
    3b. 동사 기반 표현 (take/took/go/went + 교통수단)
    """

    VARIABLE_TYPE = '수단'

    def extract(self, text: str) -> None:
        patterns = self.patterns
        text_lower = text.lower()
        means_keywords = tuple(patterns.get('means_keywords', []))
        means_stop_words = tuple(patterns.get('means_stop_words', []))

        en_sentences = self._split_sentences(text)

        # ------------------------------------------------------------------
        # 3. 전치사(by/with/using/via) 뒤의 명사구
        # ------------------------------------------------------------------
        means_pattern_str = patterns.get('means_pattern', '')
        if means_pattern_str:
            means_pattern = self._compile(means_pattern_str, re.IGNORECASE)
            if means_pattern:
                for i in range(0, len(en_sentences) - 1, 2):
                    sentence = (en_sentences[i] + (en_sentences[i + 1] if i + 1 < len(en_sentences) else '')).strip()
                    if not sentence:
                        continue
                    for m in means_pattern.finditer(sentence):
                        means_val = (m.group(1) + ' ' + m.group(2)).strip()
                        means_words = means_val.split()
                        clean_words = []
                        for w in means_words:
                            if w.lower() in means_stop_words:
                                break
                            clean_words.append(w)
                        means_val = ' '.join(clean_words)
                        if self._is_meaningful(means_val):
                            self._add_unique('수단', means_val)

        # ------------------------------------------------------------------
        # 3b. 동사 기반 표현 (take/took/go/went + 교통수단)
        # ------------------------------------------------------------------
        en_means_verb_pattern = re.compile(
            r'\b(take|took|go|went|walk|walked|ride|rode|drive|drove|fly|flew)\s+'
            r'(?:a\s+|an\s+|the\s+)?'
            r'(bus|taxi|train|car|plane|walk|foot|bike|bicycle)\b',
            re.IGNORECASE,
        )
        for m in en_means_verb_pattern.finditer(text):
            means_val = m.group(0).strip()
            cleaned = self._clean(means_val)
            if cleaned and cleaned not in self.binding.수단:
                self.binding.수단.append(cleaned)
                self.ctx.add_captured('수단', cleaned)

        # 키워드 직접 매칭 (다단어만)
        for kw in means_keywords:
            if kw in text_lower and len(kw.split()) > 1:
                self._add_unique('수단', kw)
