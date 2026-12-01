"""결과(RESULT) 추출 전문가 - 영어 전용.

기존 binding_base.py EnglishBinding 섹션 6 로직을 이관.

핵심 설계:
- result_verbs 리스트에만 의존하지 않고, 모든 동사 후보를 결과로 캡처
- 조동사/부정사가 앞에 붙은 경우도 캡처 (cannot go, plans to have a meeting 등)
- 결과-목적 상호 배타성: 이미 목적에 캡처된 동사 lemma는 결과에서 제외
"""

from __future__ import annotations

import re

from .base import VariableExpert


def _en_stem_verb_6(w: str) -> str:
    """동사 어간을 간단히 추출 (섹션 6 전용 유틸리티)."""
    wl = w.lower()
    _irregular = {
        'had': 'have', 'went': 'go', 'wrote': 'write', 'took': 'take',
        'came': 'come', 'did': 'do', 'made': 'make', 'said': 'say',
        'told': 'tell', 'found': 'find', 'knew': 'know', 'thought': 'think',
        'seen': 'see', 'got': 'get', 'gave': 'give', 'fell': 'fall',
        'ran': 'run', 'swam': 'swim', 'drove': 'drive', 'rode': 'ride',
        'spoke': 'speak', 'broke': 'break', 'chose': 'choose', 'threw': 'throw',
        'grew': 'grow', 'stood': 'stand', 'understood': 'understand',
    }
    if wl in _irregular:
        return _irregular[wl]
    if wl.endswith('ied') and len(wl) > 4:
        return wl[:-3] + 'y'
    if wl.endswith('ed') and len(wl) > 4:
        return wl[:-2]
    if wl.endswith('ing') and len(wl) > 5:
        return wl[:-3]
    if wl.endswith('s') and len(wl) > 3 and not wl.endswith('ss'):
        return wl[:-1]
    return wl


class ResultExpert(VariableExpert):
    """영어 결과 추출 전문가."""

    VARIABLE_TYPE = '결과'

    def extract(self, text: str) -> None:
        patterns = self.patterns
        text_lower = text.lower()
        place_keywords = tuple(patterns.get('place_keywords', []))
        means_keywords = tuple(patterns.get('means_keywords', []))
        place_exclude_words = tuple(patterns.get('place_exclude_words', []))
        means_stop_words = tuple(patterns.get('means_stop_words', []))
        result_verbs = tuple(patterns.get('result_verbs', []))
        purpose_keywords = tuple(patterns.get('purpose_keywords', []))

        en_sentences = self._split_sentences(text)

        # 이미 목적에 캡처된 동사 lemma (상호 배타성)
        captured_purpose_lemmas = set()
        for pv in self.binding.목적:
            first_word = pv.split()[0].lower() if pv.split() else ''
            if first_word:
                captured_purpose_lemmas.add(_en_stem_verb_6(first_word))

        # 결과 후보: result_verbs만 사용 (purpose_keywords는 목적 전용)
        en_result_candidates = set(result_verbs)
        # 결과로 절대 포착하면 안 되는 동사
        en_result_never = {'went', 'read', 'work', 'hurry'}
        en_result_candidates -= en_result_never

        en_result_stop = {
            'and', 'but', 'or', 'then', 'so', 'to', 'for', 'at', 'in', 'on',
            'by', 'from', 'with', 'of', 'into', 'onto', 'a', 'an', 'the',
        }
        en_result_start_preps = {
            'to', 'for', 'by', 'in', 'on', 'at', 'from', 'with', 'of',
            'into', 'onto',
        }
        en_result_place_means_hints = set(
            list(place_keywords) + list(means_keywords)
            + list(place_exclude_words) + list(means_stop_words)
        )

        for i in range(0, len(en_sentences) - 1, 2):
            sentence = (en_sentences[i] + (en_sentences[i + 1] if i + 1 < len(en_sentences) else '')).strip()
            if not sentence:
                continue
            sentence_lower = sentence.lower()
            words = sentence.split()

            # 모든 결과 후보 동사 찾기
            result_positions = []
            for rv in en_result_candidates:
                for m in re.finditer(r'\b' + re.escape(rv) + r'\b', sentence_lower):
                    result_positions.append((m.start(), rv))
            result_positions.sort()

            for pos, rv in result_positions:
                # 이미 목적에 캡처된 동사 lemma는 결과에서 제외 (상호 배타성)
                if _en_stem_verb_6(rv) in captured_purpose_lemmas:
                    continue

                word_start = sentence_lower[:pos].count(' ')

                # 조동사/부정사 확인 (결과 동사 앞에): cannot go, plans to have a meeting 등
                aux_start = word_start
                for back in range(1, 4):
                    if word_start - back >= 0:
                        aux_phrase = ' '.join(words[word_start - back:word_start]).lower()
                        if any(
                            aux_phrase.endswith(aux)
                            for aux in [
                                'can', 'cannot', 'could', 'will', 'would', 'should', 'may', 'might', 'must',
                                'plans to', 'plan to', 'planning to', 'going to', 'want to', 'needs to',
                                'tries to', 'decides to', 'hopes to', 'intends to', 'refuses to',
                            ]
                        ):
                            aux_start = word_start - back
                            break

                clean_words = []
                for j in range(aux_start, min(aux_start + 8, len(words))):
                    wj = words[j].strip('.,!?')
                    wjl = wj.lower()
                    if j > aux_start and wjl in en_result_stop:
                        break
                    clean_words.append(wj)

                result_val = ' '.join(clean_words)
                if not self._is_meaningful(result_val, min_len=3):
                    continue
                cleaned = self._clean(result_val)
                if not cleaned:
                    continue
                # 캡처된 결과가 전치사로 시작하면 장소/수단 표현이므로 제외
                if cleaned.split()[0].lower() in en_result_start_preps:
                    continue
                # 캡처된 결과가 장소/수단 키워드만 포함하면 제외
                if cleaned.lower() in en_result_place_means_hints:
                    continue
                # 이미 목적에 캡처된 값은 결과에서 제외 (상호 배타성)
                first_word_cleaned = cleaned.split()[0].lower() if cleaned.split() else ''
                if first_word_cleaned and _en_stem_verb_6(first_word_cleaned) in captured_purpose_lemmas:
                    continue
                if cleaned not in self.binding.결과:
                    self.binding.결과.append(cleaned)
                    self.ctx.add_captured('결과', cleaned)
