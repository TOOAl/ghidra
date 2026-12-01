"""목적(PURPOSE) 추출 전문가 - 영어 전용.

기존 binding_base.py EnglishBinding 섹션 7, 7b 로직을 이관.

핵심 설계:
- to/in order to/for 뒤의 동사구 캡처
- 명시적 마커 없는 목적 동사구 (연속 목적, 문장 끝 동사, 명령문, 첫 동사)
- 결과-목적 상호 배타성: 이미 결과에 캡처된 값은 목적에서 제외
"""

from __future__ import annotations

import re

from .base import VariableExpert


def _en_stem_verb(w: str) -> str:
    """동사 어간을 간단히 추출 (ed, ing, s 제거, 불규칙 동사 처리)."""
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


class PurposeExpert(VariableExpert):
    """영어 목적 추출 전문가."""

    VARIABLE_TYPE = '목적'

    def extract(self, text: str) -> None:
        patterns = self.patterns
        text_lower = text.lower()
        place_keywords = tuple(patterns.get('place_keywords', []))
        time_keywords = tuple(patterns.get('time_keywords', []))
        place_exclude_words = tuple(patterns.get('place_exclude_words', []))
        time_exclude_words = tuple(patterns.get('time_exclude_words', []))
        result_verbs = tuple(patterns.get('result_verbs', []))
        purpose_keywords = tuple(patterns.get('purpose_keywords', []))
        purpose_stop_words = tuple(patterns.get('purpose_stop_words', []))

        en_sentences = self._split_sentences(text)

        en_conjunctions = {'and', 'but', 'or', 'then', 'so'}
        en_skip_words = {
            'a', 'an', 'the', 'it', 'this', 'that', 'and', 'but', 'or', 'so', 'then',
            'is', 'are', 'was', 'were', 'has', 'have', 'had', 'do', 'does', 'did',
            'will', 'would', 'could', 'should', 'may', 'might', 'can', 'be', 'been',
            'being', 'not', 'no', 'yes', 'at', 'in', 'on', 'by', 'from', 'with',
            'to', 'for', 'of', 'into', 'onto',
        }
        en_place_time_hints = set(
            list(place_keywords) + list(time_keywords)
            + list(place_exclude_words) + list(time_exclude_words)
        )

        def _en_is_verb_like(w: str) -> bool:
            wl = w.lower()
            if len(wl) < 3:
                return False
            if wl in purpose_keywords or wl in result_verbs:
                return True
            stem = _en_stem_verb(wl)
            if stem in purpose_keywords or stem in result_verbs:
                return True
            if wl in en_skip_words:
                return False
            return False

        def _en_capture_phrase(words_list: list[str], start: int) -> str:
            clean_words = []
            for j in range(start, min(start + 4, len(words_list))):
                wj = words_list[j].strip('.,!?')
                wjl = wj.lower()
                if j > start and wjl in en_skip_words:
                    break
                clean_words.append(wj)
            return ' '.join(clean_words)

        # ------------------------------------------------------------------
        # 7. to/in order to/for 뒤의 동사구
        # ------------------------------------------------------------------
        purpose_pattern_str = patterns.get('purpose_pattern', '')
        if purpose_pattern_str:
            purpose_pattern = self._compile(purpose_pattern_str, re.IGNORECASE)
            if purpose_pattern:
                for i in range(0, len(en_sentences) - 1, 2):
                    sentence = (en_sentences[i] + (en_sentences[i + 1] if i + 1 < len(en_sentences) else '')).strip()
                    if not sentence:
                        continue
                    for m in purpose_pattern.finditer(sentence):
                        purpose_val = (
                            m.group(2).strip() if m.lastindex >= 2 else m.group(0).strip()
                        )
                        purpose_words = purpose_val.split()
                        clean_words = []
                        for w in purpose_words:
                            if w.lower() in purpose_stop_words:
                                continue
                            clean_words.append(w)
                        purpose_val = ' '.join(clean_words)
                        # trailing 전치사·관사 제거
                        trailing_stops = {'at', 'the', 'of', 'in', 'on', 'for', 'with', 'by', 'a', 'an'}
                        pv_words = purpose_val.split()
                        while pv_words and pv_words[-1].lower() in trailing_stops:
                            pv_words.pop()
                        purpose_val = ' '.join(pv_words)
                        if purpose_val:
                            first_word = purpose_val.split()[0].lower()
                            # 전치사로 시작하는 구는 장소/수단 표현이므로 목적에서 제외
                            if first_word in {'by', 'from', 'with', 'of', 'into', 'onto', 'in', 'on', 'at', 'for'}:
                                continue
                            fw = first_word
                            if fw.endswith('ed') and len(fw) > 4:
                                fw = fw[:-2]
                            elif fw.endswith('ing') and len(fw) > 5:
                                fw = fw[:-3]
                            elif fw.endswith('s') and len(fw) > 3 and not fw.endswith('ss'):
                                fw = fw[:-1]
                            if (
                                first_word not in purpose_keywords
                                and fw not in purpose_keywords
                                and first_word not in result_verbs
                                and fw not in result_verbs
                            ):
                                continue
                        if self._is_meaningful(purpose_val, min_len=2):
                            cleaned = self._clean(purpose_val)
                            if cleaned and cleaned not in self.binding.목적:
                                self.binding.목적.append(cleaned)
                                self.ctx.add_captured('목적', cleaned)

        # ------------------------------------------------------------------
        # 7b. 명시적 마커 없는 목적 동사구 (대상 제한 스캔)
        # ------------------------------------------------------------------
        for i in range(0, len(en_sentences) - 1, 2):
            sentence = (en_sentences[i] + (en_sentences[i + 1] if i + 1 < len(en_sentences) else '')).strip()
            if not sentence:
                continue
            words = sentence.split()
            n = len(words)
            if n == 0:
                continue

            sentence_purposes_before = len(self.binding.목적)

            # A) 'and'/'but'/'or' 뒤의 동사 (연속 목적 표현)
            if len(self.binding.목적) == sentence_purposes_before:
                for idx in range(n - 1):
                    w = words[idx].strip('.,!?').lower()
                    if w in en_conjunctions and idx + 1 < n:
                        nw = words[idx + 1].strip('.,!?')
                        nwl = nw.lower()
                        if _en_is_verb_like(nw) and nwl not in en_place_time_hints:
                            phrase = words[idx + 1].strip('.,!?')
                            cleaned = self._clean(phrase)
                            first_word = cleaned.split()[0].lower() if cleaned else ''
                            if (
                                cleaned and len(cleaned) >= 2
                                and cleaned not in self.binding.목적
                                and first_word not in en_place_time_hints
                            ):
                                self.binding.목적.append(cleaned)
                                self.ctx.add_captured('목적', cleaned)
                                break

            # B) 문장 끝의 동사 (마지막 3단어 중)
            if len(self.binding.목적) == sentence_purposes_before:
                for idx in range(max(0, n - 3), n):
                    w = words[idx].strip('.,!?')
                    wl = w.lower()
                    stem = _en_stem_verb(wl)
                    if wl in purpose_keywords or stem in purpose_keywords:
                        if idx > 0:
                            prev = words[idx - 1].strip('.,!?').lower()
                            if prev in {'to', 'in', 'at', 'on', 'for', 'from', 'by', 'with', 'of', 'into'}:
                                continue
                        phrase = words[idx].strip('.,!?')
                        cleaned = self._clean(phrase)
                        if (
                            cleaned and len(cleaned) >= 2
                            and cleaned not in self.binding.목적
                            and cleaned not in en_place_time_hints
                        ):
                            self.binding.목적.append(cleaned)
                            self.ctx.add_captured('목적', cleaned)

            # C) 문장 시작의 동사 (명령문)
            if len(self.binding.목적) == sentence_purposes_before:
                w = words[0].strip('.,!?')
                wl = w.lower()
                stem = _en_stem_verb(wl)
                if (
                    (wl in purpose_keywords or stem in purpose_keywords)
                    and wl not in en_place_time_hints
                ):
                    phrase = words[0].strip('.,!?')
                    cleaned = self._clean(phrase)
                    if (
                        cleaned and len(cleaned) >= 2
                        and cleaned not in self.binding.목적
                        and cleaned not in en_place_time_hints
                    ):
                        self.binding.목적.append(cleaned)
                        self.ctx.add_captured('목적', cleaned)

            # D) 첫 동사 (패턴/위 규칙으로 목적 없으면, 목적 동사만)
            if len(self.binding.목적) == sentence_purposes_before:
                for idx in range(n):
                    w = words[idx].strip('.,!?')
                    wl = w.lower()
                    stem = _en_stem_verb(wl)
                    if wl in purpose_keywords or stem in purpose_keywords:
                        if idx > 0:
                            prev = words[idx - 1].strip('.,!?').lower()
                            if prev in en_skip_words and prev not in {'a', 'an', 'the', 'and', 'but', 'or'}:
                                continue
                        phrase = w
                        cleaned = self._clean(phrase)
                        if (
                            cleaned and len(cleaned) >= 2
                            and cleaned not in self.binding.목적
                            and cleaned not in en_place_time_hints
                        ):
                            self.binding.목적.append(cleaned)
                            self.ctx.add_captured('목적', cleaned)
                            break
