"""행위자(AGENT) 추출 전문가 - 영어 전용.

기존 binding_base.py EnglishBinding 섹션 1, 1b, 1c 로직을 이 모듈로 이관.
"""

from __future__ import annotations

import re
from typing import Optional

from .base import VariableExpert, ExpertContext


class AgentExpert(VariableExpert):
    """영어 행위자 추출 전문가.

    추출 전략:
    1. 문장 시작의 명사구 (명령문 암시적 주어 제외)
    2. 쉼표 뒤의 대문자 명사 (연계 행위자)
    3. 대명사 행위자 (명시적 행위자가 없을 때만)
    4. 에이전트 키워드 직접 매칭
    1b. 다중단어 대문자 행위자 이름 (Ji-soo Park 등)
    1c. 'and X' / ', X' 형태의 연계 행위자
    """

    VARIABLE_TYPE = '행위자'

    def extract(self, text: str) -> None:
        patterns = self.patterns
        text_lower = text.lower()

        # 패턴 로드
        agent_stop_words = set(patterns.get('agent_stop_words', []))
        place_keywords = tuple(patterns.get('place_keywords', []))
        agent_keywords = tuple(patterns.get('agent_keywords', []))
        result_verbs = tuple(patterns.get('result_verbs', []))
        purpose_keywords = tuple(patterns.get('purpose_keywords', []))

        # 사전 계산된 집합 (성능용)
        agent_stop_lower = {w.lower() for w in agent_stop_words}
        place_lower = {p.lower() for p in place_keywords}
        result_verbs_lower = {v.lower() for v in result_verbs}
        purpose_keywords_lower = {v.lower() for v in purpose_keywords}

        # ------------------------------------------------------------------
        # 1. 문장 시작의 명사구
        # ------------------------------------------------------------------
        agent_match = re.match(r'^([A-Z][a-zA-Z]+)', text)
        if agent_match:
            agent_val = agent_match.group(1).strip()
            # 문장 시작 동사(Write/Put/Take/Go 등)는 행위자가 아님
            if agent_val.lower() not in result_verbs and agent_val.lower() not in purpose_keywords:
                if agent_val not in agent_stop_words and self._is_meaningful(agent_val):
                    self._add_unique('행위자', agent_val)

        # ------------------------------------------------------------------
        # 1c 변형. 쉼표 뒤의 대문자 명사 (agent_comma_pattern)
        # ------------------------------------------------------------------
        agent_comma_pattern_str = patterns.get('agent_comma_pattern', '')
        if agent_comma_pattern_str:
            agent_comma_pattern = self._compile(agent_comma_pattern_str)
            if agent_comma_pattern:
                for m in agent_comma_pattern.finditer(text):
                    agent_val = m.group(1).strip()
                    wl = agent_val.lower()
                    if (
                        agent_val not in agent_stop_words
                        and wl not in result_verbs_lower
                        and wl not in purpose_keywords_lower
                        and agent_val
                        and self._is_meaningful(agent_val)
                    ):
                        self._add_unique('행위자', agent_val)

        # ------------------------------------------------------------------
        # 대명사 행위자 (명시적 행위자가 없을 때만)
        # ------------------------------------------------------------------
        if not self.binding.행위자:
            en_pronouns = {'he', 'she', 'they', 'i', 'we', 'you'}
            for pron in en_pronouns:
                if re.search(r'\b' + pron + r'\b', text_lower):
                    cleaned = self._clean(pron.capitalize())
                    if cleaned and cleaned not in self.binding.행위자:
                        self.binding.행위자.append(cleaned)
                        self.ctx.add_captured('행위자', cleaned)
                    break  # 대명사 하나만

        # ------------------------------------------------------------------
        # 에이전트 키워드 직접 매칭
        # ------------------------------------------------------------------
        for kw in agent_keywords:
            if kw in text_lower:
                cleaned = self._clean(kw)
                if cleaned and cleaned not in self.binding.행위자:
                    self.binding.행위자.append(cleaned)
                    self.ctx.add_captured('행위자', cleaned)

        # ------------------------------------------------------------------
        # 1b. 다중단어 대문자 행위자 이름 (Ji-soo Park 등)
        # ------------------------------------------------------------------
        en_multi_agent_pattern = re.compile(
            r'\b([A-Z][a-zA-Z-]+(?:\s+[A-Z][a-zA-Z-]+)+)\b'
        )
        for m in en_multi_agent_pattern.finditer(text):
            agent_val = m.group(1).strip()
            words = agent_val.split()

            # 정규식이 앞의 시간/조건 정어(예: 'Yesterday Ji-soo Park')를 같이 삼키면
            # 첫 단어를 제외한 나머지(실제 이름)도 후보로 시도
            candidates = [agent_val]
            if words and words[0].lower() in agent_stop_lower and len(words) >= 2:
                candidates.append(' '.join(words[1:]))

            for cand in candidates:
                cw = cand.split()
                if (
                    cw[0].lower() not in agent_stop_lower
                    and cand.lower() not in place_lower
                    and not any(w.lower() in result_verbs_lower for w in cw)
                    and not any(w.lower() in purpose_keywords_lower for w in cw)
                    and self._is_meaningful(cand)
                ):
                    self._add_unique('행위자', cand)
                    break

        # ------------------------------------------------------------------
        # 1c. 'and X' / ', X' 형태의 연계 행위자
        # ------------------------------------------------------------------
        en_compound_agent_pattern = re.compile(r'\b(?:and|,)\s+([A-Z][a-zA-Z-]+)\b')
        for m in en_compound_agent_pattern.finditer(text):
            agent_val = m.group(1).strip()
            wl = agent_val.lower()
            if (
                wl not in agent_stop_lower
                and wl not in place_lower
                and wl not in result_verbs_lower
                and wl not in purpose_keywords_lower
                and self._is_meaningful(agent_val)
            ):
                self._add_unique('행위자', agent_val)
