#!/usr/bin/env python3
"""
인과 관계 추출 모듈 (Causal Extractor).

텍스트에서 인과 관계(A→B)를 자동으로 추출한다.
순수 Python 구현, 외부 라이브러리 미사용, CPU 전용.

추출 방식:
1. 명시적 인과 표지어 기반 패턴 매칭 (높은 신뢰도)
2. 암시적 인과 표지어 기반 추론 (낮은 신뢰도)
3. 문장 간 시간적 순서 기반 암시적 인과 (낮은 신뢰도)
4. 발견된 이진 인과 관계 연쇄로 다홉 인과 체인 후보 생성

지원 언어: ko, en, zh, ja, ru

설계 원리:
- 언어별 인과 표지어 사전 기반 규칙 적용
- 긴 표지어를 먼저 매칭하여 부분 문자열 매칭 오류 방지
- 연쇄된 인과 관계로 다홉 경로(A→B→C→D) 구성 가능
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Optional


class CausalExtractor:
    """
    텍스트에서 인과 관계를 추출하는 클래스.

    언어별 인과 표지어 사전을 기반으로 명시적/암시적 인과 관계를
    탐지하고, 발견된 관계를 연쇄하여 다홉 인과 체인을 구성한다.
    """

    # 언어별 명시적 인과 표지어 (원인→결과 또는 결과←원인 방향, 신뢰도)
    # 긴 표지어를 먼저 매칭하기 위해 정렬하여 사용
    CAUSAL_MARKERS: dict[str, list[tuple[str, str, float]]] = {
        'ko': [
            ('그러므로', '원인→결과', 0.90),
            ('따라서', '원인→결과', 0.90),
            ('결과로', '원인→결과', 0.90),
            ('때문에', '원인→결과', 0.85),
            ('므로', '원인→결과', 0.85),
            ('니라', '원인→결과', 0.85),
            ('으로서', '원인→결과', 0.80),
            ('해서', '원인→결과', 0.80),
        ],
        'en': [
            ('therefore', '원인→결과', 0.90),
            ('consequently', '원인→결과', 0.90),
            ('hence', '원인→결과', 0.90),
            ('because', '원인→결과', 0.85),
            ('since', '원인→결과', 0.85),
            ('thus', '원인→결과', 0.90),
            ('so', '원인→결과', 0.80),
            ('as', '원인→결과', 0.75),
        ],
        'zh': [
            ('因此', '원인→결과', 0.90),
            ('导致', '원인→결과', 0.90),
            ('因为', '원인→결과', 0.85),
            ('由于', '원인→결과', 0.85),
            ('所以', '결과←원인', 0.90),
        ],
        'ja': [
            ('従って', '원인→결과', 0.90),
            ('だから', '원인→결과', 0.85),
            ('それで', '원인→결과', 0.80),
            ('ため', '원인→결과', 0.85),
            ('よって', '원인→결과', 0.85),
        ],
        'ru': [
            ('следовательно', '원인→결과', 0.90),
            ('поэтому', '원인→결과', 0.90),
            ('отсюда', '원인→결과', 0.90),
            ('потому что', '원인→결과', 0.85),
            ('так как', '원인→결과', 0.85),
        ],
    }

    # 언어별 암시적 인과 표지어 (시간적 순서, 조건, 가능성, 목적 등)
    IMPLICIT_CAUSAL_MARKERS: dict[str, list[tuple[str, str, float]]] = {
        'ko': [
            ('결과적으로', '결과 암시', 0.70),
            ('결국', '결과 암시', 0.65),
            ('그 후', '시간적 순서', 0.65),
            ('다음에', '시간적 순서', 0.65),
            ('그러고 나서', '시간적 순서', 0.65),
            ('인해', '원인 암시', 0.70),
            ('통해', '수단/원인 암시', 0.65),
            ('덕분에', '긍정적 원인', 0.70),
            ('탓에', '부정적 원인', 0.70),
        ],
        'en': [
            ('as a result', '결과 암시', 0.70),
            ('eventually', '결과 암시', 0.65),
            ('then', '시간적 순서', 0.65),
            ('after', '시간적 순서', 0.65),
            ('subsequently', '시간적 순서', 0.65),
            ('due to', '원인 암시', 0.70),
            ('thanks to', '긍정적 원인', 0.70),
            ('owing to', '원인 암시', 0.70),
            ('enables', '가능성', 0.65),
            ('allows', '가능성', 0.65),
        ],
        'zh': [
            ('结果', '결과 암시', 0.70),
            ('最终', '결과 암시', 0.65),
            ('然后', '시간적 순서', 0.65),
            ('接着', '시간적 순서', 0.65),
            ('由于', '원인 암시', 0.70),
            ('因为', '원인 암시', 0.70),
            ('使得', '가능성', 0.65),
            ('导致', '결과', 0.75),
        ],
        'ja': [
            ('結果', '결과 암시', 0.70),
            ('ついに', '결과 암시', 0.65),
            ('その後', '시간적 순서', 0.65),
            ('次に', '시간적 순서', 0.65),
            ('ため', '원인', 0.70),
            ('ので', '원인', 0.70),
            ('できるように', '가능성', 0.65),
        ],
        'ru': [
            ('в итоге', '결과 암시', 0.70),
            ('в конечном счете', '결과 암시', 0.65),
            ('потом', '시간적 순서', 0.65),
            ('затем', '시간적 순서', 0.65),
            ('из-за', '원인 암시', 0.70),
            ('благодаря', '긍정적 원인', 0.70),
            ('позволяет', '가능성', 0.65),
        ],
    }

    def __init__(self) -> None:
        self._marker_cache: dict[str, list[tuple[str, str, float]]] = {}

    def _get_sorted_markers(
        self,
        lang: str,
        marker_dict: dict[str, list[tuple[str, str, float]]],
    ) -> list[tuple[str, str, float]]:
        """언어별 표지어를 길이 내림차순으로 정렬하여 반환 (캐시 적용)."""
        if lang in self._marker_cache:
            return self._marker_cache[lang]
        markers = sorted(
            marker_dict.get(lang, marker_dict.get('ko', [])),
            key=lambda m: len(m[0]),
            reverse=True,
        )
        self._marker_cache[lang] = markers
        return markers

    def _split_sentences(self, text: str, lang: str) -> list[str]:
        """언어에 적합한 문장 분리를 수행한다 (순수 Python)."""
        if lang == 'ja':
            ends = r'[。！？]'
        elif lang == 'zh':
            ends = r'[。！？]'
        elif lang == 'ru':
            ends = r'[.!?]'
        else:  # ko, en 등
            ends = r'[.!?]'

        parts = re.split(f'({ends})', text)
        sentences: list[str] = []
        for i in range(0, len(parts) - 1, 2):
            sentence = (parts[i] + parts[i + 1]).strip()
            if sentence:
                sentences.append(sentence)
        if parts and parts[-1].strip():
            tail = parts[-1].strip()
            if tail:
                sentences.append(tail)
        return sentences

    def _extract_from_marker(
        self,
        sentence: str,
        search_sentence: str,
        marker: str,
        direction: str,
        conf: float,
        use_ci: bool,
        lang_code: str,
    ) -> Optional[tuple[str, str, float]]:
        """표지어로 인과 관계를 추출한다."""
        search_marker = marker.lower() if use_ci else marker
        idx = search_sentence.find(search_marker)
        if idx == -1:
            return None

        # 영어 단어 경계 검사
        if lang_code == 'en':
            before_ok = idx == 0 or not search_sentence[idx - 1].isalnum()
            after_ok = (
                idx + len(search_marker) >= len(search_sentence)
                or not search_sentence[idx + len(search_marker)].isalnum()
            )
            if not (before_ok and after_ok):
                return None

        if direction == '원인→결과':
            cause = sentence[:idx].strip()
            effect = sentence[idx + len(marker):].strip()
        else:  # 결과←원인
            effect = sentence[:idx].strip()
            cause = sentence[idx + len(marker):].strip()

        return (cause, effect, conf)

    def _meaningful_words(self, sent: str, lang: str) -> list[str]:
        """문장에서 의미 있는 단어를 추출한다 (불용어 제외, 길이 >= 2)."""
        clean = sent.rstrip('.,!?。，？！：；.。，')
        if lang in ('zh', 'ja'):
            chars = [c for c in clean if c.strip()]
            words = []
            i = 0
            while i < len(chars) - 1:
                bigram = chars[i] + chars[i + 1]
                words.append(bigram)
                i += 1
            return [w for w in words if len(w) >= 2]
        else:
            words = [w for w in clean.split() if len(w) >= 2]
            return words

    def extract(self, text: str, lang: str) -> list[tuple[str, str, float]]:
        """
        텍스트에서 인과 관계를 추출한다.

        Args:
            text: 분석할 텍스트
            lang: 언어 코드 ('ko', 'en', 'zh', 'ja', 'ru')

        Returns:
            list[tuple[str, str, float]]: (원인, 결과, 신뢰도) 튜플 리스트
        """
        relations: list[tuple[str, str, float]] = []
        use_case_insensitive = lang in ('en', 'ru')

        explicit_markers = self._get_sorted_markers(lang, self.CAUSAL_MARKERS)
        implicit_markers = self._get_sorted_markers(lang, self.IMPLICIT_CAUSAL_MARKERS)
        sentences = self._split_sentences(text, lang)

        # 1단계: 명시적 인과 표지어로 시도
        for si, sentence in enumerate(sentences):
            search_sentence = sentence.lower() if use_case_insensitive else sentence
            found = False

            for marker, direction, conf in explicit_markers:
                result = self._extract_from_marker(
                    sentence, search_sentence, marker, direction, conf,
                    use_case_insensitive, lang,
                )
                if result:
                    cause, effect, conf_val = result
                    if not cause and si > 0:
                        cause = sentences[si - 1].strip()
                    if not effect and si < len(sentences) - 1:
                        effect = sentences[si + 1].strip()
                    if cause and effect:
                        relations.append((cause, effect, conf_val))
                    found = True
                    break

            # 2단계: 암시적 표지어로 시도
            if not found:
                for marker, direction, conf in implicit_markers:
                    result = self._extract_from_marker(
                        sentence, search_sentence, marker, direction, conf,
                        use_case_insensitive, lang,
                    )
                    if result:
                        cause, effect, conf_val = result
                        if not cause and si > 0:
                            cause = sentences[si - 1].strip()
                        if not effect and si < len(sentences) - 1:
                            effect = sentences[si + 1].strip()
                        if cause and effect:
                            relations.append((cause, effect, conf_val))
                        found = True
                        break

        # 3단계: 문장 간 시간적 순서 기반 암시적 인과
        if len(sentences) >= 2:
            for gap in (1, 2):
                for si in range(len(sentences) - gap):
                    curr_sent = sentences[si].strip()
                    next_sent = sentences[si + gap].strip()

                    has_explicit = any(
                        r[0] in curr_sent and r[1] in next_sent
                        for r in relations
                    )
                    if has_explicit:
                        continue

                    curr_words = self._meaningful_words(curr_sent, lang)
                    next_words = self._meaningful_words(next_sent, lang)

                    if curr_words and next_words:
                        curr_cause = curr_words[-1]
                        next_effect = next_words[0]
                        conf = 0.55 if gap == 1 else 0.45

                        if curr_cause and next_effect and curr_cause != next_effect:
                            relations.append((curr_cause, next_effect, conf))

        # 4단계: 발견된 이진 인과 관계를 연쇄하여 다홉 인과 체인 후보 생성
        if len(relations) >= 2:
            for i, (c1, e1, conf1) in enumerate(relations):
                for j, (c2, e2, conf2) in enumerate(relations):
                    if i == j:
                        continue
                    if e1.strip() == c2.strip() and c1.strip() != e2.strip():
                        chained_conf = conf1 * conf2 * 0.9
                        if not any(
                            r[0].strip() == c1.strip() and r[1].strip() == e2.strip()
                            for r in relations
                        ):
                            relations.append((c1, e2, round(chained_conf, 3)))

        return relations


def extract_causal_relations(
    text: str,
    lang: str,
) -> list[tuple[str, str, float]]:
    """
    텍스트에서 인과 관계를 추출하는 편의 함수.

    Args:
        text: 분석할 텍스트
        lang: 언어 코드 ('ko', 'en', 'zh', 'ja', 'ru')

    Returns:
        list[tuple[str, str, float]]: (원인, 결과, 신뢰도) 튜플 리스트
    """
    extractor = CausalExtractor()
    return extractor.extract(text, lang)


# ============================================================================
# 7개 상황 변수 간 인과 관계 모델링 (Variable Causal Chain Modeling)
# ============================================================================

@dataclass
class VariableCausalLink:
    """두 상황 변수 간의 인과 링크."""
    source_var: str      # 예: '시간'
    target_var: str      # 예: '조건'
    source_value: str    # 예: '오전'
    target_value: str    # 예: '비가 오면'
    confidence: float    # 0.0 ~ 1.0
    link_type: str       # 'temporal' | 'conditional' | 'purposive' | 'instrumental' | 'resultative'


@dataclass
class VariableCausalChain:
    """7개 상황 변수 간 인과 체인."""
    chain: list[VariableCausalLink] = field(default_factory=list)
    total_confidence: float = 0.0
    is_consistent: bool = True
    consistency_notes: list[str] = field(default_factory=list)


class VariableCausalModeler:
    """
    7개 상황 변수(시간, 장소, 행위자, 목적, 수단, 조건, 결과) 간 인과 관계를
    모델링하여 전체 맥락 표현 능력을 강화한다.

    기본 인과 순서: 시간 → 조건 → 행위자 → 목적 → 수단 → 결과
    (장소는 맥락적 배경 변수로, 다른 변수에 영향을 주지 않음)

    언어별 인과 표지어를 기반으로 변수 간 인과 링크를 추출하고,
    체인을 구성하여 맥락 일관성을 검증한다.
    """

    # 기본 인과 순서 (소스 → 타겟)
    DEFAULT_CAUSAL_ORDER: list[tuple[str, str, str]] = [
        ('시간', '조건', 'temporal'),      # 시간이 조건에 영향
        ('조건', '행위자', 'conditional'),  # 조건이 행위자에 영향
        ('행위자', '목적', 'purposive'),    # 행위자가 목적에 영향
        ('목적', '수단', 'instrumental'),   # 목적이 수단에 영향
        ('수단', '결과', 'resultative'),    # 수단이 결과에 영향
        ('조건', '목적', 'conditional'),    # 조건이 목적에도 직접 영향
        ('행위자', '수단', 'instrumental'), # 행위자가 수단 선택에 영향
    ]

    # 언어별 변수 간 인과 표지어 (변수 A가 변수 B에 영향을 줌)
    VAR_CAUSAL_MARKERS: dict[str, dict[tuple[str, str], list[tuple[str, float]]]] = {
        'ko': {
            ('시간', '조건'): [('때', 0.80), ('시에', 0.75), ('쯤', 0.70)],
            ('조건', '행위자'): [('으면', 0.85), ('으면', 0.85), ('다면', 0.80)],
            ('행위자', '목적'): [('를 위해', 0.90), ('을 위해', 0.90), ('위해', 0.85)],
            ('목적', '수단'): [('로', 0.75), ('으로', 0.75), ('를 통해', 0.80)],
            ('수단', '결과'): [('로', 0.70), ('으로', 0.70), ('를 통해', 0.75)],
            ('조건', '목적'): [('를 위해', 0.85), ('을 위해', 0.85)],
            ('행위자', '수단'): [('로', 0.70), ('으로', 0.70)],
        },
        'en': {
            ('시간', '조건'): [('when', 0.80), ('at', 0.75), ('during', 0.70)],
            ('조건', '행위자'): [('if', 0.85), ('when', 0.80)],
            ('행위자', '목적'): [('for', 0.90), ('to', 0.85), ('because', 0.80)],
            ('목적', '수단'): [('by', 0.75), ('via', 0.75), ('through', 0.80)],
            ('수단', '결과'): [('by', 0.70), ('via', 0.70), ('through', 0.75)],
            ('조건', '목적'): [('for', 0.85), ('to', 0.80)],
            ('행위자', '수단'): [('by', 0.70), ('via', 0.70)],
        },
        'zh': {
            ('시간', '조건'): [('时', 0.80), ('时候', 0.75)],
            ('조건', '행위자'): [('如果', 0.85), ('当', 0.80)],
            ('행위자', '목적'): [('为了', 0.90), ('以便', 0.85)],
            ('목적', '수단'): [('通过', 0.75), ('凭', 0.70)],
            ('수단', '결과'): [('通过', 0.70), ('后', 0.65)],
            ('조건', '목적'): [('为了', 0.85)],
            ('행위자', '수단'): [('通过', 0.70)],
        },
        'ja': {
            ('시간', '조건'): [('時', 0.80), ('とき', 0.75)],
            ('조건', '행위자'): [('れば', 0.85), ('とき', 0.80)],
            ('행위자', '목적'): [('ために', 0.90), ('で', 0.75)],
            ('목적', '수단'): [('で', 0.75), ('を通じて', 0.80)],
            ('수단', '결과'): [('で', 0.70), ('を通じて', 0.75)],
            ('조건', '목적'): [('ために', 0.85)],
            ('행위자', '수단'): [('で', 0.70)],
        },
        'ru': {
            ('시간', '조건'): [('когда', 0.80), ('время', 0.75)],
            ('조건', '행위자'): [('если', 0.85), ('когда', 0.80)],
            ('행위자', '목적'): [('для', 0.90), ('чтобы', 0.85)],
            ('목적', '수단'): [('через', 0.75), ('с помощью', 0.80)],
            ('수단', '결과'): [('через', 0.70), ('с помощью', 0.75)],
            ('조건', '목적'): [('для', 0.85)],
            ('행위자', '수단'): [('через', 0.70)],
        },
    }

    def __init__(self) -> None:
        self._marker_cache: dict[str, dict] = {}

    def _get_var_markers(self, lang: str) -> dict:
        """언어별 변수 간 인과 표지어를 반환 (캐시 적용)."""
        if lang in self._marker_cache:
            return self._marker_cache[lang]
        markers = self.VAR_CAUSAL_MARKERS.get(lang, self.VAR_CAUSAL_MARKERS['ko'])
        self._marker_cache[lang] = markers
        return markers

    def build_variable_causal_chain(
        self,
        variable_bindings: dict[str, list[str]],
        lang: str = 'ko',
    ) -> VariableCausalChain:
        """
        7개 상황 변수 간 인과 체인을 구축한다.

        Args:
            variable_bindings: {변수명: [값1, 값2, ...]} 딕셔너리
            lang: 언어 코드

        Returns:
            VariableCausalChain: 구성된 인과 체인
        """
        chain: list[VariableCausalLink] = []
        notes: list[str] = []
        markers = self._get_var_markers(lang)
        text_for_marker_search = ' '.join(
            v for vals in variable_bindings.values() for v in vals
        )

        for source_var, target_var, link_type in self.DEFAULT_CAUSAL_ORDER:
            source_vals = variable_bindings.get(source_var, [])
            target_vals = variable_bindings.get(target_var, [])

            if not source_vals or not target_vals:
                notes.append(f'{source_var}→{target_var}: 값 부족 (소스={len(source_vals)}, 타겟={len(target_vals)})')
                continue

            # 가장 신뢰할 수 있는 값 쌍 선택 (첫 번째 값 사용)
            source_val = source_vals[0]
            target_val = target_vals[0]

            # 마커 기반 신뢰도 계산
            conf = self._compute_var_link_confidence(
                source_val, target_val, source_var, target_var, link_type,
                text_for_marker_search, lang, markers,
            )

            link = VariableCausalLink(
                source_var=source_var,
                target_var=target_var,
                source_value=source_val,
                target_value=target_val,
                confidence=conf,
                link_type=link_type,
            )
            chain.append(link)

        # 전체 신뢰도 계산 (가중 평균)
        if chain:
            total_conf = sum(l.confidence for l in chain) / len(chain)
        else:
            total_conf = 0.0

        # 일관성 검증
        is_consistent, consistency_notes = self._validate_chain_consistency(chain)
        notes.extend(consistency_notes)

        return VariableCausalChain(
            chain=chain,
            total_confidence=round(total_conf, 4),
            is_consistent=is_consistent,
            consistency_notes=notes,
        )

    def _compute_var_link_confidence(
        self,
        source_val: str,
        target_val: str,
        source_var: str,
        target_var: str,
        link_type: str,
        text: str,
        lang: str,
        markers: dict,
    ) -> float:
        """두 변수 간 인과 링크의 신뢰도를 계산한다."""
        base_conf = 0.6  # 기본 신뢰도

        # 마커 기반 신뢰도 보정
        marker_conf = 0.0
        marker_key = (source_var, target_var)
        if marker_key in markers:
            for marker_str, marker_conf_val in markers[marker_key]:
                if marker_str in text:
                    marker_conf = max(marker_conf, marker_conf_val)
                    break

        # 값 길이 기반 보정 (값이 구체적일수록 신뢰도 상승)
        length_bonus = min(0.15, (len(source_val) + len(target_val)) / 200.0)

        # 언어별 링크 타입별 가중치
        type_weights = {
            'temporal': 0.90,
            'conditional': 0.85,
            'purposive': 0.90,
            'instrumental': 0.80,
            'resultative': 0.85,
        }
        type_weight = type_weights.get(link_type, 0.75)

        conf = min(1.0, base_conf * 0.5 + marker_conf * 0.3 + length_bonus * 0.2) * type_weight
        return round(conf, 4)

    def _validate_chain_consistency(
        self,
        chain: list[VariableCausalLink],
    ) -> tuple[bool, list[str]]:
        """인과 체인의 일관성을 검증한다."""
        notes: list[str] = []
        is_consistent = True

        if not chain:
            notes.append('빈 인과 체인 - 일관성 검증 불가')
            return False, notes

        # 링크 간 신뢰도 분포 검증
        confs = [l.confidence for l in chain]
        min_conf = min(confs)
        if min_conf < 0.4:
            is_consistent = False
            notes.append(f'낮은 신뢰도 링크 존재: 최소 {min_conf:.2f}')

        # 순환 참조 검증 (A→B, B→A)
        pairs = {(l.source_var, l.target_var) for l in chain}
        for s, t in pairs:
            if (t, s) in pairs:
                is_consistent = False
                notes.append(f'순환 참조 감지: {s}↔{t}')

        # 중간 변수 누락 검증 (시간→조건→행위자 체인에서 조건이 없으면 단절)
        var_sequence = []
        for link in chain:
            if link.source_var not in var_sequence:
                var_sequence.append(link.source_var)
            if link.target_var not in var_sequence:
                var_sequence.append(link.target_var)

        expected_order = ['시간', '조건', '행위자', '목적', '수단', '결과']
        missing_in_chain = [v for v in expected_order if v not in var_sequence]
        if missing_in_chain:
            notes.append(f'체인에 누락된 변수: {missing_in_chain}')

        if is_consistent:
            notes.append('인과 체인 일관성 검증 통과')

        return is_consistent, notes

    def get_causal_summary(self, chain: VariableCausalChain) -> dict:
        """인과 체인의 요약 정보를 반환한다."""
        if not chain.chain:
            return {
                'total_links': 0,
                'avg_confidence': 0.0,
                'is_consistent': chain.is_consistent,
                'variable_coverage': 0,
                'notes': chain.consistency_notes,
            }

        vars_involved = set()
        for link in chain.chain:
            vars_involved.add(link.source_var)
            vars_involved.add(link.target_var)

        return {
            'total_links': len(chain.chain),
            'avg_confidence': round(
                sum(l.confidence for l in chain.chain) / len(chain.chain), 4
            ),
            'is_consistent': chain.is_consistent,
            'variable_coverage': len(vars_involved),
            'variables_involved': sorted(vars_involved),
            'notes': chain.consistency_notes,
        }


def build_variable_causal_chain(
    variable_bindings: dict[str, list[str]],
    lang: str = 'ko',
) -> VariableCausalChain:
    """
    7개 상황 변수 간 인과 체인을 구축하는 편의 함수.

    Args:
        variable_bindings: {변수명: [값1, 값2, ...]} 딕셔너리
        lang: 언어 코드

    Returns:
        VariableCausalChain: 구성된 인과 체인
    """
    modeler = VariableCausalModeler()
    return modeler.build_variable_causal_chain(variable_bindings, lang)


if __name__ == '__main__':
    # 간단한 데모
    extractor = CausalExtractor()
    test_texts = {
        'ko': '비가 와서 길을 미끄러웠다. 그래서 사고가 났다.',
        'en': 'It rained so the road was slippery. Therefore an accident happened.',
        'zh': '因为下雨，路变得湿滑。因此发生了事故。',
        'ja': '雨が降ったので道が滑りやすくなった。だから事故が起きた。',
        'ru': 'Пошел дождь, поэтому дорога стала скользкой. Следовательно, произошла авария.',
    }
    for lang, text in test_texts.items():
        relations = extractor.extract(text, lang)
        print(f'{lang}: {relations}')

    print('\n=== 7개 상황 변수 인과 체인 모델링 데모 ===')
    modeler = VariableCausalModeler()
    demo_bindings = {
        '시간': ['오전'],
        '조건': ['비가 오면'],
        '행위자': ['교사'],
        '목적': ['공부를 위해'],
        '수단': ['걸어서'],
        '결과': ['학교에 arrival'],
        '장소': ['학교'],
    }
    chain = modeler.build_variable_causal_chain(demo_bindings, 'ko')
    print(f'체인 링크 수: {len(chain.chain)}')
    print(f'전체 신뢰도: {chain.total_confidence}')
    print(f'일관성: {chain.is_consistent}')
    print(f'메모: {chain.consistency_notes}')
    for link in chain.chain:
        print(f'  {link.source_var}({link.source_value}) → {link.target_var}({link.target_value}) '
              f'신뢰도={link.confidence} 타입={link.link_type}')
    summary = modeler.get_causal_summary(chain)
    print(f'요약: {summary}')
