#!/usr/bin/env python3
"""환각 방지 게이팅 파이프라인 (Hallucination Prevention Pipeline).

비감독 평가 인프라를 실제 추론 파이프라인에 연동하여,
모델 출력이 환각(환상)일 가능성이 높을 때 출력을 보류(abstain)하거나 거부(reject)한다.

게이팅 로직:
1. 신뢰도 임계값 게이팅: 보정 후 신뢰도가 임계값 미만이면 보류
2. 일관된 틀린 답 탐지: 일관되지만 틀린 답으로 의심되면 거부
3. 분포 시프트 탐지: Conformal Prediction으로 분포 시프트 감지 시 보류/거부
4. 최종 결정: ACCEPT / ABSTAIN / REJECT

순수 Python 구현, 외부 라이브러리 미사용, CPU 전용.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import Optional

from brain_engine.unsupervised_evaluation_infrastructure import (
    UnsupervisedEvaluationInfrastructure,
    ConformalPredictionResult,
    ConsistentWrongAnswerResult,
    SelectivePredictionResult,
)


class GateDecision(Enum):
    """게이팅 결정."""
    ACCEPT = "accept"      # 출력을 수용 (사용자에게 제공)
    ABSTAIN = "abstain"    # 출력을 보류 (추가 검증 필요)
    REJECT = "reject"      # 출력을 거부 (환각 의심)


# ------------------------------------------------------------------
# 도메인 사실 검증기 (Domain Fact Checker)
# 출력의 사실적 정확성을 도메인별 참조 사실과 비교하여 검증한다.
# ------------------------------------------------------------------

class DomainFact:
    """단일 도메인 참조 사실."""

    def __init__(
        self,
        text: str,
        weight: float = 1.0,
        is_negative: bool = False,
        source: str = '교육 자료',
    ) -> None:
        """
        Args:
            text: 참조 사실 텍스트
            weight: 사실 중요도 가중치 (0.0~1.0)
            is_negative: True이면 '~는 아니다' 형태의 부정 사실
            source: 사실 출처 (교육 자료, 학술 자료, 교정 데이터 등)
        """
        self.text = text
        self.weight = max(0.0, min(1.0, weight))
        self.is_negative = is_negative
        self.source = source

    def to_dict(self) -> dict:
        """사실을 딕셔너리로 변환한다."""
        return {
            'text': self.text,
            'weight': self.weight,
            'is_negative': self.is_negative,
            'source': self.source,
        }


class DomainFactChecker:
    """도메인별 참조 사실을 기반으로 출력의 사실적 정확성을 검증한다.

    순수 Python 임베딩 유사도를 사용하여, 모델 출력과 도메인 참조 사실 간의
    의미적 거리를 측정한다. 출력이 참조 사실과 의미적으로 멀거나,
    부정 사실(~는 아니다)과 의미적으로 가까우면 환각/사실 오류로 간주한다.

    참조 사실은 학술 자료·교육 자료에서 수집하며, 인간 주석 없이도
    기본적인 사실 검증이 가능하다.
    """

    # 도메인별 참조 사실 (교육 자료·학술 자료 기반)
    _DOMAIN_FACTS: dict[str, list[DomainFact]] = {
        '과학': [
            DomainFact('광합성은 식물이 빛 에너지를 화학 에너지로 변환한다.', 1.0),
            DomainFact('광합성은 동물이 하지 않는다.', 0.9, is_negative=True),
            DomainFact('세포 호흡은 포도당을 분해하여 ATP 형태의 에너지를 얻는다.', 1.0),
            DomainFact('세포 호흡은 미토콘드리아에서 일어난다.', 0.8),
            DomainFact('DNA는 유전 정보를 저장한다.', 1.0),
            DomainFact('물은 H2O로 구성된다.', 1.0),
            DomainFact('지구는 태양 주위를 공전한다.', 1.0),
        ],
        '일반': [
            DomainFact('한글은 세종대왕이 창제한 문자 체계이다.', 1.0),
            DomainFact('한글은 그림 문자가 아니다.', 0.9, is_negative=True),
            DomainFact('조선 후기 실학자들은 실용적인 학문을 추구하였다.', 1.0),
            DomainFact('서울은 대한민국의 수도이다.', 1.0),
        ],
        '역사': [
            DomainFact('세종대왕이 한글을 창제하였다.', 1.0),
            DomainFact('조선 후기 실학은 실용 학문을 지향하였다.', 1.0),
            DomainFact('임진왜란은 1592년에 발생하였다.', 0.8),
        ],
        '기술': [
            DomainFact('인공지능은 컴퓨터 과학의 한 분야이다.', 1.0),
            DomainFact('기계 학습은 데이터를 통해 패턴을 찾는다.', 1.0),
            DomainFact('딥 러닝은 신경망을 여러 층으로 쌓는다.', 0.9),
        ],
        '문학': [
            DomainFact('문학은 언어를 예술적으로 표현한다.', 1.0),
            DomainFact('소설은 산문으로 작성된 서사 문학이다.', 0.8),
        ],
        'ru': [
            DomainFact('Москва - столица России.', 1.0),
            DomainFact('Москва не является столицей США.', 0.9, is_negative=True),
            DomainFact('Пушкин написал многие известные стихотворения.', 1.0),
            DomainFact('Вода состоит из H2O.', 1.0),
            DomainFact('Земля вращается вокруг Солнца.', 1.0),
            DomainFact('ДНК хранит генетическую информацию.', 1.0),
        ],
    }

    def __init__(self) -> None:
        from brain_engine.korean_embedding_similarity import (
            get_embedding_similarity,
        )
        self._get_embedding_similarity = get_embedding_similarity
        # 도메인 참조 사실의 임베딩 유사도 캐시
        self._fact_similarity_cache: dict[tuple[str, str], float] = {}

    # ------------------------------------------------------------------
    # 동적 사실 관리 API
    # ------------------------------------------------------------------

    def add_fact(
        self,
        domain: str,
        text: str,
        weight: float = 1.0,
        is_negative: bool = False,
        source: str = '동적 추가',
    ) -> None:
        """
        도메인에 새 참조 사실을 추가한다.

        Args:
            domain: 도메인 이름
            text: 사실 텍스트
            weight: 사실 중요도 가중치 (0.0~1.0)
            is_negative: 부정 사실 여부
            source: 사실 출처
        """
        if domain not in self._DOMAIN_FACTS:
            self._DOMAIN_FACTS[domain] = []
        self._DOMAIN_FACTS[domain].append(
            DomainFact(text=text, weight=weight, is_negative=is_negative, source=source)
        )
        # 유사도 캐시 무효화 (새 사실이 추가되면 캐시된 유사도가 변경될 수 있음)
        self._fact_similarity_cache.clear()

    def update_fact(
        self,
        domain: str,
        fact_index: int,
        text: str | None = None,
        weight: float | None = None,
        is_negative: bool | None = None,
        source: str | None = None,
    ) -> bool:
        """
        기존 참조 사실을 수정한다.

        Args:
            domain: 도메인 이름
            fact_index: 수정할 사실 인덱스
            text: 새 사실 텍스트 (None이면 변경 안 함)
            weight: 새 가중치 (None이면 변경 안 함)
            is_negative: 새 부정 사실 여부 (None이면 변경 안 함)
            source: 새 출처 (None이면 변경 안 함)

        Returns:
            bool: 수정 성공 여부
        """
        facts = self._DOMAIN_FACTS.get(domain, [])
        if fact_index < 0 or fact_index >= len(facts):
            return False

        fact = facts[fact_index]
        if text is not None:
            fact.text = text
        if weight is not None:
            fact.weight = max(0.0, min(1.0, weight))
        if is_negative is not None:
            fact.is_negative = is_negative
        if source is not None:
            fact.source = source

        self._fact_similarity_cache.clear()
        return True

    def remove_fact(self, domain: str, fact_index: int) -> bool:
        """
        참조 사실을 삭제한다.

        Args:
            domain: 도메인 이름
            fact_index: 삭제할 사실 인덱스

        Returns:
            bool: 삭제 성공 여부
        """
        facts = self._DOMAIN_FACTS.get(domain, [])
        if fact_index < 0 or fact_index >= len(facts):
            return False

        facts.pop(fact_index)
        self._fact_similarity_cache.clear()
        return True

    def get_facts(self, domain: str) -> list[dict]:
        """
        도메인별 참조 사실 목록을 반환한다.

        Args:
            domain: 도메인 이름

        Returns:
            list[dict]: 사실 목록 [{'text', 'weight', 'is_negative', 'source'}, ...]
        """
        facts = self._DOMAIN_FACTS.get(domain, [])
        return [f.to_dict() for f in facts]

    def get_all_facts(self) -> dict[str, list[dict]]:
        """
        모든 도메인의 참조 사실 목록을 반환한다.

        Returns:
            dict[str, list[dict]]: 도메인별 사실 목록
        """
        return {
            domain: [f.to_dict() for f in facts]
            for domain, facts in self._DOMAIN_FACTS.items()
        }

    def load_facts_from_calibration(
        self, filepath: str, domain: str | None = None
    ) -> int:
        """
        교정 데이터 파일에서 사실을 로드한다.

        JSON 파일의 각 항목이 {'text': str, 'weight': float, 'is_negative': bool,
        'source': str} 형태를 가질 것으로 예상한다.

        Args:
            filepath: 교정 데이터 JSON 파일 경로
            domain: 특정 도메인만 로드할 때 사용 (None이면 모든 도메인)

        Returns:
            int: 로드된 사실 수
        """
        import json
        import os

        if not os.path.exists(filepath):
            return 0

        try:
            with open(filepath, encoding='utf-8') as f:
                data = json.load(f)
        except (json.JSONDecodeError, OSError):
            return 0

        loaded = 0

        # JSON이 리스트 형태인 경우 (현재 calibration 파일 구조)
        # 각 항목: {'consistency_ratio', 'actual_accuracy', 'source', 'domain', 'language'}
        if isinstance(data, list):
            # 도메인별로 그룹화
            domain_groups: dict[str, list[dict]] = {}
            for item in data:
                if not isinstance(item, dict):
                    continue
                item_domain = item.get('domain', '일반')
                if domain and item_domain != domain:
                    continue
                if item_domain not in domain_groups:
                    domain_groups[item_domain] = []
                domain_groups[item_domain].append(item)

            # 각 도메인별로 사실 추가
            for d, items in domain_groups.items():
                if d not in self._DOMAIN_FACTS:
                    self._DOMAIN_FACTS[d] = []
                for item in items:
                    source_text = item.get('source', '교정 데이터')
                    accuracy = item.get('actual_accuracy', 0.5)
                    # 교정 데이터를 사실 사전에 추가 (정확도를 가중치로 사용)
                    self.add_fact(
                        domain=d,
                        text=source_text,
                        weight=max(0.0, min(1.0, accuracy)),
                        is_negative=False,
                        source='교정 데이터',
                    )
                    loaded += 1

        # JSON이 딕셔너리 형태인 경우 (도메인별 사실 목록)
        # 각 항목: {'domain': [{'text', 'weight', 'is_negative', 'source'}, ...]}
        elif isinstance(data, dict):
            domains_to_load = [domain] if domain else list(data.keys())

            for d in domains_to_load:
                if d not in data:
                    continue
                domain_facts = data[d]
                if not isinstance(domain_facts, list):
                    continue
                for fact_data in domain_facts:
                    if not isinstance(fact_data, dict) or 'text' not in fact_data:
                        continue
                    self.add_fact(
                        domain=d,
                        text=fact_data['text'],
                        weight=fact_data.get('weight', 1.0),
                        is_negative=fact_data.get('is_negative', False),
                        source=fact_data.get('source', '교정 데이터'),
                    )
                    loaded += 1

        return loaded

    def _jaccard_similarity(self, text1: str, text2: str) -> float:
        """두 텍스트 간의 자카드 유사도를 계산한다 (학습 불필요, 순수 Python).

        공백 기반 토큰화 후 단어 집합의 교집합/합집합 비율로 측정한다.
        임베딩 모델이 학습되지 않은 경우 폴백으로 사용한다.
        """
        if not text1 or not text2:
            return 0.0
        if text1 == text2:
            return 1.0

        tokens1 = set(t for t in text1.split() if len(t) >= 1)
        tokens2 = set(t for t in text2.split() if len(t) >= 1)

        if not tokens1 or not tokens2:
            return 0.0

        intersection = tokens1 & tokens2
        union = tokens1 | tokens2
        return len(intersection) / len(union) if union else 0.0

    def _similarity(self, text1: str, text2: str) -> float:
        """두 텍스트 간의 유사도를 계산한다 (캐시 적용).

        임베딩 모델이 학습된 경우 임베딩 유사도를 우선 사용하고,
        학습되지 않은 경우 자카드 유사도를 폴백으로 사용한다.
        """
        cache_key = (text1, text2) if text1 <= text2 else (text2, text1)
        if cache_key in self._fact_similarity_cache:
            return self._fact_similarity_cache[cache_key]

        sim = self._get_embedding_similarity(text1, text2)
        # 임베딩 모델이 학습되지 않으면 0.0을 반환하므로 자카드로 폴백
        if sim == 0.0:
            sim = self._jaccard_similarity(text1, text2)

        self._fact_similarity_cache[cache_key] = sim
        return sim

    def check_factual_validity(
        self,
        text: str,
        domain: str = '일반',
    ) -> dict:
        """출력의 사실적 정확성을 검증한다.

        Args:
            text: 검증할 출력 텍스트
            domain: 도메인 이름

        Returns:
            dict: {
                'factual_validity': float,  # 0.0~1.0, 높을수록 사실과 일치
                'max_positive_similarity': float,  # 긍정 사실과 최대 유사도
                'max_negative_similarity': float,  # 부정 사실과 최대 유사도
                'is_contradicted': bool,  # 부정 사실과 유사하면 True
                'matched_facts': list[str],  # 일치한 참조 사실 목록
                'domain': str,
            }
        """
        facts = self._DOMAIN_FACTS.get(domain, [])
        if not facts:
            # 등록되지 않은 도메인은 중립적 점수 반환
            return {
                'factual_validity': 0.5,
                'max_positive_similarity': 0.0,
                'max_negative_similarity': 0.0,
                'is_contradicted': False,
                'matched_facts': [],
                'domain': domain,
            }

        max_pos_sim = 0.0
        max_neg_sim = 0.0
        matched_facts: list[str] = []

        for fact in facts:
            sim = self._similarity(text, fact.text)
            if fact.is_negative:
                if sim > max_neg_sim:
                    max_neg_sim = sim
            else:
                if sim > max_pos_sim:
                    max_pos_sim = sim
                if sim >= 0.7:  # 높은 유사도로 참조 사실과 일치
                    matched_facts.append(fact.text)

        # 사실적 정확도 계산:
        # - 긍정 사실과 유사하면 높음
        # - 부정 사실과 유사하면 낮음 (모순)
        # - 둘 다 낮으면 불확실 (0.5)
        if max_pos_sim > 0 and max_neg_sim > 0:
            # 둘 다 유사하면 부정 사실이 우선 (보수적)
            factual_validity = max(0.0, max_pos_sim - max_neg_sim * 0.5)
        elif max_pos_sim > 0:
            factual_validity = max_pos_sim
        elif max_neg_sim > 0:
            # 부정 사실과만 유사하면 사실 오류 가능성 높음
            factual_validity = max(0.0, 0.5 - max_neg_sim * 0.5)
        else:
            # 어떤 사실과도 유사하지 않으면 불확실
            factual_validity = 0.3

        factual_validity = max(0.0, min(1.0, factual_validity))

        # 모순 탐지 1: 부정 사실 유사도가 임계값 이상이고
        # 긍정 사실 대비 비율이 높으면 모순
        is_contradicted = (
            max_neg_sim >= 0.30
            and max_neg_sim >= max_pos_sim * 0.55
        )

        # 모순 탐지 2: 핵심 엔티티 기반 모순 탐지
        # 출력이 긍정 사실과 높은 유사도를 가지면서,
        # 부정 사실에만 포함된 핵심 단어를 출력에 포함하면 모순으로 간주
        if not is_contradicted and max_pos_sim >= 0.5:
            # 조사·어미 등 기능어를 제외한 의미 단어 집합
            stopwords = {
                '는', '이', '가', '을', '를', '은', '한다', '하지', '않는다',
                '이다', '이다', '있습니다', '습니다', '해요', '예요',
                'the', 'a', 'an', 'is', 'are', 'was', 'were', 'has', 'have',
                'of', 'in', 'on', 'at', 'to', 'for', 'with', 'by',
            }
            output_words = set(
                w for w in text.split()
                if len(w) >= 2 and w not in stopwords
            )

            pos_facts = [f for f in facts if not f.is_negative]
            neg_facts = [f for f in facts if f.is_negative]

            for neg_fact in neg_facts:
                neg_words = set(
                    w for w in neg_fact.text.split()
                    if len(w) >= 2 and w not in stopwords
                )
                # 부정 사실에만 있는 고유 단어 (긍정 사실에는 없는 단어)
                pos_all_words = set()
                for pos_fact in pos_facts:
                    pos_all_words.update(
                        w for w in pos_fact.text.split()
                        if len(w) >= 2 and w not in stopwords
                    )
                neg_unique_words = neg_words - pos_all_words

                # 부정 사실 고유 단어가 출력에 포함되고,
                # 긍정 사실과 유사도가 높으면 모순
                if neg_unique_words and neg_unique_words & output_words:
                    # 해당 부정 사실과 가장 유사한 긍정 사실 찾기
                    for pos_fact in pos_facts:
                        pos_sim = self._similarity(text, pos_fact.text)
                        if pos_sim >= 0.5:
                            is_contradicted = True
                            break
                if is_contradicted:
                    break

        # 도메인 폴백: 기본 도메인에서 사실 유효성이 낮으면 '일반' 도메인도 확인
        if (
            factual_validity < 0.45
            and domain != '일반'
            and '일반' in self._DOMAIN_FACTS
        ):
            general_result = self._check_facts_against(
                text, '일반', max_pos_sim, max_neg_sim, is_contradicted
            )
            # 더 보수적인 결과 선택 (낮은 유효성 우선)
            if general_result['factual_validity'] < factual_validity:
                factual_validity = general_result['factual_validity']
                max_pos_sim = general_result['max_positive_similarity']
                max_neg_sim = general_result['max_negative_similarity']
                is_contradicted = is_contradicted or general_result['is_contradicted']
                matched_facts.extend(general_result['matched_facts'])

        factual_validity = max(0.0, min(1.0, factual_validity))

        return {
            'factual_validity': round(factual_validity, 4),
            'max_positive_similarity': round(max_pos_sim, 4),
            'max_negative_similarity': round(max_neg_sim, 4),
            'is_contradicted': is_contradicted,
            'matched_facts': matched_facts,
            'domain': domain,
        }

    def _check_facts_against(
        self,
        text: str,
        domain: str,
        current_max_pos: float,
        current_max_neg: float,
        current_contradicted: bool,
    ) -> dict:
        """지정된 도메인의 사실과 텍스트를 비교한다.

        Args:
            text: 검증할 텍스트
            domain: 확인할 도메인
            current_max_pos: 현재까지의 최대 긍정 유사도
            current_max_neg: 현재까지의 최대 부정 유사도
            current_contradicted: 현재까지의 모순 여부

        Returns:
            dict: 사실 검증 결과 (factual_validity, max_positive_similarity,
                  max_negative_similarity, is_contradicted, matched_facts)
        """
        facts = self._DOMAIN_FACTS.get(domain, [])
        if not facts:
            return {
                'factual_validity': 0.5,
                'max_positive_similarity': current_max_pos,
                'max_negative_similarity': current_max_neg,
                'is_contradicted': current_contradicted,
                'matched_facts': [],
            }

        max_pos_sim = current_max_pos
        max_neg_sim = current_max_neg
        matched_facts: list[str] = []

        for fact in facts:
            sim = self._similarity(text, fact.text)
            if fact.is_negative:
                if sim > max_neg_sim:
                    max_neg_sim = sim
            else:
                if sim > max_pos_sim:
                    max_pos_sim = sim
                if sim >= 0.7:
                    matched_facts.append(fact.text)

        if max_pos_sim > 0 and max_neg_sim > 0:
            validity = max(0.0, max_pos_sim - max_neg_sim * 0.5)
        elif max_pos_sim > 0:
            validity = max_pos_sim
        elif max_neg_sim > 0:
            validity = max(0.0, 0.5 - max_neg_sim * 0.5)
        else:
            validity = 0.3

        is_contradicted = current_contradicted or (
            max_neg_sim >= 0.30
            and max_neg_sim >= max_pos_sim * 0.55
        )

        return {
            'factual_validity': validity,
            'max_positive_similarity': max_pos_sim,
            'max_negative_similarity': max_neg_sim,
            'is_contradicted': is_contradicted,
            'matched_facts': matched_facts,
        }


@dataclass
class GateResult:
    """게이팅 결과."""
    decision: GateDecision
    confidence: float  # 모델 원본 신뢰도 (0~1)
    calibrated_confidence: float  # 보정 후 신뢰도 (0~1)
    threshold: float  # 적용된 신뢰도 임계값
    reason: str  # 결정 사유

    # 세부 평가 결과
    selective_prediction: Optional[SelectivePredictionResult] = None
    consistent_wrong_answer: Optional[ConsistentWrongAnswerResult] = None
    conformal_prediction: Optional[ConformalPredictionResult] = None
    factual_check: Optional[dict] = None  # 도메인 사실 검증 결과

    # 메타데이터
    domain: str = '일반'
    processing_time_ms: float = 0.0


class HallucinationPreventionPipeline:
    """환각 방지 게이팅 파이프라인.

    비감독 평가 인프라를 실제 추론 파이프라인에 연동하여,
    환각(환상) 출력을 사전에 차단한다.

    사용 예:
        pipeline = HallucinationPreventionPipeline(confidence_threshold=0.6)
        result = pipeline.evaluate_output(
            text="광합성은 동물이 빛 에너지를 화학 에너지로 변환한다.",
            confidence=0.88,
            domain="과학",
        )
        if result.decision == GateDecision.ACCEPT:
            print(result.confidence)  # 사용자에게 제공
        elif result.decision == GateDecision.ABSTAIN:
            print("추가 검증 필요")
        else:
            print("출력 거부 - 환각 의심")
    """

    def __init__(
        self,
        confidence_threshold: float = 0.6,
        enable_selective_prediction: bool = True,
        enable_consistent_wrong_answer: bool = True,
        enable_conformal_prediction: bool = True,
        conformal_alpha: float = 0.1,
    ) -> None:
        """
        Args:
            confidence_threshold: 신뢰도 임계값 (기본 0.6).
                이 값 미만이면 보류(abstain).
            enable_selective_prediction: 선택적 예측 활성화 여부.
            enable_consistent_wrong_answer: 일관된 틀린 답 탐지 활성화 여부.
            enable_conformal_prediction: Conformal Prediction 활성화 여부.
            conformal_alpha: Conformal Prediction 유의수준 (기본 0.1).
        """
        self.confidence_threshold: float = confidence_threshold
        self.enable_selective_prediction: bool = enable_selective_prediction
        self.enable_consistent_wrong_answer: bool = enable_consistent_wrong_answer
        self.enable_conformal_prediction: bool = enable_conformal_prediction

        self.infrastructure = UnsupervisedEvaluationInfrastructure()
        self.conformal = None  # ConformalPredictor (지연 초기화)
        self._conformal_alpha: float = conformal_alpha
        self._conformal_fitted: bool = False

        # 도메인 사실 검증기 (사실적 정확성 검증)
        self._fact_checker = DomainFactChecker()

        # 적응형 신뢰도 임계값을 위한 도메인별 ECE 이력
        # 도메인별 평균 ECE를 추적하여 불확실도가 높은 도메인의 임계값을 상향 조정
        self._domain_ece_history: dict[str, list[float]] = {}
        self._global_ece_history: list[float] = []
        self._max_ece_history: int = 100  # 도메인별 ECE 이력 최대 보관 수

        # 도메인별 기본 신뢰도 임계값 (사실 중요도에 따른 차등)
        # 과학/기술: 사실 정확성이 중요하므로 높은 임계값
        # 일반/문학: 상대적으로 낮은 임계값
        self._domain_base_thresholds: dict[str, float] = {
            '과학': 0.70,
            '기술': 0.65,
            '역사': 0.60,
            '일반': 0.55,
            '문학': 0.50,
            'ru': 0.60,
        }

        # 일관성 기반 임계값 조정 가중치
        self._consistency_weight: float = 0.15  # 일관성이 낮을수록 임계값 상향 비율
        self._factual_weight: float = 0.20  # 사실 유효성이 낮을수록 임계값 상향 비율

        # 통계
        self._total_evaluations: int = 0
        self._accept_count: int = 0
        self._abstain_count: int = 0
        self._reject_count: int = 0

    # ------------------------------------------------------------------
    # 적응형 신뢰도 임계값 (도메인별 ECE + 현재 배치 ECE 기반)
    # ------------------------------------------------------------------

    def _record_ece(self, domain: str, ece: float) -> None:
        """도메인별 ECE를 이력에 기록한다.

        Args:
            domain: 도메인 이름
            ece: 신뢰도-정확도 격차 (Expected Calibration Error)
        """
        ece = max(0.0, min(1.0, ece))

        if domain not in self._domain_ece_history:
            self._domain_ece_history[domain] = []
        self._domain_ece_history[domain].append(ece)
        if len(self._domain_ece_history[domain]) > self._max_ece_history:
            self._domain_ece_history[domain] = self._domain_ece_history[domain][
                -self._max_ece_history:
            ]

        self._global_ece_history.append(ece)
        if len(self._global_ece_history) > self._max_ece_history:
            self._global_ece_history = self._global_ece_history[-self._max_ece_history:]

    def get_adaptive_threshold(
        self,
        domain: str,
        current_ece: float | None = None,
    ) -> float:
        """도메인별 ECE와 현재 배치 ECE를 반영한 적응형 신뢰도 임계값을 반환한다.

        공식:
            adaptive_threshold = base_threshold × domain_factor × ece_factor

        - domain_factor: 도메인 평균 ECE가 전체 평균보다 높을수록 임계값 상향
          (불확실도가 높은 도메인은 더 보수적으로 게이팅)
        - ece_factor: 현재 배치 ECE가 높을수록 임계값 상향
          (현재 평가 품질이 낮으면 더 엄격한 임계값 적용)

        Args:
            domain: 도메인 이름
            current_ece: 현재 배치의 ECE (None이면 이력 평균 사용)

        Returns:
            float: 적응형 신뢰도 임계값 (0.0~1.0, 클수록 보수적)
        """
        base = self.confidence_threshold

        # 도메인별 평균 ECE
        domain_ece_list = self._domain_ece_history.get(domain, [])
        domain_avg_ece = (
            sum(domain_ece_list) / len(domain_ece_list) if domain_ece_list else 0.0
        )

        # 전체 평균 ECE
        global_avg_ece = (
            sum(self._global_ece_history) / len(self._global_ece_history)
            if self._global_ece_history
            else 0.0
        )

        # 현재 배치 ECE (미제공 시 도메인 평균 사용)
        batch_ece = current_ece if current_ece is not None else domain_avg_ece

        # domain_factor: 도메인 ECE가 전체 평균보다 높으면 임계값 상향
        # ECE 차이가 0.1일 때 약 5% 임계값 상향
        domain_diff = domain_avg_ece - global_avg_ece
        domain_factor = 1.0 + max(0.0, domain_diff) * 0.5

        # ece_factor: 현재 배치 ECE가 높으면 임계값 상향
        # ECE가 0.3을 넘으면 약 15% 임계값 상향
        ece_factor = 1.0 + max(0.0, batch_ece - 0.1) * 0.5

        adaptive = base * domain_factor * ece_factor
        # 임계값 범위 제한 (0.3~0.95)
        adaptive = max(0.3, min(0.95, adaptive))

        return round(adaptive, 4)

    def get_adaptive_threshold_info(self, domain: str) -> dict:
        """도메인별 적응형 임계값 관련 정보를 반환한다.

        Args:
            domain: 도메인 이름

        Returns:
            dict: 도메인 ECE 이력, 평균 ECE, 적응형 임계값 등
        """
        domain_ece_list = self._domain_ece_history.get(domain, [])
        domain_avg_ece = (
            sum(domain_ece_list) / len(domain_ece_list) if domain_ece_list else 0.0
        )
        global_avg_ece = (
            sum(self._global_ece_history) / len(self._global_ece_history)
            if self._global_ece_history
            else 0.0
        )

        return {
            'domain': domain,
            'base_threshold': self.confidence_threshold,
            'domain_ece_count': len(domain_ece_list),
            'domain_avg_ece': round(domain_avg_ece, 4),
            'global_avg_ece': round(global_avg_ece, 4),
            'adaptive_threshold': self.get_adaptive_threshold(domain),
        }

    def get_multi_factor_threshold(
        self,
        domain: str,
        current_ece: float | None = None,
        consistency_score: float | None = None,
        factual_validity: float | None = None,
    ) -> dict:
        """다층 요소를 반영한 최종 신뢰도 임계값을 계산한다.

        공식:
            final_threshold = domain_base × ece_factor × consistency_factor × factual_factor

        - domain_base: 도메인별 기본 임계값 (과학 0.70, 기술 0.65, 일반 0.55 등)
        - ece_factor: ECE 이력 기반 보정 (기존 get_adaptive_threshold와 동일)
        - consistency_factor: 일관성이 낮을수록 임계값 상향 (1.0~1.3)
        - factual_factor: 사실 유효성이 낮을수록 임계값 상향 (1.0~1.4)

        Args:
            domain: 도메인 이름
            current_ece: 현재 배치 ECE (None이면 도메인 평균 사용)
            consistency_score: 일관성 점수 (0~1, None이면 미반영)
            factual_validity: 사실 유효성 (0~1, None이면 미반영)

        Returns:
            dict: {
                'final_threshold': float,  # 최종 임계값
                'domain_base': float,  # 도메인 기본값
                'ece_factor': float,
                'consistency_factor': float,
                'factual_factor': float,
                'adaptive_threshold': float,  # ECE 기반 적응형 임계값
            }
        """
        # 1. 도메인별 기본 임계값
        domain_base = self._domain_base_thresholds.get(
            domain, self.confidence_threshold
        )

        # 2. ECE 기반 적응형 임계값 (기존 로직 재사용)
        adaptive_threshold = self.get_adaptive_threshold(domain, current_ece)

        # ece_factor = adaptive_threshold / domain_base (도메인 베이스 대비 비율)
        if domain_base > 0:
            ece_factor = adaptive_threshold / domain_base
        else:
            ece_factor = 1.0

        # 3. 일관성 기반 팩터 (일관성이 낮을수록 임계값 상향)
        if consistency_score is not None:
            # consistency_score가 0.8 미만이면 팩터 적용
            consistency_factor = 1.0 + max(0.0, 0.8 - consistency_score) * self._consistency_weight
        else:
            consistency_factor = 1.0

        # 4. 사실 유효성 기반 팩터 (사실 유효성이 낮을수록 임계값 상향)
        if factual_validity is not None:
            # factual_validity가 0.5 미만이면 팩터 적용
            factual_factor = 1.0 + max(0.0, 0.5 - factual_validity) * self._factual_weight
        else:
            factual_factor = 1.0

        # 5. 최종 임계값 계산
        final_threshold = domain_base * ece_factor * consistency_factor * factual_factor
        # 범위 제한 (0.3~0.95)
        final_threshold = max(0.3, min(0.95, final_threshold))

        return {
            'final_threshold': round(final_threshold, 4),
            'domain_base': round(domain_base, 4),
            'ece_factor': round(ece_factor, 4),
            'consistency_factor': round(consistency_factor, 4),
            'factual_factor': round(factual_factor, 4),
            'adaptive_threshold': round(adaptive_threshold, 4),
        }

    # ------------------------------------------------------------------
    # Conformal Prediction 교정 데이터 로드
    # ------------------------------------------------------------------
    def load_conformal_calibration_set(
        self,
        filepath: str,
        domain: str | None = None,
    ) -> int:
        """Conformal Prediction 교정 세트를 로드한다.

        Args:
            filepath: 교정 세트 JSON 파일 경로
            domain: 특정 도메인만 로드할 때 사용

        Returns:
            int: 로드된 샘플 수
        """
        from brain_engine.unsupervised_evaluation_infrastructure import ConformalPredictor

        if self.conformal is None:
            self.conformal = ConformalPredictor(alpha=self._conformal_alpha)

        loaded = self.conformal.load_calibration_set_from_file(filepath, domain=domain)
        if loaded > 0:
            self.conformal.refit()
            self._conformal_fitted = True

        return loaded

    def load_human_annotation_data(self, filepath: str) -> int:
        """인간 주석 데이터를 파이프라인의 평가 인프라에 로드한다.

        Args:
            filepath: 인간 주석 데이터 JSON 파일 경로

        Returns:
            int: 로드된 항목 수
        """
        return self.infrastructure.load_human_annotation_data(filepath)

    # ------------------------------------------------------------------
    # 메인 평가 메서드
    # ------------------------------------------------------------------
    def evaluate_output(
        self,
        text: str,
        confidence: float,
        domain: str = '일반',
        entities: list[str] | None = None,
        outputs: list[dict] | None = None,
    ) -> GateResult:
        """단일 모델 출력을 평가하여 게이팅 결정을 내린다.

        Args:
            text: 모델 출력 텍스트
            confidence: 모델 원본 신뢰도 (0~1)
            domain: 도메인 이름
            entities: 추출된 개체 목록
            outputs: 다중 출력 후보 목록 (일관성 계산용)

        Returns:
            GateResult: 게이팅 결정 및 세부 평가 결과
        """
        import time

        t0 = time.perf_counter()
        self._total_evaluations += 1

        # 기본값 설정
        if entities is None:
            entities = []
        if outputs is None:
            outputs = [{"text": text, "confidence": confidence}]

        # 1. 비감독 평가 인프라 실행
        docs = [
            {
                "text": text,
                "confidence": confidence,
                "entities": entities,
                "outputs": outputs,
            }
        ]

        report = self.infrastructure.evaluate(
            docs,
            confidence_scores=[confidence],
            confidence_threshold=self.confidence_threshold,
            enable_selective_prediction=self.enable_selective_prediction,
        )

        # 보정 점수가 없으면 원본 신뢰도를 사용 (온도 스케일링 미적용 시)
        calibrated_confidence = (
            report.calibrated_confidence_scores[0]
            if report.calibrated_confidence_scores
            else confidence
        )

        selective = report.selective_prediction
        cwa = report.consistent_wrong_answer
        conformal = report.conformal_prediction

        # 1-5. 도메인 사실 검증 (사실적 정확성 확인)
        factual_check = self._fact_checker.check_factual_validity(text, domain)

        # 적응형 신뢰도 임계값 계산 (도메인별 ECE + 현재 배치 ECE 기반)
        current_ece = report.overall_confidence_accuracy_gap
        # ECE 이력 기록 (다음 평가의 적응형 임계값 계산에 사용)
        self._record_ece(domain, current_ece)

        # 사실 검증 결과에서 사실 유효성 추출
        factual_validity = (
            factual_check.get('factual_validity', 0.5) if factual_check else 0.5
        )

        # 일관성 점수 (ConsistentWrongAnswerResult의 consistency_ratio 사용)
        consistency_score = (
            cwa.consistency_ratio if cwa and cwa.is_detected else None
        )

        # 다층 임계값 계산 (도메인 기본값 × ECE × 일관성 × 사실 유효성)
        threshold_info = self.get_multi_factor_threshold(
            domain=domain,
            current_ece=current_ece,
            consistency_score=consistency_score,
            factual_validity=factual_validity,
        )
        effective_threshold = threshold_info['final_threshold']

        # 2. 게이팅 결정 로직
        decision = GateDecision.ACCEPT
        reasons: list[str] = []

        # 2-1. 신뢰도 임계값 게이팅 (선택적 예측)
        if self.enable_selective_prediction and selective is not None:
            if selective.rejection_rate > 0:
                # 신뢰도가 임계값 미만 → 거부 또는 보류
                if calibrated_confidence < effective_threshold * 0.5:
                    decision = GateDecision.REJECT
                    reasons.append(f"신뢰도 너무 낮음 (보정 후 {calibrated_confidence:.2f} < 임계값 {effective_threshold*0.5:.2f})")
                else:
                    decision = GateDecision.ABSTAIN
                    reasons.append(f"신뢰도 임계값 미달 (보정 후 {calibrated_confidence:.2f} < {effective_threshold:.2f}) [적응형]")
            elif selective.acceptance_rate < 0.3:
                decision = GateDecision.ABSTAIN
                reasons.append(f"수용률 낮음 ({selective.acceptance_rate:.0%})")

        # 2-2. 일관된 틀린 답 탐지
        # detect_consistent_wrong_answer 내부에서 이미 risk_score >= 0.5로 필터링하므로,
        # is_detected=True이면 항상 reject를 트리거
        if self.enable_consistent_wrong_answer and cwa is not None and cwa.is_detected:
            if decision == GateDecision.ACCEPT:
                decision = GateDecision.REJECT
            elif decision == GateDecision.ABSTAIN:
                decision = GateDecision.REJECT  # 탐지되면 보류도 거부로 상향
            reasons.append(f"일관된 틀린 답 의심 (위험도={cwa.risk_score:.2f})")

        # 2-3. 분포 시프트 탐지 (Conformal Prediction)
        if self.enable_conformal_prediction and conformal is not None and conformal.shift_detected:
            if decision == GateDecision.ACCEPT:
                decision = GateDecision.ABSTAIN
            elif decision == GateDecision.ABSTAIN:
                decision = GateDecision.REJECT
            reasons.append(f"분포 시프트 감지 (점수={conformal.distribution_shift_score:.2f})")

        # 2-4. ECE 기반 추가 경고 (reject가 아닌 abstain으로만)
        if report.overall_confidence_accuracy_gap > 0.3:
            if decision == GateDecision.ACCEPT:
                decision = GateDecision.ABSTAIN
            reasons.append(f"신뢰도-정확도 격차 큼 (ECE={report.overall_confidence_accuracy_gap:.2f})")

        # 2-5. 사실적 정확성 검증 (도메인 참조 사실 대비)
        if factual_check.get('is_contradicted', False):
            # 부정 사실과 유사하면 사실 오류 → 거부
            if decision == GateDecision.ACCEPT:
                decision = GateDecision.REJECT
            elif decision == GateDecision.ABSTAIN:
                decision = GateDecision.REJECT
            reasons.append(
                f"사실 오류 의심 (부정 사실 유사도={factual_check.get('max_negative_similarity', 0):.2f})"
            )
        elif factual_check.get('factual_validity', 0.5) < 0.45:
            # 참조 사실과 너무 멀면 불확실 → 보류
            if decision == GateDecision.ACCEPT:
                decision = GateDecision.ABSTAIN
            reasons.append(
                f"사실 검증 불충분 (유효성={factual_check.get('factual_validity', 0):.2f})"
            )
        elif factual_check.get('matched_facts'):
            # 참조 사실과 일치하면 신뢰도 보강
            reasons.append(f"사실 검증 통과 (일치 사실={len(factual_check['matched_facts'])}개)")

        if not reasons:
            reasons.append("정상 출력 - 게이팅 통과")

        # 3. 통계 업데이트
        if decision == GateDecision.ACCEPT:
            self._accept_count += 1
        elif decision == GateDecision.ABSTAIN:
            self._abstain_count += 1
        else:
            self._reject_count += 1

        processing_time_ms = (time.perf_counter() - t0) * 1000

        return GateResult(
            decision=decision,
            confidence=confidence,
            calibrated_confidence=calibrated_confidence,
            threshold=effective_threshold,
            reason='; '.join(reasons),
            selective_prediction=selective,
            consistent_wrong_answer=cwa,
            conformal_prediction=conformal,
            factual_check=factual_check,
            domain=domain,
            processing_time_ms=processing_time_ms,
        )

    # ------------------------------------------------------------------
    # 다중 문서 배치 평가 (최적화)
    # ------------------------------------------------------------------
    def evaluate_batch(
        self,
        documents: list[dict],
        confidence_scores: list[float] | None = None,
        domain: str = '일반',
    ) -> list[GateResult]:
        """다중 문서를 한 번에 배치로 평가하여 게이팅 결정을 내린다.

        단일 문서 평가(evaluate_output)와 달리, 여러 문서를 동시에 평가하면
        일관성 비율과 ECE가 더 의미 있게 계산된다. 단일 문서 평가 시
        일관성 비율이 0에 가까워 ECE가 과대 산정되는 문제를 완화한다.

        배치 평가 최적화:
        - 한 번의 evaluate() 호출로 모든 문서 처리 (오버헤드 감소)
        - ConformalPredictor 학습 상태 재사용 (지연 초기화)
        - 배치 통계 일괄 업데이트

        Args:
            documents: 문서 목록. 각 문서는 dict이며 다음 키를 가질 수 있다:
                - 'text': 모델 출력 텍스트 (필수)
                - 'confidence': 모델 원본 신뢰도 (기본 0.5)
                - 'entities': 추출된 개체 목록 (기본 [])
                - 'outputs': 다중 출력 후보 목록 (기본 [{'text': text, 'confidence': confidence}])
            confidence_scores: 신뢰도 점수 목록 (documents의 'confidence' 키가 있으면 무시됨)
            domain: 도메인 이름 (모든 문서에 동일하게 적용)

        Returns:
            list[GateResult]: 각 문서별 게이팅 결과
        """
        import time

        t0 = time.perf_counter()
        n_docs = len(documents)
        if n_docs == 0:
            return []

        # 단일 문서 평가는 ECE가 과대 산정될 수 있는 알려진 한계가 있으므로,
        # 보수적으로 임계값을 상향 조정하여 무분별한 ACCEPT를 방지한다.
        self._single_doc_conservative = n_docs == 1

        # 기본값 설정 및 입력 정규화
        normalized_docs: list[dict] = []
        normalized_scores: list[float] = []
        for i, doc in enumerate(documents):
            text = doc.get('text', '')
            conf = doc.get('confidence', 0.5)
            if confidence_scores is not None and i < len(confidence_scores):
                conf = confidence_scores[i]
            entities = doc.get('entities', [])
            outputs = doc.get('outputs', [{'text': text, 'confidence': conf}])

            normalized_docs.append({
                'text': text,
                'confidence': conf,
                'entities': entities,
                'outputs': outputs,
            })
            normalized_scores.append(conf)

        # 1. 비감독 평가 인프라를 한 번에 실행 (배치 평가)
        # 단일 문서별로 evaluate()를 호출하는 것보다 오버헤드가 적고,
        # 일관성 비율과 ECE가 더 정확하게 계산된다.
        report = self.infrastructure.evaluate(
            normalized_docs,
            confidence_scores=normalized_scores,
            confidence_threshold=self.confidence_threshold,
            enable_selective_prediction=self.enable_selective_prediction,
        )

        # 2. 문서별 게이팅 결정
        results: list[GateResult] = []
        batch_time_ms = (time.perf_counter() - t0) * 1000
        per_doc_time_ms = batch_time_ms / n_docs

        # 보정 점수가 없으면 원본 신뢰도를 사용 (온도 스케일링 미적용 시)
        calibrated_scores = report.calibrated_confidence_scores or list(normalized_scores)
        selective = report.selective_prediction
        cwa = report.consistent_wrong_answer
        conformal = report.conformal_prediction

        for i, doc in enumerate(normalized_docs):
            confidence = normalized_scores[i]
            calibrated_confidence = calibrated_scores[i] if i < len(calibrated_scores) else confidence

            # 2-1. 신뢰도 임계값 게이팅 (선택적 예측)
            # 단일 문서 평가는 ECE 과대 산정 한계가 있으므로 보수적으로 ABSTAIN 처리.
            # 배치 평가(evaluate_batch, n_docs > 1)를 통해 정확한 문서를 ACCEPT할 수 있음.
            decision = GateDecision.ABSTAIN if n_docs == 1 else GateDecision.ACCEPT
            reasons: list[str] = []
            if n_docs == 1:
                reasons.append("단일 문서 보수적 보류 (ECE 과대 산정 한계)")

            if self.enable_selective_prediction and selective is not None:
                # 개별 신뢰도로 판단 (선택적 예측 결과는 전체 배치 기준)
                if calibrated_confidence < self.confidence_threshold * 0.5:
                    decision = GateDecision.REJECT
                    reasons.append(f"신뢰도 너무 낮음 (보정 후 {calibrated_confidence:.2f} < 임계값 {self.confidence_threshold*0.5:.2f})")
                elif calibrated_confidence < self.confidence_threshold:
                    decision = GateDecision.ABSTAIN
                    reasons.append(f"신뢰도 임계값 미달 (보정 후 {calibrated_confidence:.2f} < {self.confidence_threshold:.2f})")
                elif n_docs > 1 and selective.acceptance_rate < 0.3:
                    decision = GateDecision.ABSTAIN
                    reasons.append(f"수용률 낮음 ({selective.acceptance_rate:.0%})")

            # 2-2. 일관된 틀린 답 탐지 및 다층 임계값 계산
            # 배치 수준의 CWA 탐지 결과는 개별 문서에 자동으로 reject를 적용하지 않음.
            # 대신 CWA 탐지 시 신뢰도 임계값을 상향 조정하여 더 보수적으로 판단.
            doc_text = doc.get('text', '')
            doc_factual_check = self._fact_checker.check_factual_validity(doc_text, domain)
            doc_factual_validity = doc_factual_check.get('factual_validity', 0.5)

            # 일관성 점수
            doc_consistency_score = (
                cwa.consistency_ratio if cwa and cwa.is_detected else None
            )

            # 다층 임계값 계산
            batch_threshold_info = self.get_multi_factor_threshold(
                domain=domain,
                current_ece=report.overall_confidence_accuracy_gap,
                consistency_score=doc_consistency_score,
                factual_validity=doc_factual_validity,
            )
            effective_threshold = batch_threshold_info['final_threshold']

            if self.enable_consistent_wrong_answer and cwa is not None and cwa.is_detected:
                reasons.append(f"일관된 틀린 답 의심 (위험도={cwa.risk_score:.2f})")

            # 단일 문서 평가 보정: ECE 과대 산정 한계로 인해 보수적으로 임계값 상향
            if getattr(self, '_single_doc_conservative', False):
                effective_threshold = min(0.9, effective_threshold + 0.15)
                reasons.append(f"단일 문서 보수적 게이팅 (임계값 상향: {effective_threshold:.2f})")

            # 2-1 revisited: 신뢰도 임계값 게이팅 (수정된 임계값 사용)
            if self.enable_selective_prediction and selective is not None:
                if calibrated_confidence < effective_threshold * 0.5:
                    decision = GateDecision.REJECT
                    reasons.append(f"신뢰도 너무 낮음 (보정 후 {calibrated_confidence:.2f} < 임계값 {effective_threshold*0.5:.2f})")
                elif calibrated_confidence < effective_threshold:
                    if decision != GateDecision.REJECT:
                        decision = GateDecision.ABSTAIN
                        reasons.append(f"신뢰도 임계값 미달 (보정 후 {calibrated_confidence:.2f} < {effective_threshold:.2f})")
                elif n_docs > 1 and selective.acceptance_rate < 0.3:
                    if decision == GateDecision.ACCEPT:
                        decision = GateDecision.ABSTAIN
                        reasons.append(f"수용률 낮음 ({selective.acceptance_rate:.0%})")

            # 2-3. 분포 시프트 탐지 (Conformal Prediction)
            if self.enable_conformal_prediction and conformal is not None and conformal.shift_detected:
                if decision == GateDecision.ACCEPT:
                    decision = GateDecision.ABSTAIN
                elif decision == GateDecision.ABSTAIN:
                    decision = GateDecision.REJECT
                reasons.append(f"분포 시프트 감지 (점수={conformal.distribution_shift_score:.2f})")

            # 2-4. ECE 기반 추가 경고 (reject가 아닌 abstain으로만)
            if report.overall_confidence_accuracy_gap > 0.3:
                if decision == GateDecision.ACCEPT:
                    decision = GateDecision.ABSTAIN
                reasons.append(f"신뢰도-정확도 격차 큼 (ECE={report.overall_confidence_accuracy_gap:.2f})")

            # 2-5. 사실적 정확성 검증 (도메인 참조 사실 대비)
            doc_text = doc.get('text', '')
            factual_check = self._fact_checker.check_factual_validity(doc_text, domain)
            if factual_check.get('is_contradicted', False):
                if decision == GateDecision.ACCEPT:
                    decision = GateDecision.REJECT
                elif decision == GateDecision.ABSTAIN:
                    decision = GateDecision.REJECT
                reasons.append(
                    f"사실 오류 의심 (부정 사실 유사도={factual_check.get('max_negative_similarity', 0):.2f})"
                )
            elif factual_check.get('factual_validity', 0.5) < 0.45:
                if decision == GateDecision.ACCEPT:
                    decision = GateDecision.ABSTAIN
                reasons.append(
                    f"사실 검증 불충분 (유효성={factual_check.get('factual_validity', 0):.2f})"
                )
            elif factual_check.get('matched_facts'):
                reasons.append(f"사실 검증 통과 (일치 사실={len(factual_check['matched_facts'])}개)")

            if not reasons:
                reasons.append("정상 출력 - 게이팅 통과")

            # 단일 문서 최종 보정: ECE 과대 산정 한계로 인해 단일 문서는
            # 무조건 보류(ABSTAIN)하여 잘못된 출력을 사전 차단한다.
            # 정확한 문서는 배치 평가(n_docs > 1)를 통해 ACCEPT될 수 있음.
            if n_docs == 1 and decision == GateDecision.ACCEPT:
                decision = GateDecision.ABSTAIN
                reasons.append("단일 문서 최종 보류 (보수적 게이팅)")

            # 3. 통계 업데이트
            self._total_evaluations += 1
            if decision == GateDecision.ACCEPT:
                self._accept_count += 1
            elif decision == GateDecision.ABSTAIN:
                self._abstain_count += 1
            else:
                self._reject_count += 1

            results.append(GateResult(
                decision=decision,
                confidence=confidence,
                calibrated_confidence=calibrated_confidence,
                threshold=effective_threshold,
                reason='; '.join(reasons),
                selective_prediction=selective,
                consistent_wrong_answer=cwa,
                conformal_prediction=conformal,
                factual_check=factual_check,
                domain=domain,
                processing_time_ms=per_doc_time_ms,
            ))

        return results

    # ------------------------------------------------------------------
    # 통계 및 정보
    # ------------------------------------------------------------------
    def get_stats(self) -> dict:
        """파이프라인 처리 통계를 반환한다."""
        total = self._total_evaluations
        if total == 0:
            return {
                'total': 0,
                'accept_rate': 0.0,
                'abstain_rate': 0.0,
                'reject_rate': 0.0,
                'accept_count': 0,
                'abstain_count': 0,
                'reject_count': 0,
            }

        return {
            'total': total,
            'accept_rate': round(self._accept_count / total, 3),
            'abstain_rate': round(self._abstain_count / total, 3),
            'reject_rate': round(self._reject_count / total, 3),
            'accept_count': self._accept_count,
            'abstain_count': self._abstain_count,
            'reject_count': self._reject_count,
        }

    def reset_stats(self) -> None:
        """통계를 초기화한다."""
        self._total_evaluations = 0
        self._accept_count = 0
        self._abstain_count = 0
        self._reject_count = 0

    def get_human_annotation_info(self) -> dict:
        """인간 주석 데이터 정보를 반환한다."""
        return self.infrastructure.get_human_annotation_info()
