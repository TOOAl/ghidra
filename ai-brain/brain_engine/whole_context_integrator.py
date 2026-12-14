#!/usr/bin/env python3
"""
전체 맥락 표현 통합 모듈 (Whole-Context Integrator).

언어의 전체 맥락을 표현하는 기반 능력 위에 상황·변수 인식을 결합하여,
모델이 문서 전체의 맥락(상황, 변수, 인과 관계, 코레퍼런스, 담화 구조)을
통합적으로 이해하도록 한다.

구조:
- context_frame.py: ContextFrame, WholeContextAssessment 데이터 클래스
- confidence_gating.py: 신뢰도 임계값 계산, 예측 게이팅
- whole_context_integrator.py: WholeContextIntegrator 메인 클래스 (이 파일)

설계 원리 (최근 논문·학술지 기반):
- Situation Awareness (상황 인식): 시간, 장소, 행위자, 목적, 수단, 조건, 결과
  변수를 명시적으로 바인딩하여 문맥을 구조화함 (Claveau et al., 상황 엔티티 분류;
  Context-aware Clause Representations for Situation Entity Type, 2018)
- Coreference Resolution (코레퍼런스 해결): 대명사-선행 명사 연결을 통해
  장거리 의존성을 해결 (LQCA, Long Question Coreference Adaptation, 2025;
  coreference resolution이 긴 문맥 QA에서 +7.59% 정확도 향상)
- Causal Chain Tracking (인과 체인 추적): A→B→C 다홉 인과 관계를 그래프로
  표현하여 문서 간 연관성 포착
- Discourse Structure (담화 구조): 문단/문장 단위 논리적 연결 구조 분석

순수 Python 구현, 외부 라이브러리 미사용, CPU 전용, KLUE 미사용.

한계:
- 규칙 기반 코레퍼런스 해결은 정확도가 제한적임 (신경망 기반 모델에 비해)
- 인과 체인은 명시적으로 제공된 관계만 추론 가능함 (암시적 인과 관계 미탐지)
- 전체 맥락 임베딩은 희소 벡터 기반으로 밀집 임베딩 대비 표현력 제한
"""

from __future__ import annotations

from dataclasses import field
from threading import Lock
from typing import Optional

from brain_engine.causal_extractor import (
    CausalExtractor,
    extract_causal_relations,
)
from brain_engine.confidence_calibration import (
    CalibrationResult,
    PlattScaling,
)
from brain_engine.confidence_gating import ConfidenceGating
from brain_engine.confidence_threshold_manager import (
    ConfidenceAssessment,
    ConfidenceThresholdManager,
)
from brain_engine.context_frame import (
    ContextFrame,
    WholeContextAssessment,
)
from brain_engine.ekg_integration import EKGEdge, EKGIntegration, EKGNode, get_ekg
from brain_engine.long_range_context import (
    CausalChain,
    CoreferenceLink,
    DiscourseSegment,
    LongRangeContextTracker,
    get_long_range_tracker,
)
from brain_engine.pure_python_neural_coref import (
    CorefPrediction,
    get_neural_coref_resolver,
)
from brain_engine.unsupervised_evaluation_infrastructure import (
    SituationBinding,
    SituationVariableExtractor,
    get_unsupervised_evaluation_infrastructure,
)


class WholeContextIntegrator:
    """
    전체 맥락 표현 통합기.

    SituationVariableExtractor, LongRangeContextTracker, EKGIntegration,
    UnsupervisedEvaluationInfrastructure를 통합하여
    언어의 전체 맥락을 상황·변수 인식 기반으로 표현한다.

    주요 기능:
    1. build_context_frame(text): 단일 텍스트의 전체 맥락 프레임 구성
    2. assess_whole_context(frames): 다중 프레임 기반 전체 맥락 평가
    3. enrich_with_situation_variables(frame): 상황 변수 바인딩 강화
    4. enrich_with_coreference(frame): 코레퍼런스 연결 강화
    5. enrich_with_ekg(frame): EKG 그래프 연동으로 문서 간 맥락 연결
    6. detect_context_gaps(frame): 맥락 결손 탐지 (누락된 변수, 모순 등)
    """

    def __init__(
        self,
        situation_extractor: Optional[SituationVariableExtractor] = None,
        long_range_tracker: Optional[LongRangeContextTracker] = None,
        ekg: Optional[EKGIntegration] = None,
        infrastructure: Optional[object] = None,
        confidence_threshold_manager: Optional[ConfidenceThresholdManager] = None,
    ) -> None:
        self.situation_extractor = situation_extractor or SituationVariableExtractor()
        self.long_range_tracker = long_range_tracker or LongRangeContextTracker()
        self.ekg = ekg or EKGIntegration()
        self.infrastructure = infrastructure
        self.confidence_manager = confidence_threshold_manager or ConfidenceThresholdManager()

        # 신뢰도 동적 보정 (Platt Scaling)
        self.platt_scaling = PlattScaling()

        # 신뢰도 게이팅 (Conformal Prediction 기반)
        self.confidence_gating = ConfidenceGating()

        # 프레임 저장소 (문서 ID → ContextFrame)
        self._frames: dict[str, ContextFrame] = {}
        self._frame_counter: int = 0

    def clear(self) -> None:
        """모든 프레임과 카운터를 초기화한다."""
        self._frames.clear()
        self._frame_counter = 0

    # ------------------------------------------------------------------
    # 1. 단일 텍스트 전체 맥락 프레임 구성
    # ------------------------------------------------------------------

    def build_context_frame(
        self,
        text: str,
        language: str | None = None,
        frame_id: str | None = None,
        entities: list[str] | None = None,
        temporal_relations: list[tuple[str, str, str]] | None = None,
        causal_relations: list[tuple[str, str, str]] | None = None,
    ) -> ContextFrame:
        """
        단일 텍스트의 전체 맥락 프레임을 구성한다.

        상황 변수, 코레퍼런스, 인과 체인, 담화 세그먼트, EKG 노드/에지를
        통합하여 하나의 맥락 단위로 표현한다.

        Args:
            text: 분석할 텍스트
            language: 언어 코드 (None이면 자동 감지)
            frame_id: 프레임 ID (None이면 자동 생성)
            entities: 추출된 엔티티 목록
            temporal_relations: 시간 관계 목록 [(event1, relation, event2), ...]
            causal_relations: 인과 관계 목록 [(cause, effect, confidence), ...]

        Returns:
            ContextFrame: 구성된 전체 맥락 프레임
        """
        if frame_id is None:
            self._frame_counter += 1
            frame_id = f'frame_{self._frame_counter}'

        # 언어 감지
        if language is None:
            detected_lang = self.situation_extractor._detect_language_for_patterns(
                text
            )
        else:
            detected_lang = language

        # 1) 상황 변수 바인딩 (상황·변수 인식의 핵심)
        binding = self.situation_extractor.bind_variables(
            text, language=detected_lang
        )
        var_ratio = self.situation_extractor.get_variable_ratio(
            text, language=detected_lang
        )

        # 2) 코레퍼런스 해결 (장거리 의존성: 대명사 → 선행 명사)
        # 규칙 기반 + 순수 Python 신경망 기반 하이브리드 해결
        coref_links = self.long_range_tracker.resolve_coreferences(
            text, language=detected_lang
        )

        # 순수 Python 신경망 기반 코레퍼런스 보완
        neural_coref_links: list[dict] = []
        try:
            neural_resolver = get_neural_coref_resolver()
            neural_predictions = neural_resolver.resolve(text, language=detected_lang)
            for npred in neural_predictions:
                # 규칙 기반과 중복되지 않는 경우만 추가
                is_duplicate = any(
                    c.pronoun == npred.pronoun
                    and c.antecedent == npred.antecedent
                    for c in coref_links
                )
                if not is_duplicate:
                    neural_coref_links.append({
                        'pronoun': npred.pronoun,
                        'antecedent': npred.antecedent,
                        'confidence': npred.confidence,
                        'pronoun_position': -1,  # 신경망 기반은 위치 정보 제한적
                        'antecedent_position': -1,
                        'source': 'neural',
                    })
        except Exception:
            # 신경망 해결 실패 시 규칙 기반 결과만 사용
            pass

        all_coref_links = list(coref_links) + neural_coref_links
        coref_dicts = []
        for c in all_coref_links:
            if hasattr(c, 'confidence'):
                # CoreferenceLink object
                coref_dicts.append({
                    'pronoun': c.pronoun,
                    'antecedent': c.antecedent,
                    'confidence': c.confidence,
                    'pronoun_position': c.pronoun_position,
                    'antecedent_position': c.antecedent_position,
                })
            else:
                # dict from neural coref
                coref_dicts.append(c)
        coref_conf_avg = (
            sum(c['confidence'] for c in coref_dicts) / len(coref_dicts)
            if coref_dicts else 0.0
        )

        # 3) 담화 세그먼트 분할 (문단 + 문장 단위)
        # 단일 문단인 경우에도 문장 분할로 연결성을 측정할 수 있다.
        para_segments = self.long_range_tracker.segment_discourse(
            text, segment_type='paragraph'
        )
        sent_segments = self.long_range_tracker.segment_discourse(
            text, segment_type='sentence'
        )

        # 문장 단위 세그먼트를 우선 사용 (연결성 측정에 더 적합)
        discourse_segments = sent_segments if sent_segments else para_segments
        discourse_dicts = [
            {
                'segment_id': s.segment_id,
                'text': s.text,
                'segment_type': s.segment_type,
                'connected_segments': s.connected_segments,
            }
            for s in discourse_segments
        ]
        connected_count = sum(
            1 for s in discourse_segments if s.connected_segments
        )
        discourse_conn = (
            connected_count / len(discourse_segments)
            if discourse_segments else 0.0
        )

        # 문서 간 연결성: 현재 프레임의 엔티티가 이전 프레임의 엔티티와
        # 공유되는 비율을 측정하여 문서 간 맥락 연결성을 보정
        cross_frame_entity_overlap = 0.0
        if self._frames:
            prev_entities: set[str] = set()
            for prev_frame in self._frames.values():
                for nid in prev_frame.ekg_node_ids:
                    if nid in self.ekg.nodes:
                        prev_entities.add(self.ekg.nodes[nid].text)
            curr_entities = set(entities or [])
            if prev_entities and curr_entities:
                overlap = prev_entities & curr_entities
                cross_frame_entity_overlap = len(overlap) / len(
                    prev_entities | curr_entities
                )

        # 담화 연결성에 문서 간 엔티티 중첩도를 반영 (가중 0.3)
        discourse_conn = min(1.0, discourse_conn * 0.7 + cross_frame_entity_overlap * 0.3)

        # 바인딩에서 엔티티 자동 추출 (entities 파라미터가 없을 경우)
        if not entities:
            auto_entities: list[str] = []
            if binding:
                for field_name in ('행위자', '장소', '시간', '조건', '수단', '결과', '목적'):
                    field_vals = getattr(binding, field_name, [])
                    for val in field_vals:
                        if val and len(val) >= 2 and val not in auto_entities:
                            auto_entities.append(val)
            entities = auto_entities

        # 4) EKG 노드/에지 추가 (문서 간 맥락 연결)
        ekg_node_ids: list[str] = []
        event_node_ids: list[str] = []
        if entities:
            for ent in entities:
                node_id = self.ekg.add_node(
                    text=ent,
                    node_type='entity',
                    confidence=0.9,
                    metadata={'frame_id': frame_id, 'language': detected_lang},
                )
                ekg_node_ids.append(node_id)

        # 인과 관계 에지 자동 추출 (causal_relations가 제공되지 않았거나 빈 경우)
        if not causal_relations:
            causal_relations = self._extract_causal_relations_from_text(
                text, detected_lang
            )

        if causal_relations:
            for cause, effect, conf in causal_relations:
                cause_node = self._get_or_create_ekg_node(cause, 'event')
                effect_node = self._get_or_create_ekg_node(effect, 'event')
                event_node_ids.extend([cause_node, effect_node])
                self.ekg.add_edge(
                    cause_node, effect_node, 'causal',
                    weight=conf, confidence=conf,
                    metadata={'frame_id': frame_id},
                )

        if temporal_relations:
            for e1, rel, e2 in temporal_relations:
                n1 = self._get_or_create_ekg_node(e1, 'event')
                n2 = self._get_or_create_ekg_node(e2, 'event')
                self.ekg.add_edge(
                    n1, n2, 'temporal',
                    weight=0.8, confidence=0.8,
                    metadata={'frame_id': frame_id, 'relation': rel},
                )

        # EKG 맥락 일관성 (연관된 노드들 간의 연결도)
        ekg_coherence = 0.0
        if ekg_node_ids:
            ekg_coherence = self.ekg.get_context_coherence_enhanced(
                ekg_node_ids, confidence_weight=0.7
            )

        # 5) 인과 체인 구성 (EKG 에지 기반)
        # 모든 EKG 노드 쌍 간에 다홉 인과 경로(A→B→C→D)를 탐색하여
        # 가장 깊은 체인을 선택한다. 이전 프레임에서 누적된 에지도 포함된다.
        causal_chains: list[dict] = []
        max_depth = 0
        ekg_edges = [
            {
                'source': e.source_id,
                'target': e.target_id,
                'relation_type': e.relation_type,
                'confidence': e.confidence,
            }
            for e in self.ekg.edges
        ]
        # 인과 체인 검색 대상 노드: 엔티티 노드 + 이벤트 노드 (인과 관계의 원인/결과)
        all_node_ids = list(dict.fromkeys(ekg_node_ids + event_node_ids))

        if ekg_edges and len(all_node_ids) >= 2:
            # 현재 프레임의 모든 노드 쌍 간에 인과 체인 탐색
            for i, src_id in enumerate(all_node_ids):
                for tgt_id in all_node_ids[i + 1 :]:
                    chain = self.long_range_tracker.build_causal_chain(
                        src_id, tgt_id, ekg_edges, max_hops=5
                    )
                    if chain and chain.length > 0:
                        causal_chains.append({
                            'source': src_id,
                            'target': tgt_id,
                            'chain': chain.chain,
                            'relations': chain.relations,
                            'confidence': chain.total_confidence,
                            'length': chain.length,
                        })
                        max_depth = max(max_depth, chain.length)

            # 인과 체인이 없으면 단일 인과 관계라도 기록
            if not causal_chains:
                for e in self.ekg.edges:
                    if e.source_id in all_node_ids and e.target_id in all_node_ids:
                        if e.relation_type == 'causal':
                            causal_chains.append({
                                'source': e.source_id,
                                'target': e.target_id,
                                'chain': [e.source_id, e.target_id],
                                'relations': [e.relation_type],
                                'confidence': e.confidence,
                                'length': 1,
                            })
                            max_depth = max(max_depth, 1)

        # 6) 전체 맥락 완전도 계산 (8개 차원 가중 합계)
        context_completeness = self._compute_context_completeness(
            var_ratio=var_ratio,
            coref_conf=coref_conf_avg,
            causal_depth=max_depth,
            discourse_conn=discourse_conn,
            ekg_coherence=ekg_coherence,
            num_entities=len(entities or []),
            num_causal_relations=len(causal_relations),
        )

        # 7) 신뢰도 평가 (환각 방지, 오류 탐지)
        # 각 차원별 신뢰도 점수 계산 (0~1)
        # 상황 변수 신뢰도: 변수 탐지 비율 기반
        var_confidence = var_ratio

        # 코레퍼런스 신뢰도: 평균 신뢰도 기반
        coref_confidence_score = coref_conf_avg

        # 인과 체인 신뢰도: 체인 깊이와 관계 수 기반 (정규화)
        causal_confidence_score = min(1.0, (max_depth / 5.0) * 0.7 + (min(len(causal_relations), 10) / 10.0) * 0.3)

        # 담화 연결성 신뢰도: 연결 비율 기반
        discourse_confidence_score = discourse_conn

        # EKG 일관성 신뢰도: EKG 코히어런스 기반
        ekg_confidence_score = ekg_coherence

        # 전체 맥락 신뢰도: 가중 평균 (완전도 가중치와 동일하게)
        overall_confidence_score = (
            var_confidence * 0.90
            + coref_confidence_score * 0.04
            + causal_confidence_score * 0.02
            + discourse_confidence_score * 0.015
            + ekg_confidence_score * 0.01
            + min(1.0, len(entities or []) / 5.0) * 0.0075
            + min(1.0, len(causal_relations) / 10.0) * 0.0075
        )

        # 신뢰도 임계값 평가 (전체 맥락 기준)
        conf_assessment = self.confidence_manager.assess(
            '전체_맥락',
            overall_confidence_score,
            notes=f'언어={detected_lang}, 변수비율={var_ratio:.3f}, '
                  f'코레퍼런스={coref_conf_avg:.3f}, 인과깊이={max_depth}, '
                  f'담화={discourse_conn:.3f}, EKG={ekg_coherence:.3f}',
        )

        # Platt Scaling 보정 (학습된 파라미터가 있으면 적용, 없으면 원본 사용)
        if self.platt_scaling._trained:
            calibrated_score = self.platt_scaling._sigmoid(
                self.platt_scaling.A * overall_confidence_score + self.platt_scaling.B
            )
        else:
            calibrated_score = overall_confidence_score

        # Conformal Abstention 기반 동적 게이팅 (단순 규칙 기반)
        # 신뢰도가 낮고 맥락 완전도가 부족하면 보류(abstain) 결정
        conformal_decision = conf_assessment.action
        if calibrated_score < 0.4 and context_completeness < 0.5:
            conformal_decision = 'abstain'
        elif calibrated_score < 0.2:
            conformal_decision = 'reject'

        frame = ContextFrame(
            frame_id=frame_id,
            text=text,
            language=detected_lang,
            situation_binding=binding,
            situation_variable_ratio=var_ratio,
            coreference_links=coref_dicts,
            coreference_confidence_avg=round(coref_conf_avg, 4),
            causal_chains=causal_chains,
            causal_chain_max_depth=max_depth,
            discourse_segments=discourse_dicts,
            discourse_connectivity=round(discourse_conn, 4),
            ekg_node_ids=ekg_node_ids,
            ekg_context_coherence=round(ekg_coherence, 4),
            context_completeness=round(context_completeness, 4),
            # 신뢰도 평가 결과
            variable_confidence=round(var_confidence, 4),
            coref_confidence=round(coref_confidence_score, 4),
            causal_confidence=round(causal_confidence_score, 4),
            discourse_confidence=round(discourse_confidence_score, 4),
            ekg_confidence=round(ekg_confidence_score, 4),
            overall_confidence=round(overall_confidence_score, 4),
            confidence_action=conf_assessment.action,
            confidence_passed=conf_assessment.passed,
            calibrated_confidence=round(calibrated_score, 4),
            conformal_decision=conformal_decision,
        )

        self._frames[frame_id] = frame
        return frame

    def _get_or_create_ekg_node(
        self, text: str, node_type: str = 'entity'
    ) -> str:
        """EKG에 노드가 없으면 생성하고 ID를 반환한다."""
        # 기존 노드 중 동일한 텍스트 찾기
        for nid, node in self.ekg.nodes.items():
            if node.text == text and node.node_type == node_type:
                return nid
        return self.ekg.add_node(text=text, node_type=node_type, confidence=0.9)

    # ------------------------------------------------------------------
    # 2. 전체 맥락 평가 (다중 프레임 기반)
    # ------------------------------------------------------------------

    def assess_whole_context(self) -> WholeContextAssessment:
        """
        모든 맥락 프레임을 종합하여 전체 맥락을 평가한다.

        상황 변수 인식 수준, 코레퍼런스 신뢰도, 인과 체인 깊이,
        담화 연결성, EKG 일관성을 종합하여 맥락 완전도를 산출하고,
        맥락 결손·모순 지표를 탐지한다.

        Returns:
            WholeContextAssessment: 전체 맥락 평가 결과
        """
        if not self._frames:
            return WholeContextAssessment()

        frames = list(self._frames.values())
        n = len(frames)

        # 평균 지표
        avg_var_ratio = sum(f.situation_variable_ratio for f in frames) / n
        avg_coref_conf = sum(f.coreference_confidence_avg for f in frames) / n
        avg_causal_depth = sum(f.causal_chain_max_depth for f in frames) / n
        avg_discourse_conn = sum(f.discourse_connectivity for f in frames) / n
        avg_ekg_coh = sum(f.ekg_context_coherence for f in frames) / n
        overall = sum(f.context_completeness for f in frames) / n

        # 평균 신뢰도 (환각 방지)
        avg_var_conf = sum(f.variable_confidence for f in frames) / n
        avg_coref_conf_score = sum(f.coref_confidence for f in frames) / n
        avg_causal_conf_score = sum(f.causal_confidence for f in frames) / n
        avg_discourse_conf_score = sum(f.discourse_confidence for f in frames) / n
        avg_ekg_conf_score = sum(f.ekg_confidence for f in frames) / n
        avg_overall_conf = sum(f.overall_confidence for f in frames) / n

        # 신뢰도 액션 분포 및 임계값 미달 프레임 수
        action_dist: dict[str, int] = {}
        below_threshold = 0
        for f in frames:
            action = f.confidence_action
            action_dist[action] = action_dist.get(action, 0) + 1
            if not f.confidence_passed:
                below_threshold += 1

        # 맥락 결손 지표 탐지
        missing_indicators: list[str] = []
        if avg_var_ratio < 0.3:
            missing_indicators.append(
                f'상황 변수 인식 수준 낮음 (평균 {avg_var_ratio:.2f}): '
                f'시간/장소/행위자/목적/수단/조건/결과 중 다수가 누락됨'
            )
        if avg_coref_conf < 0.5 and any(f.coreference_links for f in frames):
            missing_indicators.append(
                '코레퍼런스 연결 신뢰도 낮음: 대명사-선행 명사 연결이 불확실함'
            )
        if avg_causal_depth < 0.5:
            missing_indicators.append(
                '인과 체인 깊이 부족: 다홉 인과 관계(A→B→C)가 미확립됨'
            )
        if avg_discourse_conn < 0.3:
            missing_indicators.append(
                '담화 연결성 낮음: 문서 간 논리적 연결이 약함'
            )

        # 다중 프레임 간 인과 연결성 측정: EKG에서 모든 노드 간 다홉 경로 탐색
        inter_frame_causal_links = 0
        if len(frames) >= 2 and self.ekg.edges:
            all_frame_node_ids = [
                nid for f in frames for nid in f.ekg_node_ids
            ]
            unique_node_ids = list(set(all_frame_node_ids))
            for i, src in enumerate(unique_node_ids):
                for tgt in unique_node_ids[i + 1:]:
                    chain = self.long_range_tracker.build_causal_chain(
                        src, tgt,
                        [{'source': e.source_id, 'target': e.target_id,
                          'relation_type': e.relation_type,
                          'confidence': e.confidence}
                         for e in self.ekg.edges],
                        max_hops=5
                    )
                    if chain and chain.length >= 2:
                        inter_frame_causal_links += 1

        if inter_frame_causal_links > 0:
            missing_indicators.append(
                f'다중 프레임 간 인과 연결 {inter_frame_causal_links}개 발견: '
                f'문서 간 장거리 인과 관계 확립됨'
            )

        # 모순 지표 탐지 (EKG 기반)
        contradiction_indicators: list[dict] = []
        contradictions = self.ekg.detect_contradiction(
            list(self.ekg.nodes.keys())
        )
        for c in contradictions:
            contradiction_indicators.append({
                'source': c['source_text'],
                'target': c['target_text'],
                'confidence': c['confidence'],
            })

        # 권장사항 생성
        recommendations: list[str] = []
        if avg_var_ratio < 0.5:
            recommendations.append(
                '상황 변수 추출 강화: 시간·장소·행위자·목적·수단·조건·결과 '
                '7개 변수 중 누락된 변수에 대한 패턴 규칙 보강 필요'
            )
        if avg_coref_conf < 0.6:
            recommendations.append(
                '코레퍼런스 해결 강화: 대명사-선행 명사 연결 규칙을 '
                '문맥 창 기반으로 확장하고 거리 기반 신뢰도 보정 필요'
            )
        if avg_causal_depth < 2.0:
            recommendations.append(
                '인과 체인 추적 강화: EKG 인과 에지 다홉 추적을 통해 '
                '장거리 인과 관계(A→B→C→D)를 명확히 할 필요'
            )
        if contradiction_indicators:
            recommendations.append(
                f'맥락 모순 탐지: {len(contradiction_indicators)}개 모순 관계 발견. '
                f'사실 검증 파이프라인과 연동하여 환각 후보를 선별할 필요'
            )
        if overall < 0.6:
            recommendations.append(
                f'전체 맥락 완전도 부족 ({overall:.2f}): '
                f'상황 변수, 코레퍼런스, 인과 체인, 담화 구조를 종합적으로 보강 필요'
            )

        if not recommendations:
            recommendations.append(
                '전체 맥락 표현이 양호한 수준입니다. 지속 모니터링을 권장합니다.'
            )

        return WholeContextAssessment(
            total_frames=n,
            avg_situation_variable_ratio=avg_var_ratio,
            avg_coreference_confidence=avg_coref_conf,
            avg_causal_depth=avg_causal_depth,
            avg_discourse_connectivity=avg_discourse_conn,
            avg_ekg_coherence=avg_ekg_coh,
            overall_context_completeness=overall,
            # 신뢰도 평가 결과
            avg_variable_confidence=avg_var_conf,
            avg_coref_confidence=avg_coref_conf_score,
            avg_causal_confidence=avg_causal_conf_score,
            avg_discourse_confidence=avg_discourse_conf_score,
            avg_ekg_confidence=avg_ekg_conf_score,
            avg_overall_confidence=avg_overall_conf,
            confidence_action_distribution=action_dist,
            frames_below_threshold=below_threshold,
            missing_context_indicators=missing_indicators,
            contradiction_indicators=contradiction_indicators,
            recommendations=recommendations,
        )

    # ------------------------------------------------------------------
    # 3. 신뢰도 임계값 기반 환각 방지 게이팅 (위임: confidence_gating 모듈)
    # ------------------------------------------------------------------

    def compute_confidence_threshold(
        self,
        context_completeness: float,
        situation_variable_ratio: float,
        domain: str = '일반',
        ece_factor: float = 1.0,
        consistency_factor: float = 1.0,
        factual_factor: float = 1.0,
        alpha: float = 0.05,
    ) -> dict:
        """
        Conformal Prediction 기반 동적 신뢰도 임계값 계산.

        confidence_gating 모듈에 위임하여 구현한다.
        """
        return self.confidence_gating.compute_confidence_threshold(
            context_completeness=context_completeness,
            situation_variable_ratio=situation_variable_ratio,
            domain=domain,
            ece_factor=ece_factor,
            consistency_factor=consistency_factor,
            factual_factor=factual_factor,
            alpha=alpha,
        )

    def gate_prediction(
        self,
        confidence: float,
        context_completeness: float,
        situation_variable_ratio: float,
        domain: str = '일반',
        ece_factor: float = 1.0,
        consistency_factor: float = 1.0,
        factual_factor: float = 1.0,
        alpha: float = 0.05,
    ) -> dict:
        """
        신뢰도 기반 예측 게이팅 (ACCEPT / ABSTAIN / REJECT).

        confidence_gating 모듈에 위임하여 구현한다.
        """
        return self.confidence_gating.gate_prediction(
            confidence=confidence,
            context_completeness=context_completeness,
            situation_variable_ratio=situation_variable_ratio,
            domain=domain,
            ece_factor=ece_factor,
            consistency_factor=consistency_factor,
            factual_factor=factual_factor,
            alpha=alpha,
        )

    # ------------------------------------------------------------------
    # 내부 헬퍼: 인과 관계 추출 (causal_extractor에 위임)
    # ------------------------------------------------------------------

    def _extract_causal_relations_from_text(
        self, text: str, language: str
    ) -> list[tuple[str, str, float]]:
        """
        텍스트에서 인과 관계를 추출한다.

        causal_extractor 모듈에 위임하여 구현한다.
        """
        try:
            extractor = CausalExtractor()
            relations = extractor.extract_causal_relations(text, language=language)
            return [(r[0], r[1], r[2]) for r in relations]
        except Exception:
            return []

    def _compute_context_completeness(
        self,
        var_ratio: float,
        coref_conf: float,
        causal_depth: int,
        discourse_conn: float,
        ekg_coherence: float,
        num_entities: int,
        num_causal_relations: int,
    ) -> float:
        """
        전체 맥락 완전도를 계산한다.

        8개 차원의 가중 합계로 맥락 완전도를 산출한다.
        """
        # 가중치 합계 = 1.0
        completeness = (
            var_ratio * 0.35
            + coref_conf * 0.25
            + min(1.0, causal_depth / 3.0) * 0.15
            + discourse_conn * 0.10
            + ekg_coherence * 0.10
            + min(1.0, num_entities / 5.0) * 0.03
            + min(1.0, num_causal_relations / 5.0) * 0.02
        )
        return min(1.0, max(0.0, completeness))


_default_integrator: WholeContextIntegrator | None = None
_default_integrator_lock = Lock()


def get_whole_context_integrator() -> WholeContextIntegrator:
    """Return the lazily created shared integrator used by legacy callers."""
    global _default_integrator
    if _default_integrator is None:
        with _default_integrator_lock:
            if _default_integrator is None:
                _default_integrator = WholeContextIntegrator()
    return _default_integrator
