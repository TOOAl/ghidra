"""
인지 사이클 엔진 (Cognitive Cycle Engine)

두뇌의 인지 사이클 8단계를 순차적으로 실행하는 엔진입니다.

인지 사이클 단계:
  1. 문제 인식 (Problem Recognition)      → problem
  2. 해결 방법 분석 (Solution Analysis)  → solution
  3. 프로세스 설계 (Process Design)      → process
  4. 데이터 수집 (Data Collection)       → data_source
  5. 분석 (Analysis)                     → analysis
  6. 모순 분석 (Contradiction Analysis)  → contradiction
  7. 모순 해결 (Contradiction Resolution)→ resolution
  8. 결과 분석 (Result Analysis)         → result

각 단계는 지식 조각(KnowledgeFragment)을 생성하고, 다음 단계로 전달합니다.
순수 Python/PyTorch 구현, Hugging Face 외부 의존 없음.
"""

from __future__ import annotations

import time
import uuid
from dataclasses import dataclass, field
from typing import Any, Optional

import torch

from brain_engine.config_loader import ConfigLoader
from brain_engine.extractor import RuleBasedExtractor, NeuralRuleGeneralizer
from brain_engine.kb_manager import KnowledgeBaseManager
from brain_engine.quantized_knowledge_base import (
    CognitiveKnowledgeBase,
    KnowledgeFragment,
    SearchResult,
)
from brain_engine.static_verifier import StaticVerificationLayer, verify_extraction


# ---------------------------------------------------------------------------
# 단계별 결과 데이터 클래스
# ---------------------------------------------------------------------------


@dataclass
class StageResult:
    """단일 인지 사이클 단계의 실행 결과."""

    stage_name: str
    stage_type: str  # "problem", "solution", "process", "data_source", ...
    fragment_ids: list[str] = field(default_factory=list)
    extracted_entities: dict[str, tuple[Optional[str], float]] = field(
        default_factory=dict
    )
    search_results: list[SearchResult] = field(default_factory=list)
    confidence: float = 0.0
    reasoning: str = ""
    metadata: dict[str, Any] = field(default_factory=dict)
    timestamp: float = field(default_factory=time.time)


@dataclass
class CycleResult:
    """전체 인지 사이클 실행 결과."""

    problem_text: str
    lang: str
    cycle_id: str
    stages: list[StageResult] = field(default_factory=list)
    final_result: Optional[str] = None
    final_confidence: float = 0.0
    total_time_ms: float = 0.0
    success: bool = False
    error_message: Optional[str] = None


# ---------------------------------------------------------------------------
# 단계 베이스 클래스
# ---------------------------------------------------------------------------


class CycleStage:
    """인지 사이클 단계의 베이스 클래스."""

    def __init__(
        self,
        kb: CognitiveKnowledgeBase,
        extractor: Optional[RuleBasedExtractor] = None,
        generalizer: Optional[NeuralRuleGeneralizer] = None,
        verifier: Optional[StaticVerificationLayer] = None,
        lang: str = "ko",
        stage_name: str = "",
        stage_type: str = "",
    ) -> None:
        self.stage_name = stage_name
        self.stage_type = stage_type
        self.kb = kb
        self.extractor = extractor
        self.generalizer = generalizer
        self.verifier = verifier
        self.lang = lang

    def run(
        self,
        input_text: str,
        context: dict[str, Any],
    ) -> StageResult:
        """단계를 실행하고 결과를 반환."""
        raise NotImplementedError

    def _add_fragment(
        self,
        content: str,
        confidence: float = 0.8,
        tags: Optional[set[str]] = None,
        source_text: Optional[str] = None,
        contradicts: Optional[list[str]] = None,
        resolved_by: Optional[str] = None,
        delegated_to: Optional[str] = None,
    ) -> str:
        """지식 조각을 KB에 추가하고 fragment_id를 반환."""
        frag_id = f"frag_{uuid.uuid4().hex[:8]}"
        fragment = KnowledgeFragment(
            id=frag_id,
            type=self.stage_type,
            content=content,
            confidence=confidence,
            source="internal",
            tags=tags or set(),
            contradicts=contradicts or [],
            resolved_by=resolved_by,
            delegated_to=delegated_to,
        )
        self.kb.add_fragment(fragment, source_text=source_text or input_text)
        return frag_id


# ---------------------------------------------------------------------------
# 1단계: 문제 인식 (Problem Recognition)
# ---------------------------------------------------------------------------


class ProblemRecognitionStage(CycleStage):
    """입력 텍스트를 분석해 문제가 무엇인지 인식하고 핵심 엔티티를 추출합니다."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, stage_name="문제 인식", stage_type="problem", **kwargs)

    def run(self, input_text: str, context: dict[str, Any]) -> StageResult:
        # 설정에서 단계별 기본 신뢰도 로드
        defaults = getattr(self, "_stage_conf_defaults", {})
        problem_conf = float(defaults.get("문제 인식", 0.9))

        # 규칙 기반 추출기로 명시적 변수 추출
        entities: dict[str, tuple[Optional[str], float]] = {}
        if self.extractor is not None:
            raw = self.extractor.extract(input_text, self.lang, apply_verification=True)
            if self.verifier is not None:
                verified = verify_extraction(
                    raw, input_text, self.lang, self.verifier
                )
                entities = {
                    k: (v[0], v[1]) for k, v in verified.items() if v[0] is not None
                }
            else:
                entities = {k: v for k, v in raw.items() if v[0] is not None}

        # 문제 인식 키워드 확인
        problem_keywords = ["문제", "이슈", "장애", "오류", "갈등", "모순", "개선", "해결"]
        has_problem_keyword = any(kw in input_text for kw in problem_keywords)

        # 지식 조각 생성
        entity_summary = ", ".join(
            f"{k}={v}" for k, (v, c) in entities.items()
        )
        content = f"문제 인식: {input_text} | 추출된 엔티티: {entity_summary}"
        frag_id = self._add_fragment(
            content=content,
            confidence=problem_conf if entities or has_problem_keyword else 0.5,
            tags={"문제 인식", "문제", self.lang, *entities.keys()},
            source_text=input_text,
        )

        reasoning = (
            f"입력 텍스트에서 {len(entities)}개 엔티티를 추출했습니다. "
            f"문제 키워드 감지: {has_problem_keyword}"
        )

        return StageResult(
            stage_name=self.stage_name,
            stage_type=self.stage_type,
            fragment_ids=[frag_id],
            extracted_entities=entities,
            confidence=problem_conf if entities else 0.4,
            reasoning=reasoning,
            metadata={"has_problem_keyword": has_problem_keyword},
        )


# ---------------------------------------------------------------------------
# 2단계: 해결 방법 분석 (Solution Analysis)
# ---------------------------------------------------------------------------


class SolutionAnalysisStage(CycleStage):
    """인식된 문제를 바탕으로 해결 방법 후보를 생성합니다."""

    def __init__(self, *args, **kwargs):
        super().__init__(
            *args, stage_name="해결 방법 분석", stage_type="solution", **kwargs
        )

    def run(self, input_text: str, context: dict[str, Any]) -> StageResult:
        prev_stage = context.get("previous_stage_result")
        entities = prev_stage.extracted_entities if prev_stage else {}

        # KB에서 유사한 문제/해결책 검색
        search_results: list[SearchResult] = []
        if self.kb is not None:
            search_results = self.kb.search(input_text, top_k=5, min_confidence=0.3)

        # 신경망 일반화기로 미지 표현에 대한 해결책 후보 생성
        solution_candidates: list[tuple[str, float, bool]] = []
        if self.generalizer is not None:
            for var_name in ["해결", "방법", "방안"]:
                val, conf, found = self.generalizer.generalize_lookup(
                    input_text, var_name, self.lang
                )
                if found and val is not None:
                    solution_candidates.append((val, conf, True))

        # KB 검색 결과에서 해결책 유사 항목 추출
        kb_solutions = [
            (r.value, r.confidence, False)
            for r in search_results
            if r.fragment_type == "solution"
        ]

        # 모든 후보 통합
        all_candidates = solution_candidates + kb_solutions
        all_candidates.sort(key=lambda x: x[1], reverse=True)
        top_candidates = all_candidates[:3]

        # 지식 조각 생성
        solution_summary = "; ".join(
            f"{val}({conf:.2f})" for val, conf, _ in top_candidates
        )
        content = f"해결 방법 분석: 입력='{input_text}' | 후보={solution_summary}"
        frag_id = self._add_fragment(
            content=content,
            confidence=top_candidates[0][1] if top_candidates else 0.3,
            tags={"해결 방법 분석", "해결", self.lang},
            source_text=input_text,
        )

        reasoning = (
            f"해결책 후보 {len(top_candidates)}개를 생성했습니다. "
            f"KB에서 {len(kb_solutions)}개, 일반화기에서 {len(solution_candidates)}개 발견."
        )

        return StageResult(
            stage_name=self.stage_name,
            stage_type=self.stage_type,
            fragment_ids=[frag_id],
            search_results=search_results,
            confidence=top_candidates[0][1] if top_candidates else 0.3,
            reasoning=reasoning,
            metadata={
                "solution_candidates": top_candidates,
                "kb_solutions_count": len(kb_solutions),
            },
        )


# ---------------------------------------------------------------------------
# 3단계: 프로세스 설계 (Process Design)
# ---------------------------------------------------------------------------


class ProcessDesignStage(CycleStage):
    """선택된 해결 방법을 실행 가능한 단계별 프로세스로 설계합니다."""

    def __init__(self, *args, **kwargs):
        super().__init__(
            *args, stage_name="프로세스 설계", stage_type="process", **kwargs
        )

    def run(self, input_text: str, context: dict[str, Any]) -> StageResult:
        prev_stage = context.get("previous_stage_result")
        solution_candidates = (
            prev_stage.metadata.get("solution_candidates", [])
            if prev_stage
            else []
        )

        # 단계별 실행 계획 수립
        process_steps = [
            "1. 문제 상황 재확인 및 목표 정의",
            "2. 해결 방법 후보 우선순위 결정",
            "3. 실행 가능한 세부 단계 분할",
            "4. 필요 리소스 및 제약 조건 확인",
            "5. 실행 및 모니터링 계획 수립",
        ]

        # 최우선 솔루션 기반 프로세스 커스터마이징
        if solution_candidates:
            top_solution = solution_candidates[0][0]
            process_steps.insert(
                1, f"1.5. 최우선 솔루션 '{top_solution}' 적용 검토"
            )

        # 설정에서 단계별 기본 신뢰도 로드
        defaults = getattr(self, "_stage_conf_defaults", {})
        process_conf = float(defaults.get("프로세스 설계", 0.85))

        # 지식 조각 생성
        process_summary = " → ".join(process_steps)
        content = f"프로세스 설계: 입력='{input_text}' | 단계={process_summary}"
        frag_id = self._add_fragment(
            content=content,
            confidence=process_conf,
            tags={"프로세스 설계", "계획", self.lang},
            source_text=input_text,
        )

        reasoning = (
            f"총 {len(process_steps)}단계 실행 계획을 수립했습니다. "
            f"솔루션 후보 {len(solution_candidates)}개를 반영했습니다."
        )

        return StageResult(
            stage_name=self.stage_name,
            stage_type=self.stage_type,
            fragment_ids=[frag_id],
            confidence=process_conf,
            reasoning=reasoning,
            metadata={
                "process_steps": process_steps,
                "step_count": len(process_steps),
            },
        )


# ---------------------------------------------------------------------------
# 4단계: 데이터 수집 (Data Collection)
# ---------------------------------------------------------------------------


class DataCollectionStage(CycleStage):
    """설계된 프로세스에 필요한 데이터를 KB에서 수집합니다."""

    def __init__(self, *args, **kwargs):
        super().__init__(
            *args, stage_name="데이터 수집", stage_type="data_source", **kwargs
        )

    def run(self, input_text: str, context: dict[str, Any]) -> StageResult:
        prev_stage = context.get("previous_stage_result")
        process_steps = (
            prev_stage.metadata.get("process_steps", [])
            if prev_stage
            else ["1. 데이터 수집"]
        )

        # KB에서 관련 데이터 수집
        search_results: list[SearchResult] = []
        if self.kb is not None:
            # 입력 텍스트와 프로세스 단계 키워드로 검색
            for keyword in process_steps[:3]:
                results = self.kb.search(keyword, top_k=3, min_confidence=0.2)
                search_results.extend(results)

        # 중복 제거 (fragment_id 기준)
        seen_ids: set[str] = set()
        unique_results = []
        for r in search_results:
            if r.fragment_id not in seen_ids:
                seen_ids.add(r.fragment_id)
                unique_results.append(r)

        # 설정에서 단계별 기본 신뢰도 로드
        defaults = getattr(self, "_stage_conf_defaults", {})
        data_conf = float(defaults.get("데이터 수집", 0.8))

        # 지식 조각 생성
        collected_summary = "; ".join(
            f"{r.key}={r.value}({r.confidence:.2f})" for r in unique_results[:5]
        )
        content = f"데이터 수집: 입력='{input_text}' | 수집 항목={collected_summary}"
        frag_id = self._add_fragment(
            content=content,
            confidence=min(0.9, data_conf + len(unique_results) * 0.1),
            tags={"데이터 수집", "수집", self.lang},
            source_text=input_text,
        )

        reasoning = (
            f"KB에서 {len(unique_results)}개의 고유 데이터 항목을 수집했습니다. "
            f"검색 키워드: {process_steps[:3]}"
        )

        return StageResult(
            stage_name=self.stage_name,
            stage_type=self.stage_type,
            fragment_ids=[frag_id],
            search_results=unique_results,
            confidence=min(0.9, data_conf + len(unique_results) * 0.1),
            reasoning=reasoning,
            metadata={
                "collected_count": len(unique_results),
                "search_keywords": process_steps[:3],
            },
        )


# ---------------------------------------------------------------------------
# 5단계: 분석 (Analysis)
# ---------------------------------------------------------------------------


class AnalysisStage(CycleStage):
    """수집된 데이터를 분석하고 정적 검증 레이어로 오탐지를 걸러냅니다."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, stage_name="분석", stage_type="analysis", **kwargs)

    def run(self, input_text: str, context: dict[str, Any]) -> StageResult:
        prev_stage = context.get("previous_stage_result")
        search_results = prev_stage.search_results if prev_stage else []

        # 정적 검증 레이어로 각 검증 결과 확인
        verified_results: list[SearchResult] = []
        for r in search_results:
            if self.verifier is not None:
                # 검증 결과를 (값, 신뢰도)로 변환해 검증
                extraction = {r.key: (r.value, r.confidence)}
                verified = verify_extraction(
                    extraction, input_text, self.lang, self.verifier
                )
                if verified.get(r.key, (None, 0.0))[0] is not None:
                    verified_results.append(r)
            else:
                verified_results.append(r)

        # 분석 결과 요약
        high_confidence = [r for r in verified_results if r.confidence >= 0.7]
        medium_confidence = [r for r in verified_results if 0.4 <= r.confidence < 0.7]
        low_confidence = [r for r in verified_results if r.confidence < 0.4]

        # 설정에서 단계별 기본 신뢰도 로드
        defaults = getattr(self, "_stage_conf_defaults", {})
        analysis_conf = float(defaults.get("분석", 0.8))

        # 지식 조각 생성
        analysis_summary = (
            f"고신뢰도 {len(high_confidence)}개, "
            f"중신뢰도 {len(medium_confidence)}개, "
            f"저신뢰도 {len(low_confidence)}개"
        )
        content = f"분석: 입력='{input_text}' | 결과={analysis_summary}"
        frag_id = self._add_fragment(
            content=content,
            confidence=min(0.95, analysis_conf + len(high_confidence) * 0.1),
            tags={"분석", "분석 결과", self.lang},
            source_text=input_text,
        )

        reasoning = (
            f"수집된 {len(search_results)}개 데이터를 정적 검증했습니다. "
            f"{analysis_summary}. 오탐지 가능성이 높은 항목을 필터링했습니다."
        )

        return StageResult(
            stage_name=self.stage_name,
            stage_type=self.stage_type,
            fragment_ids=[frag_id],
            search_results=verified_results,
            confidence=min(0.95, analysis_conf + len(high_confidence) * 0.1),
            reasoning=reasoning,
            metadata={
                "high_confidence_count": len(high_confidence),
                "medium_confidence_count": len(medium_confidence),
                "low_confidence_count": len(low_confidence),
                "total_analyzed": len(verified_results),
            },
        )


# ---------------------------------------------------------------------------
# 6단계: 모순 분석 (Contradiction Analysis)
# ---------------------------------------------------------------------------


class ContradictionAnalysisStage(CycleStage):
    """분석 결과 간 모순 관계를 탐지합니다."""

    # 한국어 반대어 쌍 (텍스트 기반 모순 탐지용)
    _ANTONYM_PAIRS = [
        ("성공", "실패"), ("성공하다", "실패하다"),
        ("참", "거짓"), ("맞다", "틀리다"),
        ("증가", "감소"), ("증가하다", "감소하다"),
        ("상승", "하락"), ("상승하다", "하락하다"),
        ("긍정", "부정"),
        ("가능", "불가능"), ("가능하다", "불가능하다"),
        ("완료", "미완료"), ("완료하다", "미완료하다"),
        ("참이다", "거짓이다"),
        ("성공", "파괴"), ("구축", "파괴"),
        ("성공", "좌절"), ("달성", "포기"),
    ]

    def __init__(self, *args, **kwargs):
        super().__init__(
            *args, stage_name="모순 분석", stage_type="contradiction", **kwargs
        )

    def _detect_text_contradictions(self, input_text: str) -> list[dict[str, Any]]:
        """입력 텍스트에서 반대어 쌍 기반 모순을 탐지한다."""
        text_lower = input_text.lower()
        contradictions: list[dict[str, Any]] = []

        for word_a, word_b in self._ANTONYM_PAIRS:
            has_a = word_a in text_lower
            has_b = word_b in text_lower
            if has_a and has_b:
                contradictions.append(
                    {
                        "key": f"텍스트:{word_a}/{word_b}",
                        "conflicting_values": [word_a, word_b],
                        "confidences": [0.75, 0.75],
                        "source": "text_antonym",
                    }
                )

        return contradictions

    def run(self, input_text: str, context: dict[str, Any]) -> StageResult:
        prev_stage = context.get("previous_stage_result")
        verified_results = prev_stage.search_results if prev_stage else []

        # 1. KB 기반 모순 탐지 (동일한 의미적 키에 서로 다른 값)
        # r.semantic_key가 비어 있으면 r.key를 fallback으로 사용
        value_map: dict[str, list[tuple[str, float]]] = {}
        for r in verified_results:
            semantic_key = r.semantic_key or r.key
            value_map.setdefault(semantic_key, []).append((r.value, r.confidence))

        kb_contradictions: list[dict[str, Any]] = []
        for key, entries in value_map.items():
            if len(entries) > 1:
                values = [e[0] for e in entries]
                if len(set(values)) > 1:
                    kb_contradictions.append(
                        {
                            "key": key,
                            "conflicting_values": values,
                            "confidences": [e[1] for e in entries],
                            "source": "kb",
                        }
                    )

        # 2. 입력 텍스트 기반 모순 탐지 (반대어 쌍)
        text_contradictions = self._detect_text_contradictions(input_text)

        # 통합
        contradictions = kb_contradictions + text_contradictions

        # 설정에서 단계별 기본 신뢰도 로드
        defaults = getattr(self, "_stage_conf_defaults", {})
        contra_conf = float(defaults.get("모순 분석", 0.7))

        # 모순 조각 생성
        contra_summary = "; ".join(
            f"{c['key']}: {c['conflicting_values']}" for c in contradictions
        )
        content = f"모순 분석: 입력='{input_text}' | 모순={contra_summary or '없음'}"
        frag_id = self._add_fragment(
            content=content,
            confidence=0.9 if contradictions else contra_conf,
            tags={"모순 분석", "모순", self.lang},
            source_text=input_text,
        )

        # KB에 모순 관계 등록
        contra_fragment_ids: list[str] = []
        for c in contradictions:
            contra_id = f"frag_{uuid.uuid4().hex[:8]}"
            contra_frag = KnowledgeFragment(
                id=contra_id,
                type="contradiction",
                content=f"모순: {c['key']} → {c['conflicting_values']}",
                confidence=0.7,
                source="internal",
                tags={"모순", c["key"], self.lang},
            )
            self.kb.add_fragment(contra_frag, source_text=input_text)
            contra_fragment_ids.append(contra_id)

        reasoning = (
            f"{len(verified_results)}개 검증 결과 중 "
            f"{len(contradictions)}개 모순 관계를 탐지했습니다."
        )

        return StageResult(
            stage_name=self.stage_name,
            stage_type=self.stage_type,
            fragment_ids=[frag_id] + contra_fragment_ids,
            confidence=0.9 if contradictions else 0.7,
            reasoning=reasoning,
            metadata={
                "contradiction_count": len(contradictions),
                "contradictions": contradictions,
            },
        )


# ---------------------------------------------------------------------------
# 7단계: 모순 해결 (Contradiction Resolution)
# ---------------------------------------------------------------------------


class ContradictionResolutionStage(CycleStage):
    """탐지된 모순을 해결하는 해결 조각을 생성합니다."""

    def __init__(self, *args, **kwargs):
        super().__init__(
            *args, stage_name="모순 해결", stage_type="resolution", **kwargs
        )

    def run(self, input_text: str, context: dict[str, Any]) -> StageResult:
        prev_stage = context.get("previous_stage_result")
        contradictions = (
            prev_stage.metadata.get("contradictions", []) if prev_stage else []
        )

        resolution_results: list[dict[str, Any]] = []
        for c in contradictions:
            key = c["key"]
            values = c["conflicting_values"]
            confidences = c["confidences"]

            # 최신/높은 신뢰도 값을 우선으로 하는 간단한 해결 전략
            best_idx = max(range(len(values)), key=lambda i: confidences[i])
            resolved_value = values[best_idx]
            resolved_confidence = confidences[best_idx]

            # 해결 조각 생성
            resolution_id = f"frag_{uuid.uuid4().hex[:8]}"
            resolution_frag = KnowledgeFragment(
                id=resolution_id,
                type="resolution",
                content=f"해결: {key} = {resolved_value} (신뢰도 {resolved_confidence:.2f})",
                confidence=resolved_confidence,
                source="internal",
                tags={"해결", key, self.lang},
            )
            self.kb.add_fragment(resolution_frag, source_text=input_text)

            # 원본 모순 조각에 해결 연결
            self.kb.fragments[resolution_id].resolved_by = None
            # 모순 조각들에도 resolved_by 설정 (간단히 첫 번째에만)
            if contra_fragment_ids := [
                fid
                for fid in (prev_stage.fragment_ids if prev_stage else [])
                if fid in self.kb.fragments
                and self.kb.fragments[fid].type == "contradiction"
            ]:
                self.kb.fragments[contra_fragment_ids[0]].resolved_by = resolution_id

            resolution_results.append(
                {
                    "key": key,
                    "resolved_value": resolved_value,
                    "confidence": resolved_confidence,
                    "resolution_id": resolution_id,
                }
            )

        # 설정에서 단계별 기본 신뢰도 로드
        defaults = getattr(self, "_stage_conf_defaults", {})
        resolution_conf = float(defaults.get("모순 해결", 1.0))

        # 모순이 없으면 해당 없음 표시
        if not contradictions:
            content = f"모순 해결: 입력='{input_text}' | 탐지된 모순 없음, 해결 불필요"
            confidence = resolution_conf
            reasoning = "탐지된 모순이 없어 해결 단계를 건너뜁니다."
        else:
            resolved_summary = "; ".join(
                f"{r['key']}={r['resolved_value']}" for r in resolution_results
            )
            content = f"모순 해결: 입력='{input_text}' | 해결={resolved_summary}"
            confidence = min(0.95, resolution_conf + len(resolution_results) * 0.1)
            reasoning = f"{len(resolution_results)}개 모순을 해결했습니다."

        frag_id = self._add_fragment(
            content=content,
            confidence=confidence,
            tags={"모순 해결", "해결", self.lang},
            source_text=input_text,
        )

        return StageResult(
            stage_name=self.stage_name,
            stage_type=self.stage_type,
            fragment_ids=[frag_id] + [r["resolution_id"] for r in resolution_results],
            confidence=confidence,
            reasoning=reasoning,
            metadata={
                "resolution_count": len(resolution_results),
                "resolutions": resolution_results,
            },
        )


# ---------------------------------------------------------------------------
# 8단계: 결과 분석 (Result Analysis)
# ---------------------------------------------------------------------------


class ResultAnalysisStage(CycleStage):
    """모든 단계의 결과를 종합해 최종 결론을 도출합니다."""

    def __init__(self, *args, **kwargs):
        super().__init__(
            *args, stage_name="결과 분석", stage_type="result", **kwargs
        )

    def run(self, input_text: str, context: dict[str, Any]) -> StageResult:
        # 모든 이전 단계 결과 수집
        all_stages = context.get("all_stages", [])
        if not all_stages:
            all_stages = [context.get("previous_stage_result")]

        # 단계별 신뢰도 (0보다 큰 것만)
        valid_stages = [s for s in all_stages if s is not None and s.confidence > 0]
        stage_confidences = [s.confidence for s in valid_stages]
        avg_confidence = (
            sum(stage_confidences) / len(stage_confidences)
            if stage_confidences
            else 0.0
        )

        # 가중 평균: 후반 단계일수록 가중치 부여 (결론에 더 영향력 있게)
        weighted_confidence = 0.0
        total_weight = 0.0
        for i, s in enumerate(valid_stages):
            weight = (i + 1) / len(valid_stages)  # 1/N, 2/N, ..., N/N
            weighted_confidence += s.confidence * weight
            total_weight += weight
        weighted_confidence = (
            weighted_confidence / total_weight if total_weight > 0 else 0.0
        )

        # 최종 결과 도출
        prev_stage = context.get("previous_stage_result")
        resolutions = (
            prev_stage.metadata.get("resolutions", []) if prev_stage else []
        )

        # 문제 인식 단계에서 추출된 엔티티 수집
        problem_stage = all_stages[0] if all_stages else None
        extracted_entities = (
            problem_stage.extracted_entities if problem_stage else {}
        )
        entity_summary = "; ".join(
            f"{k}={v}" for k, (v, c) in extracted_entities.items() if v is not None
        )

        if resolutions:
            # 모순이 해결된 경우: 해결된 값들을 최종 결과로
            final_parts = [f"{r['key']}={r['resolved_value']}" for r in resolutions]
            final_result = "; ".join(final_parts)
            final_confidence = min(0.95, weighted_confidence + 0.1)
        elif entity_summary:
            # 모순이 없지만 추출된 엔티티가 있으면: 엔티티를 최종 결과로
            final_result = entity_summary
            final_confidence = min(0.90, weighted_confidence + 0.05)
        elif prev_stage and prev_stage.search_results:
            # 해결도 엔티티도 없으면 마지막 분석 결과에서 도출
            top = prev_stage.search_results[0]
            final_result = f"{top.key}={top.value}"
            final_confidence = min(0.85, top.confidence)
        else:
            final_result = "분석 결과 불충분"
            final_confidence = 0.3

        # 메타인식: 자신의 추론 과정에 대한 신뢰도 평가
        # - 초기 단계 신뢰도가 높고 후반 단계가 일관적이면 메타 신뢰도 상승
        # - 중간에 신뢰도가 급락하면 메타 신뢰도 하락
        meta_confidence = self._compute_meta_confidence(valid_stages)

        # 최종 결과 조각 생성
        content = (
            f"결과 분석: 입력='{input_text}' | "
            f"최종={final_result} (신뢰도={final_confidence:.2f}, 메타신뢰도={meta_confidence:.2f})"
        )
        frag_id = self._add_fragment(
            content=content,
            confidence=final_confidence,
            tags={"결과 분석", "최종 결과", self.lang},
            source_text=input_text,
        )

        reasoning = (
            f"{len(valid_stages)}개 단계를 모두 실행했습니다. "
            f"평균 단계 신뢰도: {avg_confidence:.2f}, "
            f"가중 신뢰도: {weighted_confidence:.2f}, "
            f"메타 신뢰도: {meta_confidence:.2f}, "
            f"최종 결과 신뢰도: {final_confidence:.2f}"
        )

        return StageResult(
            stage_name=self.stage_name,
            stage_type=self.stage_type,
            fragment_ids=[frag_id],
            confidence=final_confidence,
            reasoning=reasoning,
            metadata={
                "final_result": final_result,
                "stage_confidences": {
                    s.stage_name: s.confidence for s in valid_stages
                },
                "avg_confidence": avg_confidence,
                "weighted_confidence": weighted_confidence,
                "meta_confidence": meta_confidence,
                "extracted_entities": extracted_entities,
                "resolutions": resolutions,
            },
        )

    def _compute_meta_confidence(
        self, stages: list
    ) -> float:
        """메타인식: 자신의 추론 과정에 대한 신뢰도를 평가.

        - 초기 단계 신뢰도가 높고 후반 단계가 일관적이면 메타 신뢰도 상승
        - 중간에 신뢰도가 급락하면 메타 신뢰도 하락
        - 모든 단계가 일정 수준 이상이면 메타 신뢰도 상승
        """
        if not stages:
            return 0.0

        confidences = [s.confidence for s in stages]
        n = len(confidences)

        # 1. 전체 평균 신뢰도
        avg_conf = sum(confidences) / n

        # 2. 신뢰도 일관성 (표준편차가 낮을수록 높음)
        variance = sum((c - avg_conf) ** 2 for c in confidences) / n
        consistency = max(0.0, 1.0 - variance)

        # 3. 후반 단계 강세 (마지막 단계들이 신뢰도가 높을수록 좋음)
        late_stage_conf = sum(confidences[n // 2:]) / (n - n // 2)
        late_strength = min(1.0, late_stage_conf)

        # 4. 신뢰도 단조성 (중간 급락 없음)
        monotonicity = 1.0
        for i in range(1, n):
            if confidences[i] < confidences[i - 1] - 0.3:
                monotonicity -= 0.15
        monotonicity = max(0.0, monotonicity)

        # 메타 신뢰도 = 가중 합 (설정 파일 가중치 사용)
        weights = getattr(self, "_meta_conf_weights", {})
        meta = (
            float(weights.get("avg_confidence", 0.35)) * avg_conf
            + float(weights.get("consistency", 0.25)) * consistency
            + float(weights.get("late_stage_strength", 0.25)) * late_strength
            + float(weights.get("monotonicity", 0.15)) * monotonicity
        )
        return min(1.0, meta)


# ---------------------------------------------------------------------------
# 인지 사이클 엔진 (메인 오케스트라)
# ---------------------------------------------------------------------------


class CognitiveCycleEngine:
    """
    인지 사이클 8단계를 순차적으로 실행하는 메인 엔진입니다.

    OpenCodeReview의 하이브리드 아키텍처 패턴을 적용:
      - 확정적 정적 분석 (StaticVerificationLayer)이 최전선에서 오탐지를 걸러냄
      - 지능형 신경망 일반화 (NeuralRuleGeneralizer)가 후방에서 미지 표현을 처리
    """

    def __init__(
        self,
        kb: CognitiveKnowledgeBase,
        extractor: Optional[RuleBasedExtractor] = None,
        generalizer: Optional[NeuralRuleGeneralizer] = None,
        verifier: Optional[StaticVerificationLayer] = None,
        lang: str = "ko",
        brain_state=None,
        config_loader=None,
    ) -> None:
        self.kb = kb
        self.extractor = extractor
        self.generalizer = generalizer
        self.verifier = verifier
        self.lang = lang
        self.brain_state = brain_state
        if config_loader is None:
            raise ValueError(
                "CognitiveCycleEngine requires a config_loader instance. "
                "Pass config_loader=ConfigLoader(...) or inject it from the model."
            )
        self.config_loader = config_loader

        # 설정 파일에서 단계별 기본 신뢰도 로드
        self._stage_conf_defaults = self.config_loader.get_dict(
            "cognitive_cycle", "stage_confidence_defaults", {}
        )
        self._meta_conf_weights = self.config_loader.get_dict(
            "cognitive_cycle", "meta_confidence_weights", {}
        )

        # 단계 인스턴스 생성
        self.stages: list[CycleStage] = [
            ProblemRecognitionStage(
                kb, extractor, generalizer, verifier, lang
            ),
            SolutionAnalysisStage(
                kb, extractor, generalizer, verifier, lang
            ),
            ProcessDesignStage(kb, extractor, generalizer, verifier, lang),
            DataCollectionStage(kb, extractor, generalizer, verifier, lang),
            AnalysisStage(kb, extractor, generalizer, verifier, lang),
            ContradictionAnalysisStage(
                kb, extractor, generalizer, verifier, lang
            ),
            ContradictionResolutionStage(
                kb, extractor, generalizer, verifier, lang
            ),
            ResultAnalysisStage(kb, extractor, generalizer, verifier, lang),
        ]

        # 실행 통계는 BrainState에 집중 관리하며, 엔진 로컬 사본도 유지
        self.stats = {
            "total_cycles": 0,
            "successful_cycles": 0,
            "failed_cycles": 0,
            "avg_stage_confidence": 0.0,
        }
        self.brain_state.update_cognitive_cycle_stats(
            total_cycles=0,
            successful_cycles=0,
            failed_cycles=0,
            avg_stage_confidence=0.0,
        )

    def run_cycle(
        self,
        problem_text: str,
        lang: Optional[str] = None,
    ) -> CycleResult:
        """
        인지 사이클 8단계를 순차적으로 실행합니다.

        Args:
            problem_text: 분석할 문제 텍스트
            lang: 언어 코드 (기본값: self.lang)

        Returns:
            CycleResult: 전체 실행 결과 (단계별 결과, 최종 결과, 신뢰도 등)
        """
        lang = lang or self.lang
        cycle_id = f"cycle_{uuid.uuid4().hex[:8]}"
        start_time = time.time()

        result = CycleResult(
            problem_text=problem_text,
            lang=lang,
            cycle_id=cycle_id,
        )

        context: dict[str, Any] = {}

        try:
            for stage in self.stages:
                stage_result = stage.run(problem_text, context)
                result.stages.append(stage_result)
                context["previous_stage_result"] = stage_result
                context.setdefault("all_stages", []).append(stage_result)

                # 단계 실패 시 중단 여부 결정 (신뢰도가 너무 낮으면 경고만)
                if stage_result.confidence < 0.1:
                    result.error_message = (
                        f"단계 '{stage.stage_name}' 신뢰도가 너무 낮음: "
                        f"{stage_result.confidence:.2f}"
                    )

            # 최종 결과 설정
            final_stage = result.stages[-1] if result.stages else None
            if final_stage:
                result.final_result = final_stage.metadata.get("final_result")
                result.final_confidence = final_stage.confidence
                result.success = True

            # 통계 업데이트 (BrainState를 통해)
            current = self.brain_state.cognitive_cycle_stats
            self.brain_state.update_cognitive_cycle_stats(
                total_cycles=current.get("total_cycles", 0) + 1,
                successful_cycles=current.get("successful_cycles", 0) + (1 if result.success else 0),
                failed_cycles=current.get("failed_cycles", 0) + (0 if result.success else 1),
                avg_stage_confidence=(
                    sum(s.confidence for s in result.stages) / len(result.stages)
                    if result.stages
                    else 0.0
                ),
            )

        except Exception as e:
            result.success = False
            result.error_message = str(e)
            self.stats["total_cycles"] += 1
            self.stats["failed_cycles"] += 1

        result.total_time_ms = (time.time() - start_time) * 1000
        return result

    def get_stats(self) -> dict:
        """엔진 실행 통계를 반환합니다."""
        return {
            **self.brain_state.cognitive_cycle_stats,
            "stage_count": len(self.stages),
            "stage_names": [s.stage_name for s in self.stages],
        }


# ---------------------------------------------------------------------------
# 메타인식 모듈 (Metacognition Module)
#
# 두뇌가 자신의 추론 과정을 평가하고 개선점을 도출하는 2차 추론 기능.
# "내가 이 문제를 어떻게 해결했는가"에 대한 메타 수준의 성찰.
# ---------------------------------------------------------------------------


class MetacognitionModule:
    """메타인식 모듈.

    인지 사이클 실행 결과를 분석해 자신의 추론 과정을 평가하고,
    강점과 약점을 식별하며, 향후 개선 방향을 제시한다.
    """

    def __init__(self, lang: str = "ko") -> None:
        self.lang = lang
        self.reflection_history: list[dict] = []

    def reflect(
        self,
        cycle_result: CycleResult,
        input_text: str,
    ) -> dict:
        """인지 사이클 실행에 대한 메타 인식을 수행.

        Args:
            cycle_result: 인지 사이클 실행 결과
            input_text: 입력 문제 텍스트

        Returns:
            메타 인식 결과 딕셔너리
        """
        stages = cycle_result.stages
        if not stages:
            return {
                "summary": "추론 단계가 없어 메타 인식을 수행할 수 없음.",
                "strengths": [],
                "weaknesses": [],
                "improvements": [],
                "meta_confidence": 0.0,
                "self_correction": None,
            }

        # 단계별 신뢰도 분석
        confidences = [s.confidence for s in stages]
        stage_names = [s.stage_name for s in stages]
        avg_conf = sum(confidences) / len(confidences)

        # 강점 식별 (높은 신뢰도 단계)
        strengths = []
        for i, (name, conf) in enumerate(zip(stage_names, confidences)):
            if conf >= 0.8:
                strengths.append(f"{name} 단계: 높은 신뢰도({conf:.2f})")

        # 약점 식별 (낮은 신뢰도 단계 또는 급락)
        weaknesses = []
        for i, (name, conf) in enumerate(zip(stage_names, confidences)):
            if conf < 0.4:
                weaknesses.append(f"{name} 단계: 낮은 신뢰도({conf:.2f})")
        for i in range(1, len(confidences)):
            drop = confidences[i - 1] - confidences[i]
            if drop > 0.3:
                weaknesses.append(
                    f"{stage_names[i-1]} → {stage_names[i]}: 신뢰도 급락({drop:.2f})"
                )

        # 개선 방향 제시
        improvements = []
        if any(c < 0.4 for c in confidences):
            improvements.append(
                "낮은 신뢰도 단계의 추론 로직을 보강할 필요가 있음"
            )
        if any(confidences[i] - confidences[i + 1] > 0.3 for i in range(len(confidences) - 1)):
            improvements.append(
                "단계 간 일관성을 높이는 중간 검증 단계 추가를 고려할 것"
            )
        if cycle_result.final_confidence < 0.6:
            improvements.append(
                "최종 결과 신뢰도가 낮음: 더 많은 데이터 수집 또는 교차 검증 필요"
            )
        if not improvements:
            improvements.append(
                "현재 추론 프로세스가 양호함: 유사한 문제에 대해 동일 접근법 적용 가능"
            )

        # 자기 수정 (Self-correction)
        self_correction = None
        if cycle_result.final_result == "분석 결과 불충분":
            self_correction = (
                "최종 결과가 불충분함. 문제 인식 단계에서 엔티티 추출을 강화하거나, "
                "데이터 수집 단계에서 KB 검색 키워드를 확장할 필요가 있음."
            )
        elif cycle_result.final_confidence < 0.5:
            self_correction = (
                "최종 신뢰도가 낮음. 모순 분석 단계에서 더 정밀한 교차 변수 검증이 필요할 수 있음."
            )

        # 메타 신뢰도 계산 (기존 ResultAnalysisStage의 메타신뢰도와 보완)
        meta_confidence = cycle_result.stages[-1].metadata.get(
            "meta_confidence", avg_conf
        ) if stages else avg_conf

        # 반성 기록 저장
        reflection = {
            "input_text": input_text,
            "cycle_id": cycle_result.cycle_id,
            "success": cycle_result.success,
            "avg_confidence": avg_conf,
            "final_confidence": cycle_result.final_confidence,
            "meta_confidence": meta_confidence,
            "strengths": strengths,
            "weaknesses": weaknesses,
            "improvements": improvements,
            "self_correction": self_correction,
            "timestamp": time.time(),
        }
        self.reflection_history.append(reflection)

        return reflection

    def get_reflection_summary(self) -> dict:
        """지금까지의 모든 메타 인식 기록을 요약."""
        if not self.reflection_history:
            return {"total_reflections": 0}

        total = len(self.reflection_history)
        avg_meta = sum(r["meta_confidence"] for r in self.reflection_history) / total
        avg_final = sum(r["final_confidence"] for r in self.reflection_history) / total
        success_rate = sum(1 for r in self.reflection_history if r["success"]) / total

        # 자주 등장하는 약점
        all_weaknesses = []
        for r in self.reflection_history:
            all_weaknesses.extend(r["weaknesses"])
        weakness_counts: dict[str, int] = {}
        for w in all_weaknesses:
            weakness_counts[w] = weakness_counts.get(w, 0) + 1
        top_weaknesses = sorted(
            weakness_counts.items(), key=lambda x: x[1], reverse=True
        )[:5]

        # 자주 등장하는 개선 사항
        all_improvements = []
        for r in self.reflection_history:
            all_improvements.extend(r["improvements"])
        improvement_counts: dict[str, int] = {}
        for imp in all_improvements:
            improvement_counts[imp] = improvement_counts.get(imp, 0) + 1
        top_improvements = sorted(
            improvement_counts.items(), key=lambda x: x[1], reverse=True
        )[:5]

        return {
            "total_reflections": total,
            "avg_meta_confidence": round(avg_meta, 3),
            "avg_final_confidence": round(avg_final, 3),
            "success_rate": round(success_rate, 3),
            "top_weaknesses": top_weaknesses,
            "top_improvements": top_improvements,
        }


# ---------------------------------------------------------------------------
# 편의 함수: 모델에 인지 사이클 엔진 연결
# ---------------------------------------------------------------------------


def create_cognitive_cycle_engine(
    model,
    lang: str = "ko",
    brain_state=None,
    config_loader: Optional[ConfigLoader] = None,
) -> CognitiveCycleEngine:
    """
    HybridRuleNeuralModel에 인지 사이클 엔진을 연결합니다.

    Args:
        model: HybridRuleNeuralModel 인스턴스
        lang: 기본 언어 코드
        brain_state: 통합 상태 관리 객체 (선택)
        config_loader: 설정 로더 인스턴스 (필수)

    Returns:
        CognitiveCycleEngine 인스턴스
    """
    if config_loader is None:
        raise ValueError(
            "create_cognitive_cycle_engine requires a config_loader instance. "
            "Pass config_loader=ConfigLoader(...)."
        )
    kb = model.kb_manager.kb if model.kb_manager and model.kb_manager.kb else None
    if kb is None:
        from brain_engine.subword_tokenizer import SubwordTokenizer

        tokenizer = SubwordTokenizer(vocab_size=1000)
        # 특수 토큰을 vocab에 등록 (train() 미호출 시 KeyError 방지)
        tokenizer.vocab.update(tokenizer.special_tokens)
        tokenizer.inv_vocab.update({v: k for k, v in tokenizer.special_tokens.items()})
        kb = CognitiveKnowledgeBase(tokenizer=tokenizer, d_model=model.config.d_model)

    return CognitiveCycleEngine(
        kb=kb,
        extractor=model.rule_extractor,
        generalizer=model.rule_generalizer,
        verifier=model.static_verifier,
        lang=lang,
        brain_state=brain_state,
        config_loader=config_loader,
    )
