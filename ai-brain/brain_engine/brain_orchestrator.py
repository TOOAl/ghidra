"""
두뇌 오케스트레이터 (Brain Orchestrator)

4가지 핵심 기능 모듈(논리 추론, 메타인지, 코드 생성, 자기 개선)과
기존 코드베이스(인지 사이클, 브레인 API, 영구 저장소, 상태 관리)를
통합 조정하는 오케스트레이터이다.

주요 기능:
  - 4개 핵심 모듈 인스턴스 생성 및 생명주기 관리
  - 인지 사이클 → 논리 추론 → 메타인지 → 코드 생성 → 자기 개선 파이프라인 오케스트레이션
  - 모듈 간 상태 직렬화/복원 (영구 저장소 연동)
  - config_loader 기반 통합 설정 관리
  - 모듈 간 이벤트 연동 (추론 완료 → 메타인지 평가 → 코드 생성 보완 → 자기 개선 적용)
  - 스레드 안전성 (RLock 사용)

순수 Python 구현, 외부 의존 없음.
"""

from __future__ import annotations

import threading
import time
import uuid
from dataclasses import dataclass, field
from typing import Any, Optional


@dataclass
class OrchestrationContext:
    """오케스트레이션 실행 컨텍스트."""

    session_id: str
    problem_text: str
    lang: str = "ko"
    timestamp: float = field(default_factory=time.time)
    results: dict[str, Any] = field(default_factory=dict)


@dataclass
class PipelineResult:
    """파이프라인 실행 결과."""

    context: OrchestrationContext
    causal_relations: list[dict] = field(default_factory=list)
    contradictions: list[dict] = field(default_factory=list)
    metacognition_assessment: Optional[dict] = None
    generated_code: Optional[dict] = None
    improvement_cycle: Optional[dict] = None
    overall_success: bool = False
    summary: str = ""


class BrainOrchestrator:
    """
    두뇌 오케스트레이터.

    4개 핵심 기능 모듈과 기존 코드베이스를 통합 조정한다.
    스레드 안전성을 위해 RLock을 사용한다.
    """

    def __init__(
        self,
        config_loader: Optional[object] = None,
        enable_persistence: bool = False,
        persistence_root: Optional[str] = None,
    ) -> None:
        """
        BrainOrchestrator 초기화.

        Args:
            config_loader: 통합 설정 로더 (선택)
            enable_persistence: 영구 저장소 연동 여부
            persistence_root: 영구 저장소 루트 경로 (선택)
        """
        self.config_loader = config_loader
        self.enable_persistence = enable_persistence
        self.persistence_root = persistence_root
        self._lock = threading.RLock()

        # 설정 값 로드
        self._session_ttl = 3600.0
        if config_loader is not None:
            try:
                self._session_ttl = config_loader.get_float(
                    "orchestrator", "session_ttl", self._session_ttl
                )
            except Exception:
                pass

        # 4개 핵심 모듈 인스턴스 (지연 생성)
        self._reasoner: Optional[object] = None
        self._metacognition: Optional[object] = None
        self._code_generator: Optional[object] = None
        self._self_improvement: Optional[object] = None

        # 기존 코드베이스 연동 객체 (외부에서 주입)
        self._cognitive_cycle_engine: Optional[object] = None
        self._brain_api: Optional[object] = None
        self._persistence: Optional[object] = None
        self._brain_state: Optional[object] = None

        # 실행 컨텍스트 저장소
        self._contexts: dict[str, OrchestrationContext] = {}

    # ------------------------------------------------------------------
    # 모듈 접근자 (지연 생성)
    # ------------------------------------------------------------------

    @property
    def reasoner(self):
        """논리 추론 엔진 인스턴스 (지연 생성)."""
        if self._reasoner is None:
            from brain_engine.logical_reasoner import LogicalReasoner

            self._reasoner = LogicalReasoner(config_loader=self.config_loader)
        return self._reasoner

    @property
    def metacognition(self):
        """메타인지 엔진 인스턴스 (지연 생성)."""
        if self._metacognition is None:
            from brain_engine.metacognition import MetacognitionEngine

            self._metacognition = MetacognitionEngine(
                config_loader=self.config_loader
            )
        return self._metacognition

    @property
    def code_generator(self):
        """코드 생성기 인스턴스 (지연 생성)."""
        if self._code_generator is None:
            from brain_engine.code_generator import CodeGenerator

            self._code_generator = CodeGenerator(
                config_loader=self.config_loader
            )
        return self._code_generator

    @property
    def self_improvement(self):
        """자기 개선 엔진 인스턴스 (지연 생성)."""
        if self._self_improvement is None:
            from brain_engine.self_improvement import SelfImprovementEngine

            self._self_improvement = SelfImprovementEngine(
                config_loader=self.config_loader
            )
        return self._self_improvement

    # ------------------------------------------------------------------
    # 기존 코드베이스 연동 주입
    # ------------------------------------------------------------------

    def bind_cognitive_cycle_engine(self, engine: object) -> None:
        """기존 인지 사이클 엔진을 바인딩한다."""
        with self._lock:
            self._cognitive_cycle_engine = engine

    def bind_brain_api(self, api: object) -> None:
        """기존 BrainAPI를 바인딩한다."""
        with self._lock:
            self._brain_api = api

    def bind_persistence(self, persistence: object) -> None:
        """영구 저장소를 바인딩한다."""
        with self._lock:
            self._persistence = persistence

    def bind_brain_state(self, state: object) -> None:
        """BrainState를 바인딩한다."""
        with self._lock:
            self._brain_state = state

    # ------------------------------------------------------------------
    # 핵심 파이프라인: 인지 → 추론 → 메타인지 → 코드 생성 → 자기 개선
    # ------------------------------------------------------------------

    def run_full_pipeline(
        self,
        problem_text: str,
        lang: str = "ko",
        session_id: Optional[str] = None,
    ) -> PipelineResult:
        """
        전체 파이프라인을 순차적으로 실행한다.

        1. 인지 사이클 실행 (기존 코드베이스, 바인딩된 경우)
        2. 논리 추론 (인과 관계, 모순, 가설 검증)
        3. 메타인지 평가 (추론 결과 신뢰도 평가)
        4. 코드 생성 (메타인지 결과 기반 보완 코드 생성)
        5. 자기 개선 (성능 기록 및 개선 제안)

        Args:
            problem_text: 분석할 문제 텍스트
            lang: 언어 코드
            session_id: 세션 ID (생략 시 자동 생성)

        Returns:
            PipelineResult: 파이프라인 실행 결과
        """
        with self._lock:
            session_id = session_id or f"session_{uuid.uuid4().hex[:12]}"
            context = OrchestrationContext(
                session_id=session_id,
                problem_text=problem_text,
                lang=lang,
            )
            self._contexts[session_id] = context

            result = PipelineResult(context=context)

            # 1단계: 인지 사이클 (기존 코드베이스 연동)
            cycle_result = None
            if self._cognitive_cycle_engine is not None:
                try:
                    cycle_result = self._cognitive_cycle_engine.run_cycle(
                        problem_text, lang=lang
                    )
                    context.results["cognitive_cycle"] = {
                        "success": cycle_result.success,
                        "final_confidence": cycle_result.final_confidence,
                        "stages": len(cycle_result.stages),
                    }
                except Exception as exc:  # pragma: no cover - 방어 코드
                    context.results["cognitive_cycle_error"] = str(exc)

            # 2단계: 논리 추론
            causal_relations = self.reasoner.extract_causal_relations(problem_text)
            contradictions = self.reasoner.detect_contradictions([problem_text])
            result.causal_relations = [r.to_dict() for r in causal_relations]
            result.contradictions = [c.to_dict() for c in contradictions]
            context.results["logical_reasoner"] = {
                "causal_count": len(causal_relations),
                "contradiction_count": len(contradictions),
            }

            # 가설 검증: 인과 관계 기반 가설 검증
            if causal_relations:
                hypothesis = causal_relations[0].effect
                premises = [r.cause for r in causal_relations]
                verification = self.reasoner.verify_hypothesis(hypothesis, premises)
                context.results["hypothesis_verification"] = verification.to_dict()

            # 3단계: 메타인지 평가
            confidence = (
                cycle_result.final_confidence if cycle_result else 0.7
            )
            evidence = [r.cause for r in causal_relations] if causal_relations else []
            assessment = self.metacognition.assess(
                target=problem_text,
                confidence=confidence,
                evidence=evidence,
                context=f"session:{session_id}",
            )
            result.metacognition_assessment = assessment.to_dict()
            context.results["metacognition"] = assessment.to_dict()

            # 성능 기록 (자기 개선과 연동)
            self.self_improvement.record_performance(
                metric_name="accuracy",
                value=assessment.accuracy_estimate,
                context=f"session:{session_id}",
            )
            self.self_improvement.record_performance(
                metric_name="average_confidence",
                value=assessment.confidence,
                context=f"session:{session_id}",
            )

            # 4단계: 코드 생성 (메타인지 평가 결과 기반)
            # 저신뢰도 평가 시 보완 코드 생성 제안
            if not assessment.is_reliable:
                code_snippet = self.code_generator.generate_from_intent(
                    intent_text=f"보완 로직: {problem_text}",
                    name=f"fix_{session_id}",
                )
                result.generated_code = code_snippet.to_dict()
                context.results["code_generation"] = code_snippet.to_dict()

            # 5단계: 자기 개선 사이클 실행
            metrics = {
                "accuracy": assessment.accuracy_estimate,
                "average_confidence": assessment.confidence,
            }
            cycle = self.self_improvement.run_improvement_cycle(metrics)
            result.improvement_cycle = cycle.to_dict()
            context.results["self_improvement"] = cycle.to_dict()

            # 종합 판정
            result.overall_success = (
                (cycle_result.success if cycle_result else True)
                and assessment.is_reliable
            )
            result.summary = (
                f"세션 {session_id}: 인과 {len(causal_relations)}건, "
                f"모순 {len(contradictions)}건, "
                f"메타인지 {'신뢰' if assessment.is_reliable else '비신뢰'} "
                f"(정확도 {assessment.accuracy_estimate:.2f}), "
                f"자기개선 제안 {len(cycle.proposals)}건"
            )

            # 상태 영속성 연동
            if self.enable_persistence and self._persistence is not None:
                try:
                    self._save_state(session_id)
                except Exception as exc:  # pragma: no cover - 방어 코드
                    context.results["persistence_error"] = str(exc)

            return result

    # ------------------------------------------------------------------
    # 모듈 간 이벤트 연동
    # ------------------------------------------------------------------

    def on_reasoning_complete(
        self, causal_relations: list[dict]
    ) -> list[dict]:
        """
        추론 완료 이벤트 핸들러.

        메타인지 평가를 트리거하고, 저신뢰도인 경우 코드 생성을 제안한다.

        Args:
            causal_relations: 추출된 인과 관계 목록

        Returns:
            list[dict]: 메타인지 평가 결과 목록
        """
        assessments = []
        with self._lock:
            for rel in causal_relations:
                target = rel.get("effect", "")
                evidence = [
                    rel.get("cause", ""),
                    rel.get("effect", ""),
                ]
                assessment = self.metacognition.assess(
                    target=target,
                    confidence=rel.get("confidence", 0.5),
                    evidence=evidence,
                )
                assessments.append(assessment.to_dict())

                if not assessment.is_reliable:
                    # 저신뢰도 인과 관계 → 보완 코드 생성
                    self.code_generator.generate_from_intent(
                        intent_text=f"보완: {rel.get('cause', '')} → {rel.get('effect', '')}",
                        name=f"fix_causal_{len(assessments)}",
                    )
        return assessments

    def on_improvement_proposal(
        self,
        proposal_id: str,
        target_module: str = "metacognition",
        auto_apply: bool = True,
    ) -> bool:
        """
        개선 제안을 대상 모듈의 실제 파라미터에 자동 적용한다.

        지원하는 모듈-영역 매핑:
          - metacognition / confidence_calibration → confidence_threshold
          - reasoner / max_reasoning_steps → max_reasoning_steps
          - code_generator / default_indent → default_indent
          - self_improvement / trend_window → trend_window
          - self_improvement / min_samples_for_trend → min_samples_for_trend

        Args:
            proposal_id: 적용할 제안 ID
            target_module: 적용 대상 모듈 ("metacognition", "reasoner", "code_generator", "self_improvement")
            auto_apply: 제안 적용 후 모듈 파라미터 자동 반영 여부

        Returns:
            bool: 적용 성공 여부
        """
        with self._lock:
            proposal = None
            for p in self.self_improvement.get_proposals():
                if p.proposal_id == proposal_id:
                    proposal = p
                    break

            if proposal is None or proposal.applied:
                return False

            # 1단계: 자기 개선 엔진에서 제안 적용 상태로 표시
            success = self.self_improvement.apply_proposal(proposal_id)
            if not success:
                self.self_improvement.set_proposal_result(
                    proposal_id, "failure"
                )
                return False

            # 2단계: 대상 모듈의 실제 파라미터에 자동 반영
            if auto_apply:
                param_applied = self._apply_proposal_to_module(
                    target_module, proposal
                )
                if not param_applied:
                    # 파라미터 반영 실패해도 제안 자체는 적용됨
                    self.self_improvement.set_proposal_result(
                        proposal_id, "applied_no_param"
                    )
                    return True

            self.self_improvement.set_proposal_result(proposal_id, "success")
            return True

    def _apply_proposal_to_module(
        self, target_module: str, proposal: "ImprovementProposal"
    ) -> bool:
        """
        개선 제안을 대상 모듈의 실제 파라미터에 반영한다.

        Args:
            target_module: 대상 모듈 이름
            proposal: 적용할 개선 제안

        Returns:
            bool: 파라미터 반영 성공 여부
        """
        try:
            if target_module == "metacognition":
                if proposal.area == "confidence_calibration":
                    self.metacognition.confidence_threshold = float(
                        proposal.after_value
                    )
                    return True
                return False

            if target_module == "reasoner":
                if proposal.area == "max_reasoning_steps":
                    self.reasoner.max_reasoning_steps = int(
                        proposal.after_value
                    )
                    return True
                return False

            if target_module == "code_generator":
                if proposal.area == "default_indent":
                    indent = str(proposal.after_value)
                    self.code_generator.default_indent = indent
                    return True
                return False

            if target_module == "self_improvement":
                if proposal.area == "trend_window":
                    self.self_improvement.trend_window = int(
                        proposal.after_value
                    )
                    return True
                if proposal.area == "min_samples_for_trend":
                    self.self_improvement.min_samples_for_trend = int(
                        proposal.after_value
                    )
                    return True
                return False

            return False

        except (TypeError, ValueError, AttributeError):
            return False

    # ------------------------------------------------------------------
    # 상태 영속성
    # ------------------------------------------------------------------

    def _save_state(self, session_id: str) -> None:
        """현재 상태를 영구 저장소에 저장한다."""
        if self._persistence is None:
            return

        state = {
            "session_id": session_id,
            "reasoner": self.reasoner.to_dict(),
            "metacognition": self.metacognition.to_dict(),
            "code_generator": self.code_generator.to_dict(),
            "self_improvement": self.self_improvement.to_dict(),
            "contexts": {
                sid: {
                    "problem_text": ctx.problem_text,
                    "lang": ctx.lang,
                    "timestamp": ctx.timestamp,
                    "results": ctx.results,
                }
                for sid, ctx in self._contexts.items()
            },
        }

        # persistence가 save 메서드를 가지는지 확인
        save_fn = getattr(self._persistence, "save_state", None)
        if save_fn is not None:
            save_fn(state)
        else:
            # 일반 dict 저장 시도
            try:
                self._persistence.save(state)
            except Exception:
                pass

    def load_state(self, state: dict) -> None:
        """저장된 상태를 모든 모듈에 복원한다."""
        with self._lock:
            if "reasoner" in state:
                self.reasoner.set_state(state["reasoner"])
            if "metacognition" in state:
                self.metacognition.set_state(state["metacognition"])
            if "code_generator" in state:
                self.code_generator.set_state(state["code_generator"])
            if "self_improvement" in state:
                self.self_improvement.set_state(state["self_improvement"])

    # ------------------------------------------------------------------
    # 조회 및 유틸리티
    # ------------------------------------------------------------------

    def get_module_states(self) -> dict[str, dict]:
        """모든 모듈의 현재 상태를 반환한다."""
        with self._lock:
            return {
                "reasoner": self.reasoner.to_dict(),
                "metacognition": self.metacognition.to_dict(),
                "code_generator": self.code_generator.to_dict(),
                "self_improvement": self.self_improvement.to_dict(),
            }

    def get_context(self, session_id: str) -> Optional[OrchestrationContext]:
        """세션 ID로 실행 컨텍스트를 조회한다."""
        with self._lock:
            return self._contexts.get(session_id)

    def clear_contexts(self) -> None:
        """모든 실행 컨텍스트를 초기화한다."""
        with self._lock:
            self._contexts.clear()
