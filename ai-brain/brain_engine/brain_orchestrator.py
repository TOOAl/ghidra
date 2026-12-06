"""
두뇌 오케스트레이터 (Brain Orchestrator)

4가지 핵심 기능 모듈(논리 추론, 메타인지, 코드 생성, 자기 개선)과
한계 해결 모듈(에피소딕 메모리, 온라인 학습, 외부 도구 연동, 인간 피드백,
자기 코드 수정), 기존 코드베이스(인지 사이클, 브레인 API, 영구 저장소,
상태 관리)를 통합 조정하는 오케스트레이터이다.

주요 기능:
  - 모든 모듈 인스턴스 생성 및 생명주기 관리
  - 인지 사이클 → 논리 추론 → 메타인지 → 코드 생성 → 자기 개선 파이프라인 오케스트레이션
  - 경험 저장 및 회상 (에피소딕 메모리)
  - 경험 기반 적응 학습 (온라인 학습기)
  - 외부 도구 안전한 연동 (외부 도구 관리자)
  - 인간 피드백 루프 (RLHF 스타일)
  - 자기 코드 분석 및 수정 (코드 수정기)
  - 모듈 간 상태 직렬화/복원 (영구 저장소 연동)
  - config_loader 기반 통합 설정 관리
  - 모듈 간 이벤트 연동
  - 스레드 안전성 (RLock 사용)

순수 Python 구현, 외부 의존 없음.
"""

from __future__ import annotations

import threading
import time
import uuid
from dataclasses import dataclass, field
from typing import Any, Optional

import torch


def simple_tokenize_for_model(text: str, vocab_size: int = 8000) -> list[int]:
    """문자 기반 토크나이저 (모델 입력용)."""
    ids = []
    for ch in text:
        code = ord(ch)
        if 0xAC00 <= code <= 0xD7AF:  # 한글
            token_id = (code - 0xAC00) % vocab_size
        elif 0x4E00 <= code <= 0x9FFF:  # 한자
            token_id = (code - 0x4E00 + 10000) % vocab_size
        elif 0x3040 <= code <= 0x30FF:  # 히라가나/카타카나
            token_id = (code - 0x3040 + 20000) % vocab_size
        elif code < 128:  # ASCII
            token_id = code % vocab_size
        else:
            token_id = 0
        ids.append(token_id)
    return ids or [0]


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
    episodic_recall: list[dict] = field(default_factory=list)
    online_learning: Optional[dict] = None
    tool_execution: Optional[dict] = None
    human_feedback: Optional[dict] = None
    code_modification: Optional[dict] = None
    overall_success: bool = False
    summary: str = ""


class BrainOrchestrator:
    """
    두뇌 오케스트레이터.

    모든 핵심 기능 모듈과 한계 해결 모듈, 기존 코드베이스를 통합 조정한다.
    스레드 안전성을 위해 RLock을 사용한다.
    """

    def __init__(
        self,
        config_loader: Optional[object] = None,
        enable_persistence: bool = False,
        persistence_root: Optional[str] = None,
        safe_workspace: Optional[str] = None,
    ) -> None:
        """
        BrainOrchestrator 초기화.

        Args:
            config_loader: 통합 설정 로더 (선택)
            enable_persistence: 영구 저장소 연동 여부
            persistence_root: 영구 저장소 루트 경로 (선택)
            safe_workspace: 안전한 작업 디렉토리 (외부 도구 연동용)
        """
        self.config_loader = config_loader
        self.enable_persistence = enable_persistence
        self.persistence_root = persistence_root
        self.safe_workspace = safe_workspace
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

        # 한계 해결 모듈 인스턴스 (지연 생성)
        self._episodic_memory: Optional[object] = None
        self._online_learner: Optional[object] = None
        self._external_tool_manager: Optional[object] = None
        self._human_feedback: Optional[object] = None
        self._code_modifier: Optional[object] = None

        # 기존 코드베이스 연동 객체 (외부에서 주입)
        self._cognitive_cycle_engine: Optional[object] = None
        self._brain_api: Optional[object] = None
        self._persistence: Optional[object] = None
        self._brain_state: Optional[object] = None

        # 신경망 모델 (지연 생성)
        self._neural_model: Optional[object] = None
        self._neural_model_path: Optional[str] = None
        self._neural_retrain_needed: bool = False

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

    @property
    def episodic_memory(self):
        """에피소딕 메모리 인스턴스 (지연 생성)."""
        if self._episodic_memory is None:
            from brain_engine.episodic_memory import EpisodicMemory

            self._episodic_memory = EpisodicMemory(
                config_loader=self.config_loader
            )
        return self._episodic_memory

    @property
    def online_learner(self):
        """온라인 학습기 인스턴스 (지연 생성)."""
        if self._online_learner is None:
            from brain_engine.online_learner import OnlineLearner

            self._online_learner = OnlineLearner(
                config_loader=self.config_loader
            )
        return self._online_learner

    @property
    def external_tool_manager(self):
        """외부 도구 관리자 인스턴스 (지연 생성)."""
        if self._external_tool_manager is None:
            from brain_engine.external_tool import ExternalToolManager

            self._external_tool_manager = ExternalToolManager(
                config_loader=self.config_loader,
                safe_workspace=self.safe_workspace,
            )
        return self._external_tool_manager

    @property
    def human_feedback(self):
        """인간 피드백 시스템 인스턴스 (지연 생성)."""
        if self._human_feedback is None:
            from brain_engine.human_feedback import HumanFeedbackSystem

            self._human_feedback = HumanFeedbackSystem(
                config_loader=self.config_loader
            )
        return self._human_feedback

    @property
    def code_modifier(self):
        """코드 수정기 인스턴스 (지연 생성)."""
        if self._code_modifier is None:
            from brain_engine.code_modifier import CodeModifier

            self._code_modifier = CodeModifier(
                config_loader=self.config_loader,
                workspace_root=self.safe_workspace,
            )
        return self._code_modifier

    @property
    def neural_model(self):
        """신경망 모델 인스턴스 (지연 생성).

        사전 학습/미세조정된 가중치가 있으면 로드한다.
        """
        if self._neural_model is None:
            from brain_engine.config_loader import ConfigLoader
            from brain_engine.model import HybridConfig, HybridRuleNeuralModel

            cl = self.config_loader or ConfigLoader(auto_reload=False)
            config = HybridConfig(config_loader=cl)
            self._neural_model = HybridRuleNeuralModel(
                config=config, config_loader=cl
            )

            # 저장된 가중치 로드 (우선순위: multitask > nli > nsmc)
            if self._neural_model_path is None:
                from pathlib import Path

                candidate_paths = [
                    Path("models/korean_encoder_multitask.pt"),
                    Path("models/korean_encoder_nli.pt"),
                    Path("models/korean_encoder_nsmc.pt"),
                ]
                for p in candidate_paths:
                    if p.exists():
                        self._neural_model_path = str(p)
                        break

            if self._neural_model_path:
                import torch

                ckpt = torch.load(self._neural_model_path, map_location="cpu")
                if "encoder" in ckpt:
                    self._neural_model.encoder.load_state_dict(ckpt["encoder"])
                if "nli_head" in ckpt:
                    self._neural_model.nli_head.load_state_dict(
                        ckpt["nli_head"]
                    )
                if "sentiment_head" in ckpt:
                    self._neural_model.sentiment_head.load_state_dict(
                        ckpt["sentiment_head"]
                    )

        return self._neural_model

    def bind_neural_model(self, model: object, model_path: Optional[str] = None) -> None:
        """외부에서 신경망 모델을 주입한다.

        Args:
            model: HybridRuleNeuralModel 인스턴스
            model_path: 가중치 파일 경로 (메타 정보용)
        """
        with self._lock:
            self._neural_model = model
            self._neural_model_path = model_path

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
    #                                                                   → 경험 저장 → 학습 → 피드백 → 코드 수정
    # ------------------------------------------------------------------

    def run_full_pipeline(
        self,
        problem_text: str,
        lang: str = "ko",
        session_id: Optional[str] = None,
        user_id: Optional[str] = None,
        use_external_tools: bool = False,
    ) -> PipelineResult:
        """
        전체 파이프라인을 순차적으로 실행한다.

        1. 인지 사이클 실행 (기존 코드베이스, 바인딩된 경우)
        2. 논리 추론 (인과 관계, 모순, 가설 검증)
        3. 메타인지 평가 (추론 결과 신뢰도 평가)
        4. 코드 생성 (메타인지 결과 기반 보완 코드 생성)
        5. 자기 개선 (성능 기록 및 개선 제안)
        6. 경험 저장 (에피소딕 메모리)
        7. 온라인 학습 (경험 기반 파라미터 적응)
        8. 외부 도구 연동 (선택)
        9. 인간 피드백 수집 인터페이스 제공
        10. 코드 수정 분석 (자기 코드 분석)

        Args:
            problem_text: 분석할 문제 텍스트
            lang: 언어 코드
            session_id: 세션 ID (생략 시 자동 생성)
            user_id: 사용자 ID (피드백 연동용)
            use_external_tools: 외부 도구 사용 여부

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

            # 2.5단계: 신경망 추론 (인코더 + NLI/감성 헤드)
            neural_result = None
            try:
                model = self.neural_model
                model.eval()
                import torch as _torch

                with _torch.no_grad():
                    ids = _torch.tensor(
                        [simple_tokenize_for_model(problem_text, config.vocab_size)],
                        dtype=_torch.long,
                    )
                    mask = _torch.tensor([[1] * ids.size(1)], dtype=_torch.long)
                    output = model(ids, mask, texts=[problem_text], langs=[lang])
                    neural_result = {
                        "nli_logits": output["nli_logits"].tolist()[0],
                        "sentiment_logits": output["sentiment_logits"].tolist()[0],
                        "confidence": float(output["confidence"].item()),
                    }
                    context.results["neural_inference"] = neural_result
            except Exception as exc:  # pragma: no cover - 방어 코드
                context.results["neural_inference_error"] = str(exc)

            # 신경망 신뢰도를 메타인지 신뢰도에 보정 (가중 평균)
            neural_confidence = (
                neural_result["confidence"] if neural_result else 0.0
            )
            base_confidence = (
                cycle_result.final_confidence if cycle_result else 0.7
            )
            # 신경망 신뢰도가 있으면 30% 반영, 없으면 기존 값 사용
            confidence = (
                0.7 * base_confidence + 0.3 * neural_confidence
                if neural_result
                else base_confidence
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

            # 6단계: 경험 저장 (에피소딕 메모리)
            outcome = "success" if assessment.is_reliable else "partial"
            episode_id = self.episodic_memory.store_experience(
                problem_text=problem_text,
                solution_text=result.summary,
                outcome=outcome,
                confidence=assessment.accuracy_estimate,
                context=f"session:{session_id}",
                tags=[lang, "pipeline"],
                importance=assessment.accuracy_estimate,
            )
            context.results["episodic_memory"] = {
                "episode_id": episode_id,
                "outcome": outcome,
            }

            # 유사한 과거 경험 회상
            similar_experiences = self.episodic_memory.recall_successful_only(
                problem_text, top_k=3
            )
            result.episodic_recall = [e.to_dict() for e in similar_experiences]

            # 7단계: 온라인 학습 (경험 기반 파라미터 적응)
            learning_result = self.online_learner.update_from_experience(
                problem_text=problem_text,
                solution_text=result.summary,
                outcome=outcome,
                confidence=assessment.accuracy_estimate,
                parameter_name="confidence_threshold",
            )
            result.online_learning = {
                "parameter": "confidence_threshold",
                "old_value": 0.6,  # 기본값 (실제 값은 온라인 학습기에서 조회 가능)
                "new_value": learning_result,
            }

            # 8단계: 외부 도구 연동 (선택)
            if use_external_tools:
                # 계산기 예시 (실제 사용 시에는 문제 분석 결과에 따라 도구 선택)
                tool_result = self.external_tool_manager.call_tool(
                    "calculator",
                    {"expression": "2 + 2"},
                    user_id=user_id,
                )
                result.tool_execution = {
                    "tool": "calculator",
                    "success": tool_result.success,
                    "output": tool_result.output,
                    "error": tool_result.error,
                }

            # 9단계: 인간 피드백 수집 인터페이스 (예측 보상 기록)
            output_id = f"output_{session_id}"
            self.human_feedback.record_reward_prediction(
                output_id=output_id,
                predicted_reward=assessment.accuracy_estimate,
                features={
                    "causal_count": float(len(causal_relations)),
                    "contradiction_count": float(len(contradictions)),
                    "metacognition_confidence": assessment.confidence,
                },
            )
            result.human_feedback = {
                "output_id": output_id,
                "predicted_reward": assessment.accuracy_estimate,
            }

            # 10단계: 코드 수정 분석 (자기 코드 분석)
            # 자신이 생성한 코드에 대해 문제점 분석
            if result.generated_code:
                code_issues = self.code_modifier.analyze_source(
                    result.generated_code.get("code", ""),
                    file_path=f"generated_{session_id}.py",
                )
                result.code_modification = {
                    "issues_found": len(code_issues),
                    "issues": [i.to_dict() for i in code_issues],
                }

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
                f"경험 저장: {episode_id}, "
                f"온라인 학습: {learning_result:.3f}, "
                f"과거 경험 회상: {len(similar_experiences)}건"
            )

            # 상태 영속성 연동
            if self.enable_persistence and self._persistence is not None:
                try:
                    self._save_state(session_id)
                except Exception as exc:  # pragma: no cover - 방어 코드
                    context.results["persistence_error"] = str(exc)

            return result

    # ------------------------------------------------------------------
    # 인간 피드백 제출
    # ------------------------------------------------------------------

    def submit_human_feedback(
        self,
        output_id: str,
        rating: float,
        user_id: Optional[str] = None,
        accuracy_rating: Optional[float] = None,
        usefulness_rating: Optional[float] = None,
        comment: Optional[str] = None,
        correction: Optional[str] = None,
        context: Optional[str] = None,
    ) -> str:
        """
        사용자 피드백을 제출한다.

        Args:
            output_id: 평가 대상 출력 ID
            rating: 전체 평점 (1.0 ~ 5.0)
            user_id: 사용자 ID (선택)
            accuracy_rating: 정확도 평점 (선택)
            usefulness_rating: 유용성 평점 (선택)
            comment: 코멘트 (선택)
            correction: 사용자 수정된 정답 (선택)
            context: 피드백 맥락 (선택)

        Returns:
            str: 생성된 피드백 ID
        """
        with self._lock:
            # 피드백 → 온라인 러너 콜백 연결 (최초 1회)
            if self.human_feedback.on_feedback_callback is None:
                self.human_feedback.on_feedback_callback = self._on_human_feedback

            return self.human_feedback.submit_feedback(
                output_id=output_id,
                rating=rating,
                user_id=user_id,
                accuracy_rating=accuracy_rating,
                usefulness_rating=usefulness_rating,
                comment=comment,
                correction=correction,
                context=context,
            )

    def _on_human_feedback(
        self,
        feedback_id: str,
        rating: float,
        accuracy_rating: Optional[float],
        usefulness_rating: Optional[float],
        context: Optional[str],
    ) -> None:
        """
        인간 피드백이 제출될 때 호출되는 콜백.
        온라인 러너에 보상을 기록하고, 신경망 재학습 필요 여부를 확인한다.
        """
        # 평점을 0~1 범위의 보상으로 변환
        reward = max(0.0, min(1.0, (rating - 1.0) / 4.0))

        # 정확도 평점이 있으면 가중 반영
        if accuracy_rating is not None:
            reward = 0.6 * reward + 0.4 * max(0.0, min(1.0, (accuracy_rating - 1.0) / 4.0))

        # 온라인 러너에 보상 기록
        self.online_learner.update_with_reward(
            parameter_name="confidence_threshold",
            reward=reward,
            context=context or f"feedback:{feedback_id}",
        )

        # 신경망 재학습 필요 여부 확인
        signal = self.online_learner.get_neural_adaptation_signal()
        if signal["should_retrain"]:
            self._neural_retrain_needed = True

    # ------------------------------------------------------------------
    # 외부 도구 연동
    # ------------------------------------------------------------------

    def call_external_tool(
        self,
        tool_name: str,
        arguments: dict,
        user_id: Optional[str] = None,
    ):
        """외부 도구를 호출한다."""
        with self._lock:
            return self.external_tool_manager.call_tool(
                tool_name=tool_name,
                arguments=arguments,
                user_id=user_id,
            )

    # ------------------------------------------------------------------
    # 코드 수정
    # ------------------------------------------------------------------

    def analyze_own_code(
        self, file_path: str
    ) -> list[dict]:
        """자신의 코드 파일을 분석해 문제점을 탐지한다."""
        with self._lock:
            issues = self.code_modifier.analyze_file(file_path)
            return [i.to_dict() for i in issues]

    def propose_code_refactoring(
        self,
        file_path: str,
        issue_type: Optional[str] = None,
    ) -> list[dict]:
        """코드 리팩토링 제안을 생성한다."""
        with self._lock:
            changes = self.code_modifier.propose_refactoring(
                file_path, issue_type
            )
            return [c.to_dict() for c in changes]

    def apply_code_change(
        self,
        change: dict,
        verify: bool = True,
    ) -> bool:
        """코드 변경을 적용한다."""
        with self._lock:
            from brain_engine.code_modifier import CodeChange

            cc = CodeChange(
                change_id=change["change_id"],
                file_path=change["file_path"],
                change_type=change["change_type"],
                description=change["description"],
                old_code=change["old_code"],
                new_code=change["new_code"],
                applied=change.get("applied", False),
                applied_at=change.get("applied_at"),
                rollback_available=change.get("rollback_available", True),
                verification_passed=change.get("verification_passed", False),
            )
            return self.code_modifier.apply_change(cc, verify=verify)

    def rollback_code_change(self, change_id: str) -> bool:
        """코드 변경을 롤백한다."""
        with self._lock:
            return self.code_modifier.rollback_change(change_id)

    # ------------------------------------------------------------------
    # 모듈 간 이벤트 연동
    # ------------------------------------------------------------------

    def on_reasoning_complete(
        self, causal_relations: list[dict]
    ) -> list[dict]:
        """추론 완료 이벤트 핸들러."""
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
        """개선 제안을 대상 모듈의 실제 파라미터에 자동 적용한다."""
        with self._lock:
            proposal = None
            for p in self.self_improvement.get_proposals():
                if p.proposal_id == proposal_id:
                    proposal = p
                    break

            if proposal is None or proposal.applied:
                return False

            success = self.self_improvement.apply_proposal(proposal_id)
            if not success:
                self.self_improvement.set_proposal_result(
                    proposal_id, "failure"
                )
                return False

            if auto_apply:
                param_applied = self._apply_proposal_to_module(
                    target_module, proposal
                )
                if not param_applied:
                    self.self_improvement.set_proposal_result(
                        proposal_id, "applied_no_param"
                    )
                    return True

            self.self_improvement.set_proposal_result(proposal_id, "success")
            return True

    def _apply_proposal_to_module(
        self, target_module: str, proposal: "ImprovementProposal"
    ) -> bool:
        """개선 제안을 대상 모듈의 실제 파라미터에 반영한다."""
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
                    self.code_generator.default_indent = str(
                        proposal.after_value
                    )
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

            if target_module == "online_learner":
                if proposal.area == "learning_rate":
                    self.online_learner.learning_rate = float(
                        proposal.after_value
                    )
                    return True
                if proposal.area == "reward_discount":
                    self.online_learner.reward_discount = float(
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
            "episodic_memory": self.episodic_memory.to_dict(),
            "online_learner": self.online_learner.to_dict(),
            "external_tool_manager": self.external_tool_manager.to_dict(),
            "human_feedback": self.human_feedback.to_dict(),
            "code_modifier": self.code_modifier.to_dict(),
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

        save_fn = getattr(self._persistence, "save_state", None)
        if save_fn is not None:
            save_fn(state)
        else:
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
            if "episodic_memory" in state:
                self.episodic_memory.set_state(state["episodic_memory"])
            if "online_learner" in state:
                self.online_learner.set_state(state["online_learner"])
            if "external_tool_manager" in state:
                self.external_tool_manager.set_state(state["external_tool_manager"])
            if "human_feedback" in state:
                self.human_feedback.set_state(state["human_feedback"])
            if "code_modifier" in state:
                self.code_modifier.set_state(state["code_modifier"])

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
                "episodic_memory": self.episodic_memory.to_dict(),
                "online_learner": self.online_learner.to_dict(),
                "external_tool_manager": self.external_tool_manager.to_dict(),
                "human_feedback": self.human_feedback.to_dict(),
                "code_modifier": self.code_modifier.to_dict(),
            }

    def get_context(self, session_id: str) -> Optional[OrchestrationContext]:
        """세션 ID로 실행 컨텍스트를 조회한다."""
        with self._lock:
            return self._contexts.get(session_id)

    def clear_contexts(self) -> None:
        """모든 실행 컨텍스트를 초기화한다."""
        with self._lock:
            self._contexts.clear()

    def get_system_stats(self) -> dict:
        """전체 시스템 통계를 반환한다."""
        with self._lock:
            return {
                "active_sessions": len(self._contexts),
                "reasoner_stats": self.reasoner.get_state()
                if hasattr(self.reasoner, "get_state")
                else {},
                "metacognition_metrics": self.metacognition.get_metrics().to_dict()
                if hasattr(self.metacognition.get_metrics(), "to_dict")
                else str(self.metacognition.get_metrics()),
                "self_improvement_stats": self.self_improvement.get_state()
                if hasattr(self.self_improvement, "get_state")
                else {},
                "episodic_memory_stats": self.episodic_memory.get_stats(),
                "online_learner_stats": self.online_learner.get_stats(),
                "external_tool_stats": self.external_tool_manager.get_stats(),
                "human_feedback_stats": self.human_feedback.get_stats(),
                "code_modifier_stats": self.code_modifier.get_stats(),
            }
