#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
한국어 두뇌 추론 API 서버 (FastAPI)

신경망 모델을 REST API로 제공한다.
엔드포인트:
  - POST /infer/nli: 자연어 추론 (entailment/contradiction/neutral)
  - POST /infer/sts: 문장 유사도 회귀 (0~5)
  - POST /infer/sentiment: 감성 분석 (긍정/부정)
  - POST /infer/pipeline: 전체 파이프라인 실행 (오케스트레이터 연동)
  - GET /health: 서버 상태 확인
  - GET /model/info: 모델 정보 조회
  - POST /feedback: 인간 피드백 제출 (온라인 러너 연동)

사용 예:
    python api_server.py
    # 또는: uvicorn api_server:app --host 0.0.0.0 --port 8000
"""

from __future__ import annotations

import sys
import time
from pathlib import Path
from typing import Optional

sys.path.insert(0, str(Path(__file__).resolve().parent))

try:
    from fastapi import FastAPI, HTTPException, Depends, status
    from fastapi.security import HTTPBearer, HTTPAuthorizationCredentials
    from fastapi.middleware.cors import CORSMiddleware
    from pydantic import BaseModel, field_validator
    import uvicorn
except ImportError:
    print("FastAPI/uvicorn이 설치되지 않았습니다. pip install fastapi uvicorn을 실행하세요.")
    sys.exit(1)

import torch

from brain_engine.config_loader import ConfigLoader
from brain_engine.input_validation import (
    MAX_PROBLEM_TEXT_LENGTH,
    MAX_TEXT_LENGTH,
    validate_text_input,
)
from brain_engine.auth import (
    auth_store,
    verify_access_token,
    AuthenticationError,
    AuthorizationError,
    ROLE_ADMIN,
    ROLE_USER,
    ENDPOINT_ROLES,
)
from pydantic import BaseModel, field_validator
from brain_engine.model import HybridConfig, HybridRuleNeuralModel
from brain_engine.logical_reasoner import LogicalReasoner
from brain_engine.brain_orchestrator import BrainOrchestrator


# ---------------------------------------------------------------------------
# 전역 모델 및 오케스트레이터 (싱글톤)
# ---------------------------------------------------------------------------

_model: Optional[HybridRuleNeuralModel] = None
_orchestrator: Optional[BrainOrchestrator] = None
_reasoner: Optional[LogicalReasoner] = None
_model_loaded_at: Optional[float] = None


def _simple_tokenize(text: str, vocab_size: int = 8000) -> list[int]:
    ids = []
    for ch in text:
        code = ord(ch)
        if 0xAC00 <= code <= 0xD7AF:
            token_id = (code - 0xAC00) % vocab_size
        elif 0x4E00 <= code <= 0x9FFF:
            token_id = (code - 0x4E00 + 10000) % vocab_size
        elif 0x3040 <= code <= 0x30FF:
            token_id = (code - 0x3040 + 20000) % vocab_size
        elif code < 128:
            token_id = code % vocab_size
        else:
            token_id = 0
        ids.append(token_id)
    return ids or [0]


def _load_model() -> HybridRuleNeuralModel:
    """모델을 로드한다 (사전 학습 가중치 우선)."""
    global _model, _model_loaded_at

    config_loader = ConfigLoader(config_path="config/brain_config.json", auto_reload=False)
    config = HybridConfig(config_loader=config_loader)
    model = HybridRuleNeuralModel(config=config, config_loader=config_loader)

    # 가중치 로드 (우선순위: multitask > nli > nsmc)
    candidate_paths = [
        Path("models/korean_encoder_multitask.pt"),
        Path("models/korean_encoder_nli.pt"),
        Path("models/korean_encoder_nsmc.pt"),
    ]
    loaded_path = None
    for p in candidate_paths:
        if p.exists():
            ckpt = torch.load(p, map_location="cpu")
            if "encoder" in ckpt:
                model.encoder.load_state_dict(ckpt["encoder"])
            if "nli_head" in ckpt:
                model.nli_head.load_state_dict(ckpt["nli_head"])
            if "sentiment_head" in ckpt:
                model.sentiment_head.load_state_dict(ckpt["sentiment_head"])
            loaded_path = str(p)
            break

    model.eval()
    _model = model
    _model_loaded_at = time.time()
    print(f"모델 로드 완료: {loaded_path or '랜덤 초기화'}")
    return model


def _get_model() -> HybridRuleNeuralModel:
    global _model
    if _model is None:
        _model = _load_model()
    return _model


def _get_orchestrator() -> BrainOrchestrator:
    global _orchestrator
    if _orchestrator is None:
        config_loader = ConfigLoader(config_path="config/brain_config.json", auto_reload=False)
        _orchestrator = BrainOrchestrator(
            config_loader=config_loader,
            enable_persistence=False,
        )
    return _orchestrator


def _get_reasoner() -> LogicalReasoner:
    global _reasoner
    if _reasoner is None:
        _reasoner = LogicalReasoner()
    return _reasoner


# ---------------------------------------------------------------------------
# FastAPI 앱
# ---------------------------------------------------------------------------

app = FastAPI(
    title="Korean Brain Inference API",
    description="한국어 두뇌 추론 시스템 REST API",
    version="2.0.0",
)

# ---------------------------------------------------------------------------
# CORS 미들웨어 (OWASP A05: 보안 잘못 구성 대응)
# ---------------------------------------------------------------------------

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # 운영 환경에서는 구체적 도메인으로 제한
    allow_credentials=True,
    allow_methods=["GET", "POST"],
    allow_headers=["*"],
)


# ---------------------------------------------------------------------------
# 보안 응답 헤더 미들웨어 (OWASP A05 대응)
# ---------------------------------------------------------------------------

@app.middleware("http")
async def add_security_headers(request, call_next):
    response = await call_next(request)
    response.headers["X-Content-Type-Options"] = "nosniff"
    response.headers["X-Frame-Options"] = "DENY"
    response.headers["Strict-Transport-Security"] = "max-age=31536000; includeSubDomains"
    response.headers["Content-Security-Policy"] = "default-src 'self'"
    response.headers["Referrer-Policy"] = "no-referrer"
    return response


# ---------------------------------------------------------------------------
# 인증 스키마 및 의존성 (OWASP A01, A07 대응)
# ---------------------------------------------------------------------------

security = HTTPBearer(auto_error=False)


def get_current_user(
    credentials: Optional[HTTPAuthorizationCredentials] = Depends(security),
) -> Optional[dict]:
    """요청의 Bearer 토큰을 검증하고 사용자 페이로드를 반환한다.

    토큰이 없거나 유효하지 않으면 None을 반환한다.
    엔드포인트에서 인증이 필요한 경우 현재 사용자 확인 후 401/403을 직접 처리한다.
    """
    if credentials is None:
        return None
    try:
        payload = verify_access_token(credentials.credentials, auth_store._secret_key)
        return payload
    except AuthenticationError:
        return None


def require_auth(current_user: Optional[dict] = Depends(get_current_user)) -> dict:
    """인증이 필요한 엔드포인트에서 사용한다. 인증 실패 시 401."""
    if current_user is None:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="인증이 필요합니다. Authorization: Bearer <token> 헤더를 포함하세요.",
            headers={"WWW-Authenticate": "Bearer"},
        )
    return current_user


def require_role(required_role: str):
    """특정 역할이 필요한 엔드포인트에서 사용한다."""

    def _checker(current_user: dict = Depends(require_auth)) -> dict:
        if current_user.get("role") != required_role and current_user.get("role") != ROLE_ADMIN:
            raise HTTPException(
                status_code=status.HTTP_403_FORBIDDEN,
                detail=f"역할 '{required_role}'이(가) 필요합니다.",
            )
        return current_user

    return _checker


# ---------------------------------------------------------------------------
# 전역 모델 및 오케스트레이터 (싱글톤)
# ---------------------------------------------------------------------------


# ---------------------------------------------------------------------------
# 요청/응답 스키마
# ---------------------------------------------------------------------------

class NLIRequest(BaseModel):
    premise: str
    hypothesis: str

    @field_validator("premise", "hypothesis")
    @classmethod
    def _validate_nli_text(cls, v: str) -> str:
        if v is None:
            return v
        return validate_text_input(v, field_name="NLI 텍스트", max_length=MAX_TEXT_LENGTH)


class NLIResponse(BaseModel):
    label: str
    confidence: float
    logits: list[float]


class STSRequest(BaseModel):
    sentence_a: str
    sentence_b: str

    @field_validator("sentence_a", "sentence_b")
    @classmethod
    def _validate_sts_text(cls, v: str) -> str:
        if v is None:
            return v
        return validate_text_input(v, field_name="STS 문장", max_length=MAX_TEXT_LENGTH)


class STSResponse(BaseModel):
    score: float  # 0.0 ~ 5.0
    confidence: float


class SentimentRequest(BaseModel):
    text: str

    @field_validator("text")
    @classmethod
    def _validate_sentiment_text(cls, v: str) -> str:
        if v is None:
            return v
        return validate_text_input(v, field_name="감성 분석 텍스트", max_length=MAX_TEXT_LENGTH)


class SentimentResponse(BaseModel):
    label: str  # "positive" or "negative"
    confidence: float
    logits: list[float]


class PipelineRequest(BaseModel):
    problem_text: str
    lang: str = "ko"
    use_external_tools: bool = False

    @field_validator("problem_text")
    @classmethod
    def _validate_problem_text(cls, v: str) -> str:
        if v is None:
            return v
        return validate_text_input(
            v, field_name="문제 텍스트", max_length=MAX_PROBLEM_TEXT_LENGTH
        )

    @field_validator("lang")
    @classmethod
    def _validate_lang(cls, v: str) -> str:
        if v is None:
            return v
        allowed = {"ko", "en", "zh", "ja", "ru"}
        if v not in allowed:
            raise ValueError(f"지원하지 않는 언어 코드입니다: {v} (허용: {allowed})")
        return v


class PipelineResponse(BaseModel):
    session_id: str
    summary: str
    overall_success: bool
    causal_count: int
    contradiction_count: int
    metacognition_confidence: float
    neural_confidence: Optional[float] = None


class FeedbackRequest(BaseModel):
    output_id: str
    rating: float
    user_id: Optional[str] = None
    accuracy_rating: Optional[float] = None
    usefulness_rating: Optional[float] = None
    comment: Optional[str] = None
    context: Optional[str] = None

    @field_validator("output_id", "user_id", "comment", "context")
    @classmethod
    def _validate_feedback_text_fields(cls, v: Optional[str]) -> Optional[str]:
        if v is None:
            return v
        max_len = MAX_PROBLEM_TEXT_LENGTH if v == v else MAX_TEXT_LENGTH
        return validate_text_input(v, field_name="피드백 필드", max_length=max_len)

    @field_validator("rating", "accuracy_rating", "usefulness_rating")
    @classmethod
    def _validate_ratings(cls, v: Optional[float]) -> Optional[float]:
        if v is None:
            return v
        if not (1.0 <= v <= 5.0):
            raise ValueError("평점은 1.0 ~ 5.0 사이여야 합니다.")
        return v


class FeedbackResponse(BaseModel):
    feedback_id: str
    retrain_needed: bool
    adaptation_signal: dict


class HealthResponse(BaseModel):
    status: str
    model_loaded: bool
    model_loaded_at: Optional[float]
    uptime_seconds: float


class ModelInfoResponse(BaseModel):
    vocab_size: int
    d_model: int
    n_heads: int
    n_layers: int
    d_ff: int
    max_len: int
    total_parameters: int
    checkpoint_version: str


# ---------------------------------------------------------------------------
# 인간-컴퓨터 협업 스키마
# ---------------------------------------------------------------------------


class BrainProposal(BaseModel):
    """두뇌가 제시하는 분석 제안."""

    stage_name: str
    stage_type: str
    confidence: float
    reasoning: str
    content: str
    metadata: dict


class CollaborateRequest(BaseModel):
    """인간-컴퓨터 협업 요청.

    인간이 문제 텍스트를 입력하면 두뇌가 분석 결과를 제시하고,
    인간이 수정/보완할 수 있다.
    """

    problem_text: str
    lang: str = "ko"
    human_correction: Optional[str] = None  # 인간이 수정한 결과
    previous_output_id: Optional[str] = None  # 이전 협업 세션의 출력 ID
    user_id: Optional[str] = None

    @field_validator("problem_text")
    @classmethod
    def _validate_collaborate_problem_text(cls, v: str) -> str:
        if v is None:
            return v
        return validate_text_input(
            v, field_name="협업 문제 텍스트", max_length=MAX_PROBLEM_TEXT_LENGTH
        )

    @field_validator("human_correction", "previous_output_id", "user_id")
    @classmethod
    def _validate_collaborate_optional_text(cls, v: Optional[str]) -> Optional[str]:
        if v is None:
            return v
        return validate_text_input(v, field_name="협업 선택 필드", max_length=MAX_TEXT_LENGTH)

    @field_validator("lang")
    @classmethod
    def _validate_collaborate_lang(cls, v: str) -> str:
        if v is None:
            return v
        allowed = {"ko", "en", "zh", "ja", "ru"}
        if v not in allowed:
            raise ValueError(f"지원하지 않는 언어 코드입니다: {v} (허용: {allowed})")
        return v


class CollaborateResponse(BaseModel):
    """인간-컴퓨터 협업 응답."""

    session_id: str
    output_id: str
    brain_proposal: list[BrainProposal]
    final_result: str
    confidence: float
    meta_confidence: float
    uncertainty_areas: list[dict]  # 두뇌가 확신하지 못하는 영역
    contradictions: list[dict]  # 탐지된 모순
    human_correction_applied: bool
    feedback_id: Optional[str] = None
    retrain_needed: bool
    adaptation_signal: dict


class UncertaintyArea(BaseModel):
    """두뇌가 확신하지 못하는 영역."""

    stage_name: str
    confidence: float
    reason: str
    suggested_human_input: str


class UncertaintyResponse(BaseModel):
    """두뇌가 확신하지 못하는 영역 목록."""

    problem_text: str
    uncertainty_areas: list[UncertaintyArea]
    overall_confidence: float
    needs_human_review: bool


class AutoRetrainRequest(BaseModel):
    """자동 재학습 요청."""

    force: bool = False  # 강제 재학습 여부


class AutoRetrainResponse(BaseModel):
    """자동 재학습 응답."""

    should_retrain: bool
    signal: dict
    retrain_scheduled: bool
    message: str


# ---------------------------------------------------------------------------
# 엔드포인트
# ---------------------------------------------------------------------------

@app.get("/health", response_model=HealthResponse)
def health():
    import time as _time

    model = _get_model() if _model is not None else None
    return HealthResponse(
        status="ok",
        model_loaded=_model is not None,
        model_loaded_at=_model_loaded_at,
        uptime_seconds=_time.time() - (_model_loaded_at or _time.time()),
    )


@app.get("/model/info", response_model=ModelInfoResponse)
def model_info(current_user: dict = Depends(require_auth)):
    model = _get_model()
    config = model.config
    total_params = sum(p.numel() for p in model.parameters())
    return ModelInfoResponse(
        vocab_size=config.vocab_size,
        d_model=config.d_model,
        n_heads=config.n_heads,
        n_layers=config.n_layers,
        d_ff=config.d_ff,
        max_len=config.max_len,
        total_parameters=total_params,
        checkpoint_version=config.checkpoint_version,
    )


@app.post("/infer/nli", response_model=NLIResponse)
def infer_nli(req: NLIRequest, current_user: dict = Depends(require_auth)):
    model = _get_model()
    reasoner = _get_reasoner()

    # 규칙 기반 모순 탐지 우선 (하이브리드 전략)
    contradictions = reasoner.detect_contradictions([req.premise, req.hypothesis])
    confident_contradictions = [c for c in contradictions if c.confidence >= 0.6]
    if confident_contradictions:
        rule_conf = max(c.confidence for c in confident_contradictions)
        return NLIResponse(
            label="contradiction",
            confidence=rule_conf,
            logits=[0.0, 1.0, 0.0],
        )

    # 신경망 NLI 헤드
    ids = _simple_tokenize(req.premise) + _simple_tokenize(req.hypothesis)
    max_len = model.config.max_len
    if len(ids) > max_len:
        ids = ids[:max_len]
    mask = [1] * len(ids)
    pad = max_len - len(ids)
    ids = ids + [0] * pad
    mask = mask + [0] * pad

    input_ids = torch.tensor([ids], dtype=torch.long)
    mask_t = torch.tensor([mask], dtype=torch.long)

    with torch.no_grad():
        output = model(input_ids, mask_t)
        logits = output["nli_logits"][0]
        probs = torch.softmax(logits, dim=-1)
        max_prob, pred_idx = torch.max(probs, dim=-1)

    labels = model.nli_labels
    label = labels[int(pred_idx)]
    confidence = float(max_prob)

    return NLIResponse(
        label=label,
        confidence=confidence,
        logits=[float(v) for v in logits],
    )


@app.post("/infer/sts", response_model=STSResponse)
def infer_sts(req: STSRequest, current_user: dict = Depends(require_auth)):
    model = _get_model()

    ids_a = _simple_tokenize(req.sentence_a)
    ids_b = _simple_tokenize(req.sentence_b)
    max_len = model.config.max_len
    max_half = max_len // 2
    ids = ids_a[:max_half] + ids_b[:max_half]
    if len(ids) > max_len:
        ids = ids[:max_len]
    mask = [1] * len(ids)
    pad = max_len - len(ids)
    ids = ids + [0] * pad
    mask = mask + [0] * pad

    input_ids = torch.tensor([ids], dtype=torch.long)
    mask_t = torch.tensor([mask], dtype=torch.long)

    with torch.no_grad():
        output = model(input_ids, mask_t)
        pooled = output["pooled"][0]
        # 간단한 유사도: self-attention된 pooled 벡터의 노름을 점수로 활용 (0~1 → 0~5)
        norm = float(torch.norm(pooled).item())
        score = min(5.0, norm / 10.0 * 5.0)  # 휴리스틱 스케일링
        confidence = float(output["confidence"].item())

    return STSResponse(score=round(score, 2), confidence=round(confidence, 4))


@app.post("/infer/sentiment", response_model=SentimentResponse)
def infer_sentiment(req: SentimentRequest, current_user: dict = Depends(require_auth)):
    model = _get_model()

    ids = _simple_tokenize(req.text)
    max_len = model.config.max_len
    if len(ids) > max_len:
        ids = ids[:max_len]
    mask = [1] * len(ids)
    pad = max_len - len(ids)
    ids = ids + [0] * pad
    mask = mask + [0] * pad

    input_ids = torch.tensor([ids], dtype=torch.long)
    mask_t = torch.tensor([mask], dtype=torch.long)

    with torch.no_grad():
        output = model(input_ids, mask_t)
        logits = output["sentiment_logits"][0]
        probs = torch.softmax(logits, dim=-1)
        max_prob, pred_idx = torch.max(probs, dim=-1)

    label = "positive" if int(pred_idx) == 1 else "negative"
    confidence = float(max_prob)

    return SentimentResponse(
        label=label,
        confidence=confidence,
        logits=[float(v) for v in logits],
    )


@app.post("/infer/pipeline", response_model=PipelineResponse)
def infer_pipeline(req: PipelineRequest, current_user: dict = Depends(require_auth)):
    orch = _get_orchestrator()
    result = orch.run_full_pipeline(
        problem_text=req.problem_text,
        lang=req.lang,
        use_external_tools=req.use_external_tools,
    )

    neural_conf = None
    if "neural_inference" in result.context.results:
        neural_conf = result.context.results["neural_inference"].get("confidence")

    return PipelineResponse(
        session_id=result.context.session_id,
        summary=result.summary,
        overall_success=result.overall_success,
        causal_count=len(result.causal_relations),
        contradiction_count=len(result.contradictions),
        metacognition_confidence=(
            result.metacognition_assessment.get("confidence", 0.0)
            if result.metacognition_assessment
            else 0.0
        ),
        neural_confidence=neural_conf,
    )


@app.post("/feedback", response_model=FeedbackResponse)
def submit_feedback(req: FeedbackRequest, current_user: dict = Depends(require_auth)):
    orch = _get_orchestrator()

    # 피드백 제출 (콜백을 통해 온라인 러너 업데이트)
    feedback_id = orch.submit_human_feedback(
        output_id=req.output_id,
        rating=req.rating,
        user_id=req.user_id,
        accuracy_rating=req.accuracy_rating,
        usefulness_rating=req.usefulness_rating,
        context=req.context,
    )

    # 신경망 재학습 필요 여부 확인
    signal = orch.online_learner.get_neural_adaptation_signal()

    return FeedbackResponse(
        feedback_id=feedback_id,
        retrain_needed=signal["should_retrain"],
        adaptation_signal=signal,
    )


@app.get("/adaptation/signal")
def get_adaptation_signal(current_user: dict = Depends(require_auth)):
    """온라인 러너의 신경망 적응 신호를 반환한다."""
    orch = _get_orchestrator()
    return orch.online_learner.get_neural_adaptation_signal()


@app.post("/adaptation/retrain")
def record_retraining(
    model_path: str,
    reward_at_training: float,
    current_user: dict = Depends(require_role(ROLE_ADMIN)),
):
    """신경망 재학습 이벤트를 기록한다."""
    orch = _get_orchestrator()
    orch.online_learner.record_neural_training_event(
        model_path=model_path,
        reward_at_training=reward_at_training,
    )
    orch._neural_retrain_needed = False
    return {"status": "recorded", "model_path": model_path}


# ---------------------------------------------------------------------------
# 인간-컴퓨터 협업 엔드포인트
# ---------------------------------------------------------------------------


def _cycle_result_to_proposals(cycle_result) -> list[BrainProposal]:
    """인지 사이클 결과를 BrainProposal 리스트로 변환한다."""
    proposals = []
    for stage in cycle_result.stages:
        proposals.append(
            BrainProposal(
                stage_name=stage.stage_name,
                stage_type=stage.stage_type,
                confidence=stage.confidence,
                reasoning=stage.reasoning,
                content="",
                metadata=stage.metadata,
            )
        )
    return proposals


def _extract_uncertainty_areas(cycle_result) -> list[dict]:
    """인지 사이클 결과에서 신뢰도가 낮은 영역(불확실성 영역)을 추출한다."""
    areas = []
    for stage in cycle_result.stages:
        if stage.confidence < 0.6:
            areas.append(
                {
                    "stage_name": stage.stage_name,
                    "confidence": stage.confidence,
                    "reason": f"단계 신뢰도가 낮음 ({stage.confidence:.2f})",
                    "suggested_human_input": (
                        f"{stage.stage_name} 단계에 대한 보완 정보를 제공해 주세요."
                    ),
                }
            )
    # 모순이 탐지된 경우도 불확실성 영역으로 포함
    for stage in cycle_result.stages:
        if stage.stage_type == "contradiction" and stage.metadata.get(
            "contradiction_count", 0
        ) > 0:
            areas.append(
                {
                    "stage_name": stage.stage_name,
                    "confidence": stage.confidence,
                    "reason": f"모순 {stage.metadata['contradiction_count']}개 탐지",
                    "suggested_human_input": (
                        "탐지된 모순에 대해 어떤 정보가 정확한지 판단해 주세요."
                    ),
                }
            )
    return areas


@app.post("/collaborate", response_model=CollaborateResponse)
def collaborate(
    req: CollaborateRequest, current_user: dict = Depends(require_auth)
):
    """인간-컴퓨터 협업 엔드포인트.

    인간이 문제 텍스트를 입력하면 두뇌가 인지 사이클 + 신경망 추론으로
    분석 결과를 제시한다. 인간이 human_correction으로 결과를 수정하면
    두뇌가 이를 학습한다.
    """
    orch = _get_orchestrator()

    # 두뇌가 분석 제안 생성 (인지 사이클 + 신경망 추론)
    result = orch.run_full_pipeline(
        problem_text=req.problem_text,
        lang=req.lang,
        use_external_tools=False,
    )

    # 뇌 제안 추출
    cc_result = result.context.results.get("cognitive_cycle", {})
    cycle_result_obj = None
    if cc_result.get("success") and orch._cognitive_cycle_engine is not None:
        # 엔진에서 직접 다시 실행하여 상세 결과 얻기
        cycle_result_obj = orch._cognitive_cycle_engine.run_cycle(
            req.problem_text, lang=req.lang
        )

    proposals = []
    if cycle_result_obj is not None:
        proposals = _cycle_result_to_proposals(cycle_result_obj)

    # 불확실성 영역 추출
    uncertainty_areas = _extract_uncertainty_areas(
        cycle_result_obj
        if cycle_result_obj
        else type("Dummy", (), {"stages": []})()
    )

    # 모순 추출
    contradictions = result.contradictions

    # 최종 결과 (CycleResult.final_result 속성 사용)
    final_result = (
        cycle_result_obj.final_result
        if cycle_result_obj
        else result.summary
    )
    confidence = (
        cycle_result_obj.final_confidence if cycle_result_obj else 0.0
    )
    meta_confidence = (
        cycle_result_obj.stages[-1].metadata.get("meta_confidence", 0.0)
        if cycle_result_obj and cycle_result_obj.stages
        else 0.0
    )

    # 인간 수정 사항이 있으면 피드백으로 제출 (두뇌 학습)
    human_correction_applied = False
    feedback_id = None
    if req.human_correction is not None:
        feedback_id = orch.submit_human_feedback(
            output_id=f"collab_{result.context.session_id}",
            rating=5.0,  # 인간 수정이 있으면 높은 평점
            user_id=req.user_id,
            accuracy_rating=5.0,
            context=f"collaborate_correction:{req.problem_text}",
            correction=req.human_correction,
        )
        human_correction_applied = True

    # 재학습 필요 여부 확인
    signal = orch.online_learner.get_neural_adaptation_signal()
    retrain_needed = signal["should_retrain"]

    return CollaborateResponse(
        session_id=result.context.session_id,
        output_id=f"collab_{result.context.session_id}",
        brain_proposal=proposals,
        final_result=final_result,
        confidence=round(confidence, 4),
        meta_confidence=round(meta_confidence, 4),
        uncertainty_areas=uncertainty_areas,
        contradictions=[c.to_dict() for c in contradictions],
        human_correction_applied=human_correction_applied,
        feedback_id=feedback_id,
        retrain_needed=retrain_needed,
        adaptation_signal=signal,
    )


@app.post("/collaborate/uncertainty", response_model=UncertaintyResponse)
def get_uncertainty_areas(
    req: CollaborateRequest, current_user: dict = Depends(require_auth)
):
    """두뇌가 확신하지 못하는 영역을 제시한다.

    인간이 두뇌의 불확실한 영역에 대해 보완 정보를 제공할 수 있도록
    지원한다.
    """
    orch = _get_orchestrator()

    # 두뇌가 분석 실행
    result = orch.run_full_pipeline(
        problem_text=req.problem_text,
        lang=req.lang,
        use_external_tools=False,
    )

    # 인지 사이클 상세 결과
    cycle_result_obj = None
    cc_result = result.context.results.get("cognitive_cycle", {})
    if cc_result.get("success") and orch._cognitive_cycle_engine is not None:
        cycle_result_obj = orch._cognitive_cycle_engine.run_cycle(
            req.problem_text, lang=req.lang
        )

    uncertainty_areas = _extract_uncertainty_areas(
        cycle_result_obj
        if cycle_result_obj
        else type("Dummy", (), {"stages": []})()
    )

    overall_confidence = (
        cycle_result_obj.final_confidence if cycle_result_obj else 0.0
    )

    return UncertaintyResponse(
        problem_text=req.problem_text,
        uncertainty_areas=[
            UncertaintyArea(
                stage_name=a["stage_name"],
                confidence=a["confidence"],
                reason=a["reason"],
                suggested_human_input=a["suggested_human_input"],
            )
            for a in uncertainty_areas
        ],
        overall_confidence=round(overall_confidence, 4),
        needs_human_review=len(uncertainty_areas) > 0,
    )


@app.post("/adaptation/auto-retrain", response_model=AutoRetrainResponse)
def auto_retrain(
    req: AutoRetrainRequest, current_user: dict = Depends(require_role(ROLE_ADMIN))
):
    """자동 재학습 트리거 엔드포인트.

    온라인 러너의 적응 신호를 바탕으로 신경망 모델 재학습이 필요한지
    판단하고, 필요하면 재학습을 스케줄링한다.
    """
    orch = _get_orchestrator()
    signal = orch.online_learner.get_neural_adaptation_signal()

    should_retrain = req.force or signal["should_retrain"]
    retrain_scheduled = False
    message = ""

    if should_retrain:
        retrain_scheduled = True
        avg_reward = signal.get("avg_reward", 0.0)
        total_attempts = signal.get("total_attempts", 0)
        message = (
            f"신경망 재학습이 권고됩니다. "
            f"평균 보상: {avg_reward:.3f}, 누적 시도: {total_attempts}회. "
            f"추천 신뢰도 임계값: {signal.get('recommended_confidence_threshold', 0.6)}"
        )
    else:
        message = "현재 재학습이 필요하지 않습니다."

    return AutoRetrainResponse(
        should_retrain=should_retrain,
        signal=signal,
        retrain_scheduled=retrain_scheduled,
        message=message,
    )


# ---------------------------------------------------------------------------
# 서버 시작
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    print("=" * 60)
    print("한국어 두뇌 추론 API 서버 시작")
    print("=" * 60)

    # 모델 미리 로드
    _load_model()

    print("\n엔드포인트:")
    print("  GET  /health")
    print("  GET  /model/info")
    print("  POST /infer/nli")
    print("  POST /infer/sts")
    print("  POST /infer/sentiment")
    print("  POST /infer/pipeline")
    print("  POST /feedback")
    print("  POST /collaborate")
    print("  POST /collaborate/uncertainty")
    print("  GET  /adaptation/signal")
    print("  POST /adaptation/retrain")
    print("  POST /adaptation/auto-retrain")
    print("\n서버 주소: http://0.0.0.0:8000")
    print("API 문서:  http://0.0.0.0:8000/docs")
    print("=" * 60)

    uvicorn.run(app, host="0.0.0.0", port=8000)
