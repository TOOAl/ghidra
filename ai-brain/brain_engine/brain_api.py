"""
외부 API 인터페이스 모듈 (Brain API Interface)

두뇌 기능을 외부 프로그램에서 호출할 수 있도록 하는 인터페이스를 제공한다.
순수 Python 구현, 외부 웹 프레임워크 의존 없이 함수 기반 API로 동작한다.

주요 기능:
  - extract(text, lang): 텍스트에서 엔티티 추출
  - predict(input_ids, mask, texts, langs): 하이브리드 예측 수행
  - cognitive_cycle(problem_text, lang): 인지 사이클 8단계 실행
  - mood_state(): 현재 기분 상태 조회
  - brain_health(): 두뇌 전체 건강도 조회
  - idle_trainer_start/stop: 유휴 시간 배경 훈련 제어
  - memory_consolidate(): 장기 기억 통합 수동 실행
  - get_stats(): 두뇌 통계 조회
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Any, Optional

import torch

from brain_engine.config_loader import ConfigLoader


def _get_hybrid_modules():
    """순환 임포트를 피하기 위한 지연 임포트."""
    from brain_engine.hybrid_rule_neural import (
        HybridRuleNeuralModel,
        MetacognitionModule,
    )
    from brain_engine.predict import hybrid_predict
    return HybridRuleNeuralModel, MetacognitionModule, hybrid_predict


def _get_subword_tokenizer():
    from brain_engine.subword_tokenizer import SubwordTokenizer
    return SubwordTokenizer


@dataclass
class BrainAPIResult:
    """API 호출 결과."""

    success: bool
    data: dict[str, Any]
    error: Optional[str] = None
    timestamp: float = field(default_factory=time.time)
    processing_time_ms: float = 0.0


class BrainAPI:
    """
    두뇌 외부 연동 API.

    HybridRuleNeuralModel을 래핑해 외부 프로그램에서 호출할 수 있는
    간단한 함수 기반 인터페이스를 제공한다.

    사용 예:
        api = BrainAPI(model)
        result = api.extract("오늘 학교에서 공부해요", lang="ko")
        if result.success:
            print(result.data)
    """

    def __init__(
        self,
        model: "HybridRuleNeuralModel",
        tokenizer: Optional["SubwordTokenizer"] = None,
    ) -> None:
        self.model = model
        self.tokenizer = tokenizer
        self.call_count = 0
        self.call_history: list[dict] = []

    def _record_call(self, method: str, success: bool, processing_time_ms: float) -> None:
        """API 호출 이력을 기록."""
        self.call_count += 1
        self.call_history.append(
            {
                "timestamp": time.time(),
                "method": method,
                "success": success,
                "processing_time_ms": processing_time_ms,
            }
        )
        if len(self.call_history) > 10000:
            self.call_history = self.call_history[-10000:]

    def extract(
        self,
        text: str,
        lang: str = "ko",
        apply_verification: bool = True,
    ) -> BrainAPIResult:
        """텍스트에서 엔티티를 추출한다."""
        start = time.time()
        try:
            result = self.model.rule_extractor.extract(
                text, lang=lang, apply_verification=apply_verification
            )
            serializable = {
                var: [val, conf] for var, (val, conf) in result.items()
            }
            elapsed = (time.time() - start) * 1000
            self._record_call("extract", True, elapsed)
            return BrainAPIResult(
                success=True,
                data={
                    "text": text,
                    "lang": lang,
                    "entities": serializable,
                },
                processing_time_ms=elapsed,
            )
        except Exception as e:
            elapsed = (time.time() - start) * 1000
            self._record_call("extract", False, elapsed)
            return BrainAPIResult(
                success=False,
                data={},
                error=str(e),
                processing_time_ms=elapsed,
            )

    def predict(
        self,
        texts: list[str],
        langs: list[str],
        input_ids: Optional[list[list[int]]] = None,
        mask: Optional[list[list[int]]] = None,
    ) -> BrainAPIResult:
        """하이브리드 예측을 수행한다."""
        start = time.time()
        try:
            _, _, hybrid_predict_fn = _get_hybrid_modules()
            SubwordTokenizer = _get_subword_tokenizer()

            if input_ids is None or mask is None:
                if self.tokenizer is None:
                    return BrainAPIResult(
                        success=False,
                        data={},
                        error="토크나이저가 설정되지 않아 input_ids와 mask를 직접 제공해야 합니다",
                    )
                ids_list = []
                mask_list = []
                for text in texts:
                    ids = self.tokenizer.encode(text, add_special=True)
                    ids_list.append(ids)
                    mask_list.append([1] * len(ids))
                max_len = max(len(ids) for ids in ids_list)
                for i in range(len(ids_list)):
                    pad = max_len - len(ids_list[i])
                    ids_list[i] = ids_list[i] + [0] * pad
                    mask_list[i] = mask_list[i] + [0] * pad
                input_ids = ids_list
                mask = mask_list

            input_tensor = torch.tensor(input_ids, dtype=torch.long)
            mask_tensor = torch.tensor(mask, dtype=torch.long)

            preds = hybrid_predict_fn(
                self.model,
                input_tensor,
                mask_tensor,
                texts=texts,
                langs=langs,
            )

            elapsed = (time.time() - start) * 1000
            self._record_call("predict", True, elapsed)
            return BrainAPIResult(
                success=True,
                data={
                    "predictions": preds,
                    "num_samples": len(preds),
                },
                processing_time_ms=elapsed,
            )
        except Exception as e:
            elapsed = (time.time() - start) * 1000
            self._record_call("predict", False, elapsed)
            return BrainAPIResult(
                success=False,
                data={},
                error=str(e),
                processing_time_ms=elapsed,
            )

    def cognitive_cycle(
        self,
        problem_text: str,
        lang: str = "ko",
    ) -> BrainAPIResult:
        """인지 사이클 8단계를 실행한다."""
        start = time.time()
        try:
            _, MetacognitionModule, _ = _get_hybrid_modules()

            if self.model.cognitive_cycle_engine is None:
                self.model.init_cognitive_cycle_engine(lang=lang)

            result = self.model.run_cognitive_cycle(problem_text, lang=lang)

            meta = MetacognitionModule(lang=lang)
            reflection = meta.reflect(result, problem_text)

            elapsed = (time.time() - start) * 1000
            self._record_call("cognitive_cycle", True, elapsed)

            stages_data = []
            for s in result.stages:
                stages_data.append(
                    {
                        "stage_name": s.stage_name,
                        "stage_type": s.stage_type,
                        "confidence": s.confidence,
                        "reasoning": s.reasoning,
                        "fragment_ids": s.fragment_ids,
                        "metadata": s.metadata,
                    }
                )

            return BrainAPIResult(
                success=True,
                data={
                    "cycle_id": result.cycle_id,
                    "problem_text": result.problem_text,
                    "lang": result.lang,
                    "success": result.success,
                    "final_result": result.final_result,
                    "final_confidence": result.final_confidence,
                    "total_time_ms": result.total_time_ms,
                    "error_message": result.error_message,
                    "stages": stages_data,
                    "metacognition": reflection,
                },
                processing_time_ms=elapsed,
            )
        except Exception as e:
            elapsed = (time.time() - start) * 1000
            self._record_call("cognitive_cycle", False, elapsed)
            return BrainAPIResult(
                success=False,
                data={},
                error=str(e),
                processing_time_ms=elapsed,
            )

    def mood_state(self) -> BrainAPIResult:
        """현재 기분 상태를 조회한다."""
        start = time.time()
        try:
            m = self.model.brain_state.mood
            config_loader = self.model.config_loader
            mood_cfg = config_loader.get_section("mood")
            # mood dynamics weights from config
            ib_cfg = mood_cfg.get("inference_bonus", {})
            focus_w = float(ib_cfg.get("focus_weight", 0.35))
            stability_w = float(ib_cfg.get("stability_weight", 0.25))
            fatigue_w = float(ib_cfg.get("fatigue_weight", 0.25))
            curiosity_w = float(ib_cfg.get("curiosity_weight", 0.15))
            overall_health = round(
                focus_w * m.focus
                + stability_w * m.stability
                + fatigue_w * (1.0 - m.fatigue)
                + curiosity_w * m.curiosity,
                3,
            )
            inference_bonus_cfg = mood_cfg.get("inference_bonus", {})
            ib_focus_weight = float(inference_bonus_cfg.get("focus_weight", 0.3))
            ib_focus_center = float(inference_bonus_cfg.get("focus_center", 0.5))
            ib_fatigue_weight = float(inference_bonus_cfg.get("fatigue_weight", 0.4))
            ib_fatigue_center = float(inference_bonus_cfg.get("fatigue_center", 0.3))
            ib_min = float(inference_bonus_cfg.get("min", 0.5))
            ib_max = float(inference_bonus_cfg.get("max", 1.5))
            inference_bonus = round(
                1.0 + ib_focus_weight * (m.focus - ib_focus_center) - ib_fatigue_weight * (m.fatigue - ib_fatigue_center),
                3,
            )
            lr_cfg = mood_cfg.get("learning_rate_modifier", {})
            lr_fatigue_weight = float(lr_cfg.get("fatigue_weight", 0.3))
            lr_curiosity_weight = float(lr_cfg.get("curiosity_weight", 0.2))
            lr_curiosity_center = float(lr_cfg.get("curiosity_center", 0.5))
            lr_min = float(lr_cfg.get("min", 0.5))
            lr_max = float(lr_cfg.get("max", 1.5))
            lr_modifier = round(
                max(lr_min, min(lr_max, 1.0 - lr_fatigue_weight * m.fatigue + lr_curiosity_weight * (m.curiosity - lr_curiosity_center))),
                3,
            )
            summary = {
                "focus": round(m.focus, 3),
                "fatigue": round(m.fatigue, 3),
                "curiosity": round(m.curiosity, 3),
                "stability": round(m.stability, 3),
                "overall_health": overall_health,
                "inference_bonus": round(max(ib_min, min(ib_max, inference_bonus)), 3),
                "learning_rate_modifier": lr_modifier,
                "ready_for_inference": m.fatigue < 0.85 and m.focus > 0.2,
                "ready_for_training": m.fatigue < 0.9,
                "history_length": 0,
            }
            elapsed = (time.time() - start) * 1000
            self._record_call("mood_state", True, elapsed)
            return BrainAPIResult(
                success=True,
                data=summary,
                processing_time_ms=elapsed,
            )
        except Exception as e:
            elapsed = (time.time() - start) * 1000
            self._record_call("mood_state", False, elapsed)
            return BrainAPIResult(
                success=False,
                data={},
                error=str(e),
                processing_time_ms=elapsed,
            )

    def brain_health(self) -> BrainAPIResult:
        """두뇌 전체 건강도를 조회한다."""
        start = time.time()
        try:
            m = self.model.brain_state.mood
            config_loader = self.model.config_loader
            mood_cfg = config_loader.get_section("mood")
            ib_cfg = mood_cfg.get("inference_bonus", {})
            focus_w = float(ib_cfg.get("focus_weight", 0.35))
            stability_w = float(ib_cfg.get("stability_weight", 0.25))
            fatigue_w = float(ib_cfg.get("fatigue_weight", 0.25))
            curiosity_w = float(ib_cfg.get("curiosity_weight", 0.15))
            overall_health = round(
                focus_w * m.focus
                + stability_w * m.stability
                + fatigue_w * (1.0 - m.fatigue)
                + curiosity_w * m.curiosity,
                3,
            )
            ib_cfg = mood_cfg.get("inference_bonus", {})
            inference_bonus = round(
                max(
                    float(ib_cfg.get("min", 0.5)),
                    min(
                        float(ib_cfg.get("max", 1.5)),
                        1.0
                        + float(ib_cfg.get("focus_weight", 0.3)) * (m.focus - float(ib_cfg.get("focus_center", 0.5)))
                        - float(ib_cfg.get("fatigue_weight", 0.4)) * (m.fatigue - float(ib_cfg.get("fatigue_center", 0.3))),
                    ),
                ),
                3,
            )
            lr_cfg = mood_cfg.get("learning_rate_modifier", {})
            lr_modifier = round(
                max(
                    float(lr_cfg.get("min", 0.5)),
                    min(
                        float(lr_cfg.get("max", 1.5)),
                        1.0
                        - float(lr_cfg.get("fatigue_weight", 0.3)) * m.fatigue
                        + float(lr_cfg.get("curiosity_weight", 0.2)) * (m.curiosity - float(lr_cfg.get("curiosity_center", 0.5))),
                    ),
                ),
                3,
            )
            cycle_stats = {}
            if self.model.cognitive_cycle_engine is not None:
                cycle_stats = self.model.cognitive_cycle_engine.get_stats()

            verifier_stats = self.model.static_verifier.get_stats()
            generalizer_stats = self.model.rule_generalizer.get_stats()

            idle_stats = {}
            if self.model.idle_trainer is not None:
                idle_stats = self.model.idle_trainer.get_stats()

            elapsed = (time.time() - start) * 1000
            self._record_call("brain_health", True, elapsed)
            return BrainAPIResult(
                success=True,
                data={
                    "overall_health": overall_health,
                    "mood_state": {
                        "focus": round(m.focus, 3),
                        "fatigue": round(m.fatigue, 3),
                        "curiosity": round(m.curiosity, 3),
                        "stability": round(m.stability, 3),
                    },
                    "inference_bonus": inference_bonus,
                    "learning_rate_modifier": lr_modifier,
                    "ready_for_inference": m.fatigue < 0.85 and m.focus > 0.2,
                    "ready_for_training": m.fatigue < 0.9,
                    "cycle_stats": cycle_stats,
                    "verifier_stats": verifier_stats,
                    "generalizer_stats": generalizer_stats,
                    "idle_trainer_stats": idle_stats,
                    "api_call_count": self.call_count,
                },
                processing_time_ms=elapsed,
            )
        except Exception as e:
            elapsed = (time.time() - start) * 1000
            self._record_call("brain_health", False, elapsed)
            return BrainAPIResult(
                success=False,
                data={},
                error=str(e),
                processing_time_ms=elapsed,
            )

    def idle_trainer_start(self, idle_threshold_seconds: float = 30.0) -> BrainAPIResult:
        """유휴 시간 배경 훈련을 시작한다."""
        start = time.time()
        try:
            trainer = self.model.start_idle_trainer(
                idle_threshold_seconds=idle_threshold_seconds
            )
            elapsed = (time.time() - start) * 1000
            self._record_call("idle_trainer_start", True, elapsed)
            return BrainAPIResult(
                success=True,
                data={
                    "started": trainer is not None,
                    "idle_threshold_seconds": idle_threshold_seconds,
                },
                processing_time_ms=elapsed,
            )
        except Exception as e:
            elapsed = (time.time() - start) * 1000
            self._record_call("idle_trainer_start", False, elapsed)
            return BrainAPIResult(
                success=False,
                data={},
                error=str(e),
                processing_time_ms=elapsed,
            )

    def idle_trainer_stop(self) -> BrainAPIResult:
        """유휴 시간 배경 훈련을 중지한다."""
        start = time.time()
        try:
            self.model.stop_idle_trainer()
            elapsed = (time.time() - start) * 1000
            self._record_call("idle_trainer_stop", True, elapsed)
            return BrainAPIResult(
                success=True,
                data={"stopped": True},
                processing_time_ms=elapsed,
            )
        except Exception as e:
            elapsed = (time.time() - start) * 1000
            self._record_call("idle_trainer_stop", False, elapsed)
            return BrainAPIResult(
                success=False,
                data={},
                error=str(e),
                processing_time_ms=elapsed,
            )

    def memory_consolidate(self) -> BrainAPIResult:
        """장기 기억 통합을 수동으로 실행한다."""
        start = time.time()
        try:
            if self.model.idle_trainer is None:
                return BrainAPIResult(
                    success=False,
                    data={},
                    error="유휴 트레이너가 시작되지 않음",
                )
            result = self.model.idle_trainer.trainer.consolidator.consolidate()
            elapsed = (time.time() - start) * 1000
            self._record_call("memory_consolidate", True, elapsed)
            return BrainAPIResult(
                success=True,
                data=result,
                processing_time_ms=elapsed,
            )
        except Exception as e:
            elapsed = (time.time() - start) * 1000
            self._record_call("memory_consolidate", False, elapsed)
            return BrainAPIResult(
                success=False,
                data={},
                error=str(e),
                processing_time_ms=elapsed,
            )

    def get_stats(self) -> BrainAPIResult:
        """API 호출 통계를 조회한다."""
        start = time.time()
        try:
            elapsed = (time.time() - start) * 1000
            self._record_call("get_stats", True, elapsed)
            return BrainAPIResult(
                success=True,
                data={
                    "total_calls": self.call_count,
                    "recent_calls": self.call_history[-10:],
                },
                processing_time_ms=elapsed,
            )
        except Exception as e:
            elapsed = (time.time() - start) * 1000
            self._record_call("get_stats", False, elapsed)
            return BrainAPIResult(
                success=False,
                data={},
                error=str(e),
                processing_time_ms=elapsed,
            )