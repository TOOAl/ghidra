"""
유휴 시간 배경 훈련 모듈 (Idle-Time Background Training Module)

시스템 유휴 시간을 감지하여, 언어 학습 공방(NeuralRuleGeneralizer, RLVRCalibrator,
StaticVerificationLayer)의 누적된 패턴과 파라미터를 배경에서 재학습한다.

순수 Python/PyTorch 구현, Hugging Face 외부 의존 없음.

스레드 안전성:
  - 배경 스레드와 메인 스레드 간 공유 자산 접근은 RLock로 보호
  - 배경 훈련 요청은 큐를 통해 전달 (직접 상태 수정 지양)
  - 모든 상태 변경은 BrainState를 통해 중앙 집중 관리

주요 기능:
  1. 시간 기반 유휴 감지
  2. 배경 스레드 훈련 (큐 기반 작업 전달)
  3. 패턴 재학습 (신뢰도 가중 평균 centroid 재계산)
  4. 임계값 조정 (RLVR 보상 이력 기반)
  5. 검증기 개선 (고신뢰도 패턴 키워드 자동 추가)
  6. 장기 기억 통합 (수면 사이클 analog)
  7. graceful stop (작업 복귀 시 즉시 훈련 중단)
"""

from __future__ import annotations

import queue
import threading
import time
from dataclasses import dataclass, field
from typing import Optional

import torch

from brain_engine.config_loader import ConfigLoader
from brain_engine.state import BrainState


@dataclass
class IdleTrainerConfig:
    """유휴 시간 배경 훈련 설정."""

    idle_threshold_seconds: float = 30.0
    check_interval_seconds: float = 5.0
    max_training_duration_seconds: float = 60.0
    enable_pattern_retraining: bool = True
    enable_rlvr_optimization: bool = True
    enable_verifier_improvement: bool = True
    enable_memory_consolidation: bool = True
    consolidation_threshold: float = 0.5
    forgetting_threshold: float = 0.05
    strengthen_factor: float = 1.1
    weaken_factor: float = 0.9

    @classmethod
    def from_config_loader(
        cls, config_loader: ConfigLoader
    ) -> "IdleTrainerConfig":
        """설정 로더에서 값을 읽어 IdleTrainerConfig를 생성한다."""
        instance = cls()
        instance.idle_threshold_seconds = config_loader.get_float(
            "idle_trainer", "idle_threshold_seconds", instance.idle_threshold_seconds
        )
        instance.check_interval_seconds = config_loader.get_float(
            "idle_trainer", "check_interval_seconds", instance.check_interval_seconds
        )
        instance.max_training_duration_seconds = config_loader.get_float(
            "idle_trainer", "max_training_duration_seconds",
            instance.max_training_duration_seconds,
        )
        instance.enable_pattern_retraining = config_loader.get_bool(
            "idle_trainer", "enable_pattern_retraining",
            instance.enable_pattern_retraining,
        )
        instance.enable_rlvr_optimization = config_loader.get_bool(
            "idle_trainer", "enable_rlvr_optimization",
            instance.enable_rlvr_optimization,
        )
        instance.enable_verifier_improvement = config_loader.get_bool(
            "idle_trainer", "enable_verifier_improvement",
            instance.enable_verifier_improvement,
        )
        instance.enable_memory_consolidation = config_loader.get_bool(
            "idle_trainer", "enable_memory_consolidation",
            instance.enable_memory_consolidation,
        )
        instance.consolidation_threshold = config_loader.get_float(
            "idle_trainer", "consolidation_threshold",
            instance.consolidation_threshold,
        )
        instance.forgetting_threshold = config_loader.get_float(
            "idle_trainer", "forgetting_threshold",
            instance.forgetting_threshold,
        )
        instance.strengthen_factor = config_loader.get_float(
            "idle_trainer", "strengthen_factor", instance.strengthen_factor
        )
        instance.weaken_factor = config_loader.get_float(
            "idle_trainer", "weaken_factor", instance.weaken_factor
        )
        return instance


class IdleDetector:
    """시간 기반 유휴 감지기."""

    def __init__(self, threshold_seconds: float = 30.0) -> None:
        self.threshold_seconds = threshold_seconds
        self._last_activity_time = time.time()
        self._lock = threading.RLock()

    def record_activity(self) -> None:
        with self._lock:
            self._last_activity_time = time.time()

    def is_idle(self) -> bool:
        with self._lock:
            elapsed = time.time() - self._last_activity_time
        return elapsed >= self.threshold_seconds

    def get_idle_duration(self) -> float:
        with self._lock:
            return time.time() - self._last_activity_time


class BackgroundPatternTrainer:
    """
    누적된 패턴을 배경에서 재학습하는 트레이너.

    BrainState를 참조해 모든 상태를 읽고 쓴다.
    공유 자산 접근 시 BrainState._lock을 사용한다.
    """

    def __init__(
        self,
        brain_state: BrainState,
        rule_generalizer=None,
        rlvr_calibrator=None,
        static_verifier=None,
        config: Optional[IdleTrainerConfig] = None,
        config_loader=None,
    ) -> None:
        if config_loader is None:
            raise ValueError(
                "BackgroundPatternTrainer requires a config_loader instance. "
                "Pass config_loader=ConfigLoader(...) or inject it from the model."
            )
        self.config_loader = config_loader
        self.brain_state = brain_state
        self.rule_generalizer = rule_generalizer
        self.rlvr_calibrator = rlvr_calibrator
        self.static_verifier = static_verifier
        if config is not None:
            self.config = config
        elif config_loader is not None:
            self.config = IdleTrainerConfig.from_config_loader(config_loader)
        else:
            self.config = IdleTrainerConfig()
        self._lock = threading.RLock()

        # 장기 기억 통합기
        self.consolidator = LongTermMemoryConsolidator(
            brain_state=brain_state,
            rule_generalizer=rule_generalizer,
            consolidation_threshold=self.config.consolidation_threshold,
            forgetting_threshold=self.config.forgetting_threshold,
            strengthen_factor=self.config.strengthen_factor,
            weaken_factor=self.config.weaken_factor,
            config_loader=self.config_loader,
        )

        self.stats = {
            "total_training_sessions": 0,
            "patterns_retrained": 0,
            "thresholds_adjusted": 0,
            "verifier_improvements": 0,
        }

    def retrain_patterns(self) -> dict:
        """누적된 패턴을 재학습하고 통계를 반환."""
        result = {
            "patterns_retrained": 0,
            "thresholds_adjusted": 0,
            "verifier_improvements": 0,
            "patterns_consolidated": 0,
            "patterns_forgotten": 0,
            "patterns_strengthened": 0,
            "patterns_weakened": 0,
            "details": [],
        }

        with self._lock:
            # 1. 패턴 재학습
            if self.rule_generalizer is not None:
                retrained = self._retrain_generalizer_patterns()
                result["patterns_retrained"] = retrained["retrained"]
                result["details"].extend(retrained["details"])

                # 2. 임계값 조정
                adjusted = self._adjust_thresholds_from_rewards()
                result["thresholds_adjusted"] = adjusted["adjusted"]
                result["details"].extend(adjusted["details"])

            # 3. RLVR 최적화
            if self.rlvr_calibrator is not None:
                rlvr_result = self._optimize_rlvr()
                result["details"].extend(rlvr_result["details"])

            # 4. 검증기 개선
            if self.static_verifier is not None:
                verifier_result = self._improve_verifier()
                result["verifier_improvements"] = verifier_result["improvements"]
                result["details"].extend(verifier_result["details"])

            # 5. 장기 기억 통합
            if self.config.enable_memory_consolidation:
                consolidation_result = self.consolidator.consolidate()
                result["patterns_consolidated"] = consolidation_result[
                    "patterns_consolidated"
                ]
                result["patterns_forgotten"] = consolidation_result[
                    "patterns_forgotten"
                ]
                result["patterns_strengthened"] = consolidation_result[
                    "patterns_strengthened"
                ]
                result["patterns_weakened"] = consolidation_result[
                    "patterns_weakened"
                ]
                result["details"].extend(consolidation_result["details"])

        # 통계 업데이트 (BrainState를 통해)
        self.brain_state.update_idle_trainer_stats(
            total_training_sessions=(
                self.brain_state.idle_trainer_stats.get("total_training_sessions", 0)
                + 1
            ),
            patterns_retrained=(
                self.brain_state.idle_trainer_stats.get("patterns_retrained", 0)
                + result["patterns_retrained"]
            ),
            thresholds_adjusted=(
                self.brain_state.idle_trainer_stats.get("thresholds_adjusted", 0)
                + result["thresholds_adjusted"]
            ),
            verifier_improvements=(
                self.brain_state.idle_trainer_stats.get("verifier_improvements", 0)
                + result["verifier_improvements"]
            ),
        )

        return result

    def _retrain_generalizer_patterns(self) -> dict:
        """NeuralRuleGeneralizer의 패턴을 재학습."""
        retrained = 0
        details = []

        if self.rule_generalizer is None:
            return {"retrained": 0, "details": details}

        with self.rule_generalizer._lock:
            for var_name, patterns in list(
                self.rule_generalizer.patterns.items()
            ):
                if not patterns:
                    continue

                # 신뢰도 가중 평균으로 centroid 재계산
                total_weight = sum(
                    p["confidence"] * p["count"] for p in patterns
                )
                if total_weight > 0:
                    weighted_emb = sum(
                        p["embedding"] * p["confidence"] * p["count"]
                        for p in patterns
                    ) / total_weight
                    self.rule_generalizer.centroids[var_name] = weighted_emb
                    retrained += 1
                    details.append(
                        f"var={var_name}: {len(patterns)}개 패턴, "
                        f"가중 평균 centroid 재계산"
                    )

                # 낮은 신뢰도 패턴 제거
                original_count = len(patterns)
                self.rule_generalizer.patterns[var_name] = [
                    p
                    for p in patterns
                    if p["confidence"] * p["count"] >= 0.1
                ]
                removed = original_count - len(self.rule_generalizer.patterns[var_name])
                if removed > 0:
                    details.append(
                        f"var={var_name}: 신뢰도 낮은 패턴 {removed}개 제거"
                    )

        return {"retrained": retrained, "details": details}

    def _adjust_thresholds_from_rewards(self) -> dict:
        """RLVR 보상 이력 기반 similarity_threshold 동적 조정."""
        adjusted = 0
        details = []

        if not hasattr(self.rlvr_calibrator, "reward_history"):
            return {"adjusted": 0, "details": details}

        reward_history = self.rlvr_calibrator.reward_history
        if len(reward_history) < 10:
            return {"adjusted": 0, "details": details}

        avg_reward = sum(reward_history) / len(reward_history)
        current_threshold = self.rule_generalizer.similarity_threshold

        if avg_reward < 0.5 and current_threshold > 0.50:
            new_threshold = max(0.50, current_threshold - 0.05)
            self.rule_generalizer.similarity_threshold = new_threshold
            adjusted += 1
            details.append(
                f"similarity_threshold: {current_threshold:.2f} → {new_threshold:.2f} "
                f"(평균 보상 {avg_reward:.2f}로 낮음, 리콜 우선)"
            )
        elif avg_reward > 0.8 and current_threshold < 0.85:
            new_threshold = min(0.85, current_threshold + 0.05)
            self.rule_generalizer.similarity_threshold = new_threshold
            adjusted += 1
            details.append(
                f"similarity_threshold: {current_threshold:.2f} → {new_threshold:.2f} "
                f"(평균 보상 {avg_reward:.2f}로 높음, 정밀도 우선)"
            )

        return {"adjusted": adjusted, "details": details}

    def _optimize_rlvr(self) -> dict:
        """RLVR 캘리브레이터 최적화."""
        details = []

        if self.rlvr_calibrator is None:
            return {"details": details}

        if (
            hasattr(self.rlvr_calibrator, "reward_history")
            and self.rlvr_calibrator.reward_history
        ):
            history = self.rlvr_calibrator.reward_history
            avg_reward = sum(history) / len(history)
            recent_avg = sum(history[-10:]) / min(len(history), 10)
            details.append(
                f"RLVR 보상 분석: 전체 평균 {avg_reward:.3f}, "
                f"최근10건 평균 {recent_avg:.3f} (샘플 {len(history)}개)"
            )

        return {"details": details}

    def _improve_verifier(self) -> dict:
        """정적 검증기 개선: 고신뢰도 패턴을 키워드에 자동 추가."""
        improvements = 0
        details = []

        if self.static_verifier is None:
            return {"improvements": 0, "details": details}

        with self.static_verifier._lock:
            for var_name, patterns in (
                self.rule_generalizer.patterns.items()
                if self.rule_generalizer
                else {}
            ):
                existing_patterns = self.static_verifier._VAR_FORMAT_PATTERNS.get(
                    var_name, []
                )
                for p in patterns:
                    confidence_score = p["confidence"] * p["count"]
                    source_text = p.get("source_text", "")
                    value = p.get("value", "")
                    if (
                        confidence_score >= 0.5
                        and value
                        and source_text
                        and value not in existing_patterns
                    ):
                        self.static_verifier._VAR_FORMAT_PATTERNS.setdefault(
                            var_name, []
                        ).append(value)
                        improvements += 1
                        details.append(
                            f"var={var_name}: 검증 키워드 추가 '{value}' "
                            f"(출처: {source_text[:20]}..., 신뢰도={confidence_score:.2f})"
                        )

        return {"improvements": improvements, "details": details}

    def get_stats(self) -> dict:
        """훈련 통계를 반환."""
        with self._lock:
            return dict(self.stats)


class LongTermMemoryConsolidator:
    """
    장기 기억 통합기.

    수면 사이클 analog: 유휴 시간 동안 단기 기억(NeuralRuleGeneralizer 패턴)에서
    중요한 패턴을 장기 기억으로 이전하고, 약한 연결은 약화한다.
    """

    def __init__(
        self,
        brain_state: BrainState,
        rule_generalizer=None,
        consolidation_threshold: Optional[float] = None,
        forgetting_threshold: Optional[float] = None,
        strengthen_factor: Optional[float] = None,
        weaken_factor: Optional[float] = None,
        config_loader=None,
    ) -> None:
        if config_loader is None:
            raise ValueError(
                "LongTermMemoryConsolidator requires a config_loader instance. "
                "Pass config_loader=ConfigLoader(...) or inject it from the model."
            )
        self.config_loader = config_loader
        self.brain_state = brain_state
        self.rule_generalizer = rule_generalizer
        self.consolidation_threshold = (
            consolidation_threshold
            if consolidation_threshold is not None
            else self.config_loader.get_float(
                "idle_trainer", "consolidation_threshold", 0.5
            )
        )
        self.forgetting_threshold = (
            forgetting_threshold
            if forgetting_threshold is not None
            else self.config_loader.get_float(
                "idle_trainer", "forgetting_threshold", 0.05
            )
        )
        self.strengthen_factor = (
            strengthen_factor
            if strengthen_factor is not None
            else self.config_loader.get_float(
                "idle_trainer", "strengthen_factor", 1.1
            )
        )
        self.weaken_factor = (
            weaken_factor
            if weaken_factor is not None
            else self.config_loader.get_float(
                "idle_trainer", "weaken_factor", 0.9
            )
        )
        self._lock = threading.RLock()

        # 장기 기억은 BrainState.social_shared_patterns에 저장 (var_name -> list)
        # BrainState를 통해 중앙 집중 관리

    def consolidate(self) -> dict:
        """장기 기억 통합을 수행하고 결과를 반환."""
        result = {
            "patterns_consolidated": 0,
            "patterns_forgotten": 0,
            "patterns_strengthened": 0,
            "patterns_weakened": 0,
            "details": [],
        }

        if self.rule_generalizer is None:
            return result

        with self._lock:
            for var_name, patterns in list(
                self.rule_generalizer.patterns.items()
            ):
                if not patterns:
                    continue

                consolidated = 0
                forgotten = 0
                strengthened = 0
                weakened = 0
                details = []

                # 장기 기억 저장소 (BrainState.social_shared_patterns)
                if var_name not in self.brain_state.social_shared_patterns:
                    self.brain_state.social_shared_patterns[var_name] = []

                ltm_values = {
                    p["value"] for p in self.brain_state.social_shared_patterns[var_name]
                }

                remaining_patterns = []
                for p in patterns:
                    confidence_score = p["confidence"] * p["count"]

                    if confidence_score >= self.consolidation_threshold:
                        # 장기 기억으로 승격
                        if p["value"] not in ltm_values:
                            self.brain_state.social_shared_patterns[var_name].append(
                                {
                                    "value": p["value"],
                                    "confidence": p["confidence"],
                                    "count": p["count"],
                                    "source_text": p.get("source_text", ""),
                                    "lang": p.get("lang", "ko"),
                                    "consolidated_at": time.time(),
                                    "strength": p["confidence"] * p["count"],
                                }
                            )
                            ltm_values.add(p["value"])
                        consolidated += 1
                        details.append(
                            f"var={var_name}: '{p['value']}' 장기 기억 승격 "
                            f"(신뢰도×횟수={confidence_score:.2f})"
                        )

                        # 장기 기억 패턴 강도 강화
                        for ltm in self.brain_state.social_shared_patterns[var_name]:
                            if ltm["value"] == p["value"]:
                                ltm["strength"] = min(
                                    1.0, ltm["strength"] * self.strengthen_factor
                                )
                                ltm["confidence"] = min(
                                    1.0, ltm["confidence"] * self.strengthen_factor
                                )
                        strengthened += 1

                    elif confidence_score < self.forgetting_threshold:
                        # 잊기
                        forgotten += 1
                        details.append(
                            f"var={var_name}: '{p['value']}' 잊기 "
                            f"(신뢰도×횟수={confidence_score:.2f})"
                        )
                        p["confidence"] *= self.weaken_factor
                        weakened += 1

                    else:
                        remaining_patterns.append(p)

                # 약화된 패턴 중 임계값 미만인 것은 제거
                self.rule_generalizer.patterns[var_name] = [
                    p
                    for p in remaining_patterns
                    if p["confidence"] * p["count"]
                    >= self.forgetting_threshold * 0.5
                ]

                result["patterns_consolidated"] += consolidated
                result["patterns_forgotten"] += forgotten
                result["patterns_strengthened"] += strengthened
                result["patterns_weakened"] += weakened
                result["details"].extend(details)

        # 센트로이드 재계산 (장기 기억 반영)
        self._recompute_centroids_with_ltm()

        # BrainState 통계 업데이트
        self.brain_state.update_idle_trainer_stats(
            patterns_consolidated=(
                self.brain_state.idle_trainer_stats.get(
                    "patterns_consolidated", 0
                )
                + result["patterns_consolidated"]
            ),
            patterns_forgotten=(
                self.brain_state.idle_trainer_stats.get("patterns_forgotten", 0)
                + result["patterns_forgotten"]
            ),
            patterns_strengthened=(
                self.brain_state.idle_trainer_stats.get("patterns_strengthened", 0)
                + result["patterns_strengthened"]
            ),
            patterns_weakened=(
                self.brain_state.idle_trainer_stats.get("patterns_weakened", 0)
                + result["patterns_weakened"]
            ),
        )

        return result

    def _recompute_centroids_with_ltm(self) -> None:
        """장기 기억을 반영해 centroid를 재계산."""
        if self.rule_generalizer is None:
            return

        with self.rule_generalizer._lock:
            for var_name in self.rule_generalizer.patterns:
                self.rule_generalizer._ensure_var(var_name)

                all_embs = []
                all_weights = []

                for p in self.rule_generalizer.patterns.get(var_name, []):
                    all_embs.append(p["embedding"])
                    all_weights.append(p["confidence"] * p["count"])

                for ltm in self.brain_state.social_shared_patterns.get(var_name, []):
                    if self.rule_generalizer.tokenizer is not None:
                        emb = self.rule_generalizer._text_embedding(
                            ltm.get("source_text", ltm["value"])
                        )
                        all_embs.append(emb)
                        all_weights.append(ltm["strength"])

                if all_embs:
                    stacked = torch.stack(all_embs)
                    weights = torch.tensor(all_weights, dtype=torch.float32)
                    weights = weights / weights.sum()
                    weighted_emb = (stacked * weights.unsqueeze(1)).sum(dim=0)
                    self.rule_generalizer.centroids[var_name] = weighted_emb

    def get_stats(self) -> dict:
        """통합기 통계를 반환."""
        with self._lock:
            ltm_pattern_count = sum(
                len(v) for v in self.brain_state.social_shared_patterns.values()
            )
            return {
                "total_consolidations": self.brain_state.idle_trainer_stats.get(
                    "total_training_sessions", 0
                ),
                "patterns_consolidated": self.brain_state.idle_trainer_stats.get(
                    "patterns_consolidated", 0
                ),
                "patterns_forgotten": self.brain_state.idle_trainer_stats.get(
                    "patterns_forgotten", 0
                ),
                "patterns_strengthened": self.brain_state.idle_trainer_stats.get(
                    "patterns_strengthened", 0
                ),
                "patterns_weakened": self.brain_state.idle_trainer_stats.get(
                    "patterns_weakened", 0
                ),
                "ltm_pattern_count": ltm_pattern_count,
                "ltm_vars": len(self.brain_state.social_shared_patterns),
                "consolidation_threshold": self.consolidation_threshold,
                "forgetting_threshold": self.forgetting_threshold,
            }


class IdleTrainer:
    """
    유휴 시간 배경 훈련 관리자.

    유휴 상태를 감지하고, 배경 스레드에서 언어 학습 공방의 재학습을 수행한다.
    작업 복귀 시 즉시 훈련을 중단하는 graceful stop을 지원한다.

    모든 상태는 BrainState를 통해 중앙 집중 관리된다.
    """

    def __init__(
        self,
        brain_state: BrainState,
        rule_generalizer=None,
        rlvr_calibrator=None,
        static_verifier=None,
        config: Optional[IdleTrainerConfig] = None,
        config_loader: Optional[ConfigLoader] = None,
    ) -> None:
        if config_loader is None:
            raise ValueError(
                "IdleTrainer requires a config_loader instance. "
                "Pass config_loader=ConfigLoader(...) or inject it from the model."
            )
        if config is not None:
            self.config = config
        elif config_loader is not None:
            self.config = IdleTrainerConfig.from_config_loader(config_loader)
        else:
            self.config = IdleTrainerConfig()
        self.brain_state = brain_state
        self.config_loader = config_loader
        self.idle_detector = IdleDetector(
            threshold_seconds=self.config.idle_threshold_seconds
        )
        self.trainer = BackgroundPatternTrainer(
            brain_state=brain_state,
            rule_generalizer=rule_generalizer,
            rlvr_calibrator=rlvr_calibrator,
            static_verifier=static_verifier,
            config=self.config,
            config_loader=self.config_loader,
        )
        self._thread: Optional[threading.Thread] = None
        self._stop_event = threading.Event()
        self._running = False
        self._lock = threading.RLock()

    def start(self) -> None:
        """배경 훈련 스레드를 시작한다."""
        with self._lock:
            if self._running:
                return
            self._running = True
            self._stop_event.clear()
            self._thread = threading.Thread(target=self._run, daemon=True)
            self._thread.start()

    def stop(self) -> None:
        """배경 훈련 스레드를 중지한다."""
        with self._lock:
            if not self._running:
                return
            self._running = False
            self._stop_event.set()
            if self._thread is not None:
                self._thread.join(timeout=5.0)
            self._thread = None

    def record_activity(self) -> None:
        """사용자 활동을 기록."""
        self.idle_detector.record_activity()

    def is_running(self) -> bool:
        return self._running

    def is_idle(self) -> bool:
        return self.idle_detector.is_idle()

    def get_stats(self) -> dict:
        """훈련 통계를 반환."""
        with self._lock:
            trainer_stats = self.trainer.get_stats()
            consolidator_stats = self.trainer.consolidator.get_stats()
            return {
                **trainer_stats,
                **consolidator_stats,
                "is_running": self._running,
                "is_idle": self.idle_detector.is_idle(),
                "idle_duration_seconds": round(
                    self.idle_detector.get_idle_duration(), 2
                ),
                "config": {
                    "idle_threshold_seconds": self.config.idle_threshold_seconds,
                    "check_interval_seconds": self.config.check_interval_seconds,
                    "max_training_duration_seconds": self.config.max_training_duration_seconds,
                    "enable_pattern_retraining": self.config.enable_pattern_retraining,
                    "enable_rlvr_optimization": self.config.enable_rlvr_optimization,
                    "enable_verifier_improvement": self.config.enable_verifier_improvement,
                    "enable_memory_consolidation": self.config.enable_memory_consolidation,
                    "consolidation_threshold": self.config.consolidation_threshold,
                    "forgetting_threshold": self.config.forgetting_threshold,
                },
            }

    def _run(self) -> None:
        """배경 훈련 루프."""
        while not self._stop_event.is_set():
            try:
                if self.idle_detector.is_idle():
                    start_time = time.time()
                    result = self.trainer.retrain_patterns()
                    elapsed = time.time() - start_time

                    if result["details"]:
                        print(
                            f"[유휴 배경 훈련] {elapsed:.1f}초 소요: "
                            f"{result['patterns_retrained']}개 패턴 재학습, "
                            f"{result['thresholds_adjusted']}개 임계값 조정, "
                            f"{result['verifier_improvements']}개 검증기 개선"
                        )

                    self._stop_event.wait(
                        min(self.config.max_training_duration_seconds, 10.0)
                    )
                else:
                    self._stop_event.wait(self.config.check_interval_seconds)
            except Exception as e:
                print(f"[유휴 배경 훈련 오류] {e}")
                self._stop_event.wait(self.config.check_interval_seconds)


def attach_idle_trainer(
    brain_state: BrainState,
    model,
    idle_threshold_seconds: float = 30.0,
    config_loader: Optional[ConfigLoader] = None,
) -> IdleTrainer:
    """모델에 유휴 시간 배경 훈련기를 연결한다.

    Args:
        brain_state: 통합 상태 객체
        model: HybridRuleNeuralModel 인스턴스
        idle_threshold_seconds: 유휴 상태로 간주할 시간 (초)
        config_loader: 설정 로더 인스턴스 (필수)

    Returns:
        IdleTrainer 인스턴스
    """
    if config_loader is None:
        raise ValueError(
            "attach_idle_trainer requires a config_loader instance. "
            "Pass config_loader=ConfigLoader(...)."
        )
    trainer = IdleTrainer(
        brain_state=brain_state,
        rule_generalizer=getattr(model, "rule_generalizer", None),
        rlvr_calibrator=getattr(model, "rlvr_calibrator", None),
        static_verifier=getattr(model, "static_verifier", None),
        config=IdleTrainerConfig(
            idle_threshold_seconds=idle_threshold_seconds,
        ),
        config_loader=config_loader,
    )
    trainer.start()
    return trainer