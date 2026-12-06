"""
통합 상태 관리 모듈 (Unified State Management)

두뇌의 모든 상태를 단일 BrainState 객체로 집중 관리한다.
모듈 간 상태 분산을 해소하고, 저장/복원, 스레드 안전성을 보장한다.

순수 Python 구현, 외부 의존 없음.
"""

from __future__ import annotations

import threading
import time
from dataclasses import dataclass, field, asdict
from typing import Any, Optional


@dataclass
class MoodStateRecord:
    """기분 상태 스냅샷 (직렬화 가능)."""

    focus: float = 0.7
    fatigue: float = 0.3
    curiosity: float = 0.6
    stability: float = 0.7
    updated_at: float = field(default_factory=time.time)

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: dict) -> "MoodStateRecord":
        return cls(**{k: v for k, v in d.items() if k in cls.__dataclass_fields__})


@dataclass
class CuriosityItemRecord:
    """호기심 버퍼 항목 (직렬화 가능)."""

    text: str
    lang: str
    curiosity_score: float
    timestamp: float = field(default_factory=time.time)
    exploration_count: int = 0
    resolved: bool = False
    source: str = "user_input"


@dataclass
class GeneralizerPatternRecord:
    """규칙 일반화기 패턴 (직렬화 가능)."""

    value: str
    embedding: list[float]
    confidence: float
    count: int
    source_text: str
    lang: str


@dataclass
class BrainState:
    """
    두뇌의 통합 상태.

    모든 모듈은 이 객체를 통해 상태를 읽고 쓴다.
    스레드 안전성을 위해 내부적으로 RLock을 사용한다.

    [락 순서 규칙 (Lock Ordering)]
    데드락 방지를 위해 모든 모듈은 다음 순서로 락을 획득해야 한다:
      1. BrainState._lock (최상위 상태 락)
      2. 모듈별 락 (예: StaticVerificationLayer._lock, NeuralRuleGeneralizer._lock)
      3. 하위 개체 락 (예: IdleDetector._lock)

    BrainState._lock을 이미 보유한 상태에서 모듈별 락을 획득하는 것은 허용되지만,
    그 반대 (모듈별 락 → BrainState._lock)는 금지된다.
    """

    # --- 기분 상태 ---
    mood: MoodStateRecord = field(default_factory=MoodStateRecord)

    # --- 호기심 엔진 ---
    curiosity_threshold: float = 0.6
    curiosity_buffer: list[CuriosityItemRecord] = field(default_factory=list)
    curiosity_stats: dict[str, Any] = field(
        default_factory=lambda: {
            "total_items": 0,
            "resolved_items": 0,
            "avg_curiosity": 0.0,
            "explorations_triggered": 0,
        }
    )

    # --- 규칙 일반화기 ---
    generalizer_patterns: dict[str, list[GeneralizerPatternRecord]] = field(
        default_factory=dict
    )
    generalizer_centroids: dict[str, list[float]] = field(default_factory=dict)
    generalizer_similarity_threshold: float = 0.75
    generalizer_stats: dict[str, Any] = field(default_factory=dict)

    # --- 정적 검증기 ---
    verifier_stats: dict[str, Any] = field(
        default_factory=lambda: {
            "total_verified": 0,
            "passed": 0,
            "failed": 0,
            "confidence_adjusted": 0,
        }
    )
    verifier_var_format_patterns: dict[str, list[str]] = field(default_factory=dict)

    # --- 인지 사이클 ---
    cognitive_cycle_stats: dict[str, Any] = field(
        default_factory=lambda: {
            "total_cycles": 0,
            "successful_cycles": 0,
            "failed_cycles": 0,
            "avg_stage_confidence": 0.0,
        }
    )

    # --- 유휴 트레이너 ---
    idle_trainer_stats: dict[str, Any] = field(
        default_factory=lambda: {
            "total_training_sessions": 0,
            "patterns_retrained": 0,
            "thresholds_adjusted": 0,
            "verifier_improvements": 0,
            "patterns_consolidated": 0,
            "patterns_forgotten": 0,
            "patterns_strengthened": 0,
            "patterns_weakened": 0,
        }
    )

    # --- 사회적 상호작용 ---
    social_agents: dict[str, dict[str, Any]] = field(default_factory=dict)
    social_trust_matrix: dict[str, dict[str, float]] = field(default_factory=dict)
    social_interactions: dict[str, dict[str, int]] = field(default_factory=dict)
    social_shared_patterns: dict[str, list[dict[str, Any]]] = field(
        default_factory=dict
    )
    social_messages: list[dict[str, Any]] = field(default_factory=list)

    # --- 메타 ---
    created_at: float = field(default_factory=time.time)
    updated_at: float = field(default_factory=time.time)

    # 스레드 안전성
    _lock: threading.RLock = field(default_factory=threading.RLock, repr=False)

    # ------------------------------------------------------------------
    # 상태 접근 헬퍼 (모든 상태 변경은 이 메서드들을 통해 수행)
    # ------------------------------------------------------------------

    def snapshot(self) -> dict:
        """현재 상태의 깊은 복사본을 반환 (직렬화 가능)."""
        with self._lock:
            return {
                "mood": self.mood.to_dict(),
                "curiosity_threshold": self.curiosity_threshold,
                "curiosity_buffer": [asdict(i) for i in self.curiosity_buffer],
                "curiosity_stats": dict(self.curiosity_stats),
                "generalizer_patterns": {
                    k: [asdict(p) for p in v]
                    for k, v in self.generalizer_patterns.items()
                },
                "generalizer_centroids": {
                    k: list(v) for k, v in self.generalizer_centroids.items()
                },
                "generalizer_similarity_threshold": self.generalizer_similarity_threshold,
                "generalizer_stats": dict(self.generalizer_stats),
                "verifier_stats": dict(self.verifier_stats),
                "verifier_var_format_patterns": dict(
                    self.verifier_var_format_patterns
                ),
                "cognitive_cycle_stats": dict(self.cognitive_cycle_stats),
                "idle_trainer_stats": dict(self.idle_trainer_stats),
                "social_agents": dict(self.social_agents),
                "social_trust_matrix": dict(self.social_trust_matrix),
                "social_interactions": dict(self.social_interactions),
                "social_shared_patterns": dict(self.social_shared_patterns),
                "social_messages": list(self.social_messages),
                "created_at": self.created_at,
                "updated_at": time.time(),
            }

    def restore(self, data: dict) -> None:
        """저장된 상태를 복원한다."""
        with self._lock:
            self.mood = MoodStateRecord.from_dict(data.get("mood", {}))
            self.curiosity_threshold = data.get("curiosity_threshold", 0.6)
            self.curiosity_buffer = [
                CuriosityItemRecord(**i)
                for i in data.get("curiosity_buffer", [])
            ]
            self.curiosity_stats = data.get("curiosity_stats", {})
            self.generalizer_patterns = {
                k: [GeneralizerPatternRecord(**p) for p in v]
                for k, v in data.get("generalizer_patterns", {}).items()
            }
            self.generalizer_centroids = {
                k: list(v) for k, v in data.get("generalizer_centroids", {}).items()
            }
            self.generalizer_similarity_threshold = data.get(
                "generalizer_similarity_threshold", 0.75
            )
            self.generalizer_stats = data.get("generalizer_stats", {})
            self.verifier_stats = data.get("verifier_stats", {})
            self.verifier_var_format_patterns = data.get(
                "verifier_var_format_patterns", {}
            )
            self.cognitive_cycle_stats = data.get("cognitive_cycle_stats", {})
            self.idle_trainer_stats = data.get("idle_trainer_stats", {})
            self.social_agents = data.get("social_agents", {})
            self.social_trust_matrix = data.get("social_trust_matrix", {})
            self.social_interactions = data.get("social_interactions", {})
            self.social_shared_patterns = data.get("social_shared_patterns", {})
            self.social_messages = data.get("social_messages", [])
            self.created_at = data.get("created_at", time.time())
            self.updated_at = time.time()

    # ------------------------------------------------------------------
    # 개별 상태 업데이트 (락 보호)
    # ------------------------------------------------------------------

    def update_mood(
        self,
        focus: Optional[float] = None,
        fatigue: Optional[float] = None,
        curiosity: Optional[float] = None,
        stability: Optional[float] = None,
    ) -> None:
        with self._lock:
            if focus is not None:
                self.mood.focus = max(0.0, min(1.0, focus))
            if fatigue is not None:
                self.mood.fatigue = max(0.0, min(1.0, fatigue))
            if curiosity is not None:
                self.mood.curiosity = max(0.0, min(1.0, curiosity))
            if stability is not None:
                self.mood.stability = max(0.0, min(1.0, stability))
            self.mood.updated_at = time.time()
            self.updated_at = time.time()

    def add_curiosity_item(self, item: CuriosityItemRecord) -> None:
        with self._lock:
            self.curiosity_buffer.append(item)
            self.curiosity_stats["total_items"] = (
                self.curiosity_stats.get("total_items", 0) + 1
            )
            self._recompute_avg_curiosity()
            self.updated_at = time.time()

    def mark_curiosity_resolved(self, index: int) -> None:
        with self._lock:
            if 0 <= index < len(self.curiosity_buffer):
                self.curiosity_buffer[index].resolved = True
                self.curiosity_stats["resolved_items"] = (
                    self.curiosity_stats.get("resolved_items", 0) + 1
                )
                self.updated_at = time.time()

    def _recompute_avg_curiosity(self) -> None:
        if self.curiosity_buffer:
            self.curiosity_stats["avg_curiosity"] = sum(
                i.curiosity_score for i in self.curiosity_buffer
            ) / len(self.curiosity_buffer)

    def set_generalizer_patterns(
        self, var_name: str, patterns: list[GeneralizerPatternRecord]
    ) -> None:
        with self._lock:
            self.generalizer_patterns[var_name] = patterns
            self.updated_at = time.time()

    def set_generalizer_centroid(self, var_name: str, centroid: list[float]) -> None:
        with self._lock:
            self.generalizer_centroids[var_name] = list(centroid)
            self.updated_at = time.time()

    def update_verifier_stats(self, **kwargs) -> None:
        with self._lock:
            self.verifier_stats.update(kwargs)
            self.updated_at = time.time()

    def update_cognitive_cycle_stats(self, **kwargs) -> None:
        with self._lock:
            self.cognitive_cycle_stats.update(kwargs)
            self.updated_at = time.time()

    def update_idle_trainer_stats(self, **kwargs) -> None:
        with self._lock:
            self.idle_trainer_stats.update(kwargs)
            self.updated_at = time.time()

    def register_social_agent(
        self, agent_id: str, name: str, specialization: str = "general"
    ) -> None:
        with self._lock:
            self.social_agents[agent_id] = {
                "agent_id": agent_id,
                "name": name,
                "specialization": specialization,
                "reputation": 0.5,
                "trust_score": 0.5,
                "knowledge_contribution_count": 0,
                "created_at": time.time(),
                "last_active": time.time(),
            }
            if agent_id not in self.social_trust_matrix:
                self.social_trust_matrix[agent_id] = {}
            if agent_id not in self.social_interactions:
                self.social_interactions[agent_id] = {}
            self.updated_at = time.time()

    def set_social_trust(
        self, from_agent: str, to_agent: str, trust_value: float
    ) -> None:
        with self._lock:
            self.social_trust_matrix.setdefault(from_agent, {})[to_agent] = max(
                0.0, min(1.0, trust_value)
            )
            self.updated_at = time.time()

    def record_social_interaction(
        self, agent_a: str, agent_b: str, success: bool = True
    ) -> None:
        with self._lock:
            for a, b in [(agent_a, agent_b), (agent_b, agent_a)]:
                self.social_interactions.setdefault(a, {})[b] = (
                    self.social_interactions.get(a, {}).get(b, 0) + 1
                )
            delta = 0.02 if success else -0.02
            # 신뢰도 업데이트
            tm_a = self.social_trust_matrix.get(agent_a, {})
            tm_b = self.social_trust_matrix.get(agent_b, {})
            if agent_b in tm_a:
                tm_a[agent_b] = max(0.0, min(1.0, tm_a[agent_b] + delta))
            if agent_a in tm_b:
                tm_b[agent_a] = max(0.0, min(1.0, tm_b[agent_a] + delta))
            # 평판 업데이트
            if agent_a in self.social_agents:
                self.social_agents[agent_a]["reputation"] = max(
                    0.0, min(1.0, self.social_agents[agent_a]["reputation"] + delta * 0.5)
                )
                self.social_agents[agent_a]["last_active"] = time.time()
            if agent_b in self.social_agents:
                self.social_agents[agent_b]["reputation"] = max(
                    0.0, min(1.0, self.social_agents[agent_b]["reputation"] + delta * 0.5)
                )
                self.social_agents[agent_b]["last_active"] = time.time()
            self.updated_at = time.time()

    def add_social_message(self, message: dict) -> None:
        with self._lock:
            self.social_messages.append(message)
            self.updated_at = time.time()

    def add_shared_pattern(self, var_name: str, pattern: dict) -> None:
        with self._lock:
            self.social_shared_patterns.setdefault(var_name, []).append(pattern)
            self.updated_at = time.time()