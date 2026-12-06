"""
에피소딕 메모리 시스템 (Episodic Memory System)

과거 문제-해결 쌍, 인지 사이클 실행 결과, 메타인지 평가 등을
경험으로 저장하고, 유사한 상황에 회상하여 재사용한다.
외부 라이브러리 없이 순수 Python 표준 라이브러리만 사용한다.

주요 기능:
  - 경험 에피소드 저장 (문제, 해결, 결과, 신뢰도, 컨텍스트)
  - 유사도 기반 경험 회상 (코사인 유사도, 키워드 중첩)
  - 경험 기반 해결책 추천
  - 경험 중요도 가중치 및 감쇠
  - 스레드 안전성 (RLock 사용)

순수 Python 구현, 외부 의존 없음.
"""

from __future__ import annotations

import threading
import time
from dataclasses import dataclass, field
from typing import Optional


@dataclass
class ExperienceEpisode:
    """경험 에피소드."""

    episode_id: str
    problem_text: str
    solution_text: str
    outcome: str  # "success", "failure", "partial"
    confidence: float  # 0.0 ~ 1.0
    timestamp: float
    context: Optional[str] = None
    tags: list[str] = field(default_factory=list)
    usage_count: int = 0
    last_used: Optional[float] = None
    importance: float = 1.0  # 0.0 ~ 1.0, 중요도가 높을수록 오래 보존

    def to_dict(self) -> dict:
        return {
            "episode_id": self.episode_id,
            "problem_text": self.problem_text,
            "solution_text": self.solution_text,
            "outcome": self.outcome,
            "confidence": self.confidence,
            "timestamp": self.timestamp,
            "context": self.context,
            "tags": self.tags,
            "usage_count": self.usage_count,
            "last_used": self.last_used,
            "importance": self.importance,
        }

    @staticmethod
    def from_dict(d: dict) -> "ExperienceEpisode":
        return ExperienceEpisode(
            episode_id=d["episode_id"],
            problem_text=d["problem_text"],
            solution_text=d["solution_text"],
            outcome=d["outcome"],
            confidence=d.get("confidence", 0.5),
            timestamp=d.get("timestamp", time.time()),
            context=d.get("context"),
            tags=d.get("tags", []),
            usage_count=d.get("usage_count", 0),
            last_used=d.get("last_used"),
            importance=d.get("importance", 1.0),
        )


@dataclass
class MemoryQuery:
    """메모리 회상 쿼리."""

    query_text: str
    top_k: int = 5
    min_confidence: float = 0.0
    tags: Optional[list[str]] = None
    outcome_filter: Optional[str] = None  # "success", "failure", None


class EpisodicMemory:
    """
    에피소딕 메모리 엔진.

    과거 경험을 저장하고, 유사한 상황에서는 이전에 성공한 해결책을
    회상하여 재사용한다. 스레드 안전성을 위해 RLock을 사용한다.
    """

    def __init__(
        self,
        config_loader: Optional[object] = None,
        max_episodes: int = 10000,
        similarity_threshold: float = 0.6,
        decay_rate: float = 0.99,
    ) -> None:
        """
        EpisodicMemory 초기화.

        Args:
            config_loader: 설정 로더 인스턴스 (선택)
            max_episodes: 최대 에피소드 저장 수 (초과 시 오래된 것부터 제거)
            similarity_threshold: 회상 시 최소 유사도 임계값
            decay_rate: 경험 중요도 감쇠율 (0.0 ~ 1.0, 1.0이면 감쇠 없음)
        """
        self.config_loader = config_loader
        self.max_episodes = max(100, max_episodes)
        self.similarity_threshold = max(0.0, min(1.0, similarity_threshold))
        self.decay_rate = max(0.0, min(1.0, decay_rate))
        self._lock = threading.RLock()

        if config_loader is not None:
            try:
                self.max_episodes = config_loader.get_int(
                    "episodic_memory", "max_episodes", self.max_episodes
                )
                self.similarity_threshold = config_loader.get_float(
                    "episodic_memory", "similarity_threshold", self.similarity_threshold
                )
                self.decay_rate = config_loader.get_float(
                    "episodic_memory", "decay_rate", self.decay_rate
                )
            except Exception:
                pass

        self._episodes: dict[str, ExperienceEpisode] = {}
        self._episode_counter = 0
        self._total_recalls = 0
        self._successful_recalls = 0

    # ------------------------------------------------------------------
    # 경험 저장
    # ------------------------------------------------------------------

    def store_experience(
        self,
        problem_text: str,
        solution_text: str,
        outcome: str,
        confidence: float = 0.5,
        context: Optional[str] = None,
        tags: list[str] | None = None,
        importance: float = 1.0,
    ) -> str:
        """
        경험 에피소드를 저장한다.

        Args:
            problem_text: 문제 텍스트
            solution_text: 해결책 텍스트
            outcome: 결과 ("success", "failure", "partial")
            confidence: 해결책 신뢰도 (0.0 ~ 1.0)
            context: 경험 맥락 (선택)
            tags: 태그 목록 (선택)
            importance: 중요도 (0.0 ~ 1.0)

        Returns:
            str: 생성된 에피소드 ID
        """
        with self._lock:
            self._episode_counter += 1
            episode_id = f"ep_{self._episode_counter:06d}"

            episode = ExperienceEpisode(
                episode_id=episode_id,
                problem_text=problem_text.strip(),
                solution_text=solution_text.strip(),
                outcome=outcome,
                confidence=max(0.0, min(1.0, confidence)),
                timestamp=time.time(),
                context=context,
                tags=tags or [],
                importance=max(0.0, min(1.0, importance)),
            )

            self._episodes[episode_id] = episode

            # 최대 에피소드 수 초과 시 오래된 것부터 제거 (중요도 고려)
            if len(self._episodes) > self.max_episodes:
                self._evict_old_episodes()

            return episode_id

    def _evict_old_episodes(self) -> None:
        """중요도가 낮고 오래된 에피소드를 제거한다."""
        if len(self._episodes) <= self.max_episodes:
            return

        # 중요도와 사용 횟수가 낮은 순으로 정렬해 제거 대상 선정
        sorted_episodes = sorted(
            self._episodes.items(),
            key=lambda item: (
                item[1].importance * item[1].usage_count,
                item[1].timestamp,
            ),
        )

        remove_count = len(self._episodes) - self.max_episodes
        for episode_id, _ in sorted_episodes[:remove_count]:
            del self._episodes[episode_id]

    # ------------------------------------------------------------------
    # 경험 회상
    # ------------------------------------------------------------------

    def recall(
        self, query: MemoryQuery
    ) -> list[ExperienceEpisode]:
        """
        유사한 경험을 회상한다.

        Args:
            query: 회상 쿼리

        Returns:
            list[ExperienceEpisode]: 유사한 경험 목록 (유사도 내림차순)
        """
        with self._lock:
            self._total_recalls += 1
            query_words = set(self._tokenize(query.query_text.lower()))

            scored: list[tuple[float, ExperienceEpisode]] = []
            for episode in self._episodes.values():
                # 필터 적용
                if query.outcome_filter and episode.outcome != query.outcome_filter:
                    continue
                if query.tags and not any(t in episode.tags for t in query.tags):
                    continue
                if episode.confidence < query.min_confidence:
                    continue

                # 유사도 계산
                similarity = self._calculate_similarity(query_words, episode)
                if similarity >= self.similarity_threshold:
                    scored.append((similarity, episode))

            # 유사도 내림차순 정렬
            scored.sort(key=lambda x: x[0], reverse=True)
            top_episodes = [ep for _, ep in scored[: query.top_k]]

            # 회상 성공 판정 (최소 1개 이상 회상 및 confidence 임계)
            if top_episodes and top_episodes[0].confidence >= 0.6:
                self._successful_recalls += 1

            # 사용 통계 업데이트
            for ep in top_episodes:
                ep.usage_count += 1
                ep.last_used = time.time()

            return top_episodes

    def recall_by_problem(
        self, problem_text: str, top_k: int = 5
    ) -> list[ExperienceEpisode]:
        """문제 텍스트로 유사한 경험을 회상한다."""
        return self.recall(
            MemoryQuery(query_text=problem_text, top_k=top_k)
        )

    def recall_successful_only(
        self, problem_text: str, top_k: int = 5
    ) -> list[ExperienceEpisode]:
        """성공한 경험만 회상한다."""
        return self.recall(
            MemoryQuery(
                query_text=problem_text,
                top_k=top_k,
                outcome_filter="success",
                min_confidence=0.6,
            )
        )

    @staticmethod
    def _tokenize(text: str) -> list[str]:
        """텍스트를 토큰화한다 (간단한 공백/구두점 기반)."""
        import re

        # 한글, 영문, 숫자만 토큰으로 간주
        tokens = re.findall(r"[가-힣a-zA-Z0-9]+", text.lower())
        return [t for t in tokens if len(t) >= 1]

    def _calculate_similarity(
        self, query_words: set[str], episode: ExperienceEpisode
    ) -> float:
        """쿼리와 에피소드 간의 유사도를 계산한다."""
        episode_words = set(self._tokenize(episode.problem_text.lower()))
        if not query_words or not episode_words:
            return 0.0

        # 자카드 유사도
        intersection = len(query_words & episode_words)
        union = len(query_words | episode_words)
        jaccard = intersection / union if union > 0 else 0.0

        # 태그 중첩 보너스
        tag_bonus = 0.0
        if episode.tags:
            tag_set = set(t.lower() for t in episode.tags)
            query_tag_intersection = len(query_words & tag_set)
            tag_bonus = min(0.2, query_tag_intersection * 0.05)

        # 중요도 가중
        weighted = jaccard * (0.7 + 0.3 * episode.importance)

        return min(1.0, weighted + tag_bonus)

    # ------------------------------------------------------------------
    # 경험 기반 해결책 추천
    # ------------------------------------------------------------------

    def recommend_solution(
        self, problem_text: str
    ) -> Optional[ExperienceEpisode]:
        """
        문제에 가장 적합한 해결책을 추천한다.

        Args:
            problem_text: 문제 텍스트

        Returns:
            Optional[ExperienceEpisode]: 가장 유사한 성공 경험, 없으면 None
        """
        successes = self.recall_successful_only(problem_text, top_k=1)
        return successes[0] if successes else None

    # ------------------------------------------------------------------
    # 통계 및 관리
    # ------------------------------------------------------------------

    def get_stats(self) -> dict:
        """메모리 통계를 반환한다."""
        with self._lock:
            total = len(self._episodes)
            successes = sum(
                1 for e in self._episodes.values() if e.outcome == "success"
            )
            failures = sum(
                1 for e in self._episodes.values() if e.outcome == "failure"
            )
            avg_confidence = (
                sum(e.confidence for e in self._episodes.values()) / total
                if total > 0
                else 0.0
            )
            recall_rate = (
                self._successful_recalls / self._total_recalls
                if self._total_recalls > 0
                else 0.0
            )

            return {
                "total_episodes": total,
                "success_episodes": successes,
                "failure_episodes": failures,
                "average_confidence": round(avg_confidence, 3),
                "total_recalls": self._total_recalls,
                "successful_recalls": self._successful_recalls,
                "recall_success_rate": round(recall_rate, 3),
            }

    def get_all_episodes(self) -> list[ExperienceEpisode]:
        """모든 에피소드를 반환한다."""
        with self._lock:
            return list(self._episodes.values())

    def get_episode(self, episode_id: str) -> Optional[ExperienceEpisode]:
        """특정 에피소드를 조회한다."""
        with self._lock:
            return self._episodes.get(episode_id)

    def update_outcome(
        self, episode_id: str, new_outcome: str, new_confidence: float
    ) -> bool:
        """에피소드의 결과를 업데이트한다 (피드백 반영)."""
        with self._lock:
            episode = self._episodes.get(episode_id)
            if episode is None:
                return False
            episode.outcome = new_outcome
            episode.confidence = max(0.0, min(1.0, new_confidence))
            return True

    def decay_importance(self) -> None:
        """모든 에피소드의 중요도를 감쇠시킨다 (주기적 호출 권장)."""
        with self._lock:
            for episode in self._episodes.values():
                episode.importance *= self.decay_rate

    def reset(self) -> None:
        """모든 경험을 초기화한다."""
        with self._lock:
            self._episodes.clear()
            self._episode_counter = 0
            self._total_recalls = 0
            self._successful_recalls = 0

    # ------------------------------------------------------------------
    # 상태 직렬화
    # ------------------------------------------------------------------

    def to_dict(self) -> dict:
        """메모리 상태를 직렬화 가능한 딕셔너리로 변환한다."""
        with self._lock:
            return {
                "max_episodes": self.max_episodes,
                "similarity_threshold": self.similarity_threshold,
                "decay_rate": self.decay_rate,
                "episodes": [ep.to_dict() for ep in self._episodes.values()],
                "episode_counter": self._episode_counter,
                "total_recalls": self._total_recalls,
                "successful_recalls": self._successful_recalls,
            }

    @classmethod
    def from_dict(cls, data: dict) -> "EpisodicMemory":
        """딕셔너리에서 메모리 상태를 복원한다."""
        instance = cls(
            max_episodes=data.get("max_episodes", 10000),
            similarity_threshold=data.get("similarity_threshold", 0.6),
            decay_rate=data.get("decay_rate", 0.99),
        )
        for ep_d in data.get("episodes", []):
            ep = ExperienceEpisode.from_dict(ep_d)
            instance._episodes[ep.episode_id] = ep
        instance._episode_counter = data.get("episode_counter", 0)
        instance._total_recalls = data.get("total_recalls", 0)
        instance._successful_recalls = data.get("successful_recalls", 0)
        return instance

    def get_state(self) -> dict:
        return self.to_dict()

    def set_state(self, state: dict) -> None:
        restored = EpisodicMemory.from_dict(state)
        with self._lock:
            self._episodes = restored._episodes
            self._episode_counter = restored._episode_counter
            self._total_recalls = restored._total_recalls
            self._successful_recalls = restored._successful_recalls
            self.max_episodes = restored.max_episodes
            self.similarity_threshold = restored.similarity_threshold
            self.decay_rate = restored.decay_rate
