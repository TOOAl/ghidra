#!/usr/bin/env python3
"""
다중 시간축 기억 시스템 (Multi-Timescale Memory System)

BrainCL(중국과학원, 2025)과 Hope/Nested Learning(Google Research, 2025) 연구를 바탕으로,
해마-like 단기 기억(STM)과 신경피질-like 장기 기억(LTM)을 분리하여 구현한다.

주요 특징:
  - STM: 최근 경험, 빠른 업데이트, 높은 가변성 (hippocampus-like)
  - LTM: 통합된 지식, 느린 업데이트, 낮은 가변성 (neocortex-like)
  - Continuum Memory: 빠른 단기 기억에서 느린 장기 기억으로의 스펙트럼
  - SemanticMemory 연동: LTM 저장소로 기존 SemanticMemory 사용

순수 Python, CPU-only, 외부 API 불필요.
"""

from __future__ import annotations

import json
import threading
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

from brain_engine.semantic_memory import SemanticMemory

# ---------------------------------------------------------------------------
# 상수
# ---------------------------------------------------------------------------

DEFAULT_STM_CAPACITY = 200  # 단기 기억 최대 항목 수
DEFAULT_CONSOLIDATE_INTERVAL = 50  # STM 항목 수 기준 통합 주기
DEFAULT_LTM_RECALL_TOP_K = 5  # 장기 기억 회상 개수
DEFAULT_FORGET_THRESHOLD = 0.3  # 잊기 임계값 (유사도 이하)


# ---------------------------------------------------------------------------
# 데이터 모델
# ---------------------------------------------------------------------------


@dataclass
class MemoryItem:
    """기억 항목.

    Attributes:
        item_id: 항목 고유 ID
        content: 기억 내용 (텍스트)
        timestamp: 생성 시각 (unix epoch 초)
        importance: 중요도 (0.0 ~ 1.0)
        access_count: 접근 횟수
        last_access: 마지막 접근 시각
        source: 기억 출처 (feedback/inference/wiki 등)
        tags: 태그 목록
        embedding: 의미 벡터 (선택, SemanticMemory에서 관리)
    """

    item_id: str
    content: str
    timestamp: float
    importance: float = 0.5
    access_count: int = 0
    last_access: float = 0.0
    source: str = "unknown"
    tags: list[str] = field(default_factory=list)
    embedding: list[float] | None = None

    def to_dict(self) -> dict[str, Any]:
        """직렬화 가능한 딕셔너리로 변환한다."""
        return asdict(self)

    @staticmethod
    def from_dict(d: dict[str, Any]) -> MemoryItem:
        """딕셔너리에서 MemoryItem을 복원한다."""
        return MemoryItem(
            item_id=d.get("item_id", ""),
            content=d.get("content", ""),
            timestamp=d.get("timestamp", time.time()),
            importance=d.get("importance", 0.5),
            access_count=d.get("access_count", 0),
            last_access=d.get("last_access", 0.0),
            source=d.get("source", "unknown"),
            tags=d.get("tags", []),
            embedding=d.get("embedding"),
        )

    def touch(self) -> None:
        """접근 기록을 업데이트한다."""
        self.access_count += 1
        self.last_access = time.time()

    def age(self, now: float | None = None) -> float:
        """나이를 반환한다 (초)."""
        if now is None:
            now = time.time()
        return now - self.timestamp

    def recency_score(self, now: float | None = None) -> float:
        """최근성 점수를 반환한다 (0.0 ~ 1.0, 최근일수록 높음)."""
        if now is None:
            now = time.time()
        age_sec = self.age(now)
        # 지수 감쇠: 1시간 후 0.5, 1일 후 ~0.0
        return 1.0 / (1.0 + age_sec / 3600.0)


# ---------------------------------------------------------------------------
# 다중 시간축 기억 시스템
# ---------------------------------------------------------------------------


class MultiTimescaleMemory:
    """단기 기억(STM)과 장기 기억(LTM)을 통합하는 기억 시스템.

    BrainCL의 해마-신경피질 상호작용과 Hope의 Continuum Memory 시스템을
    순수 Python으로 구현한다.

    Args:
        state_dir: 상태 파일 디렉토리
        stm_capacity: 단기 기억 최대 항목 수
        consolidate_interval: 통합 주기 (STM 항목 수 기준)
        semantic_memory: SemanticMemory 인스턴스 (LTM 저장소)
    """

    def __init__(
        self,
        state_dir: Path | str,
        stm_capacity: int = DEFAULT_STM_CAPACITY,
        consolidate_interval: int = DEFAULT_CONSOLIDATE_INTERVAL,
        semantic_memory: SemanticMemory | None = None,
    ) -> None:
        self.state_dir = Path(state_dir)
        self.stm_capacity = max(1, stm_capacity)
        self.consolidate_interval = max(1, consolidate_interval)
        self._lock = threading.RLock()

        # 단기 기억: 최근 경험 (hippocampus-like)
        self._stm: list[MemoryItem] = []
        self._stm_index: dict[str, int] = {}  # item_id -> index in _stm
        self._stm_counter: int = 0  # 고유 ID 생성을 위한 카운터

        # 장기 기억: SemanticMemory 연동 (neocortex-like)
        self.semantic_memory = semantic_memory or SemanticMemory(state_dir=state_dir)

        # 통합 통계
        self._consolidation_count = 0
        self._last_consolidation_time = time.time()
        self._total_stored = 0

        # 배치 쓰기: 디스크 I/O 병목 완화
        self._dirty: bool = False
        self._flush_interval: int = 10  # 10회 연산마다 디스크 동기화
        self._ops_since_flush: int = 0

        # 지속성 경로
        self.stm_path = self.state_dir / "stm_memory.json"
        self.ltm_path = self.state_dir / "ltm_memory.json"

        # 로드
        self._load_stm()

    # ------------------------------------------------------------------
    # 내부: 지속성
    # ------------------------------------------------------------------

    def _load_stm(self) -> None:
        """디스크에서 단기 기억을 로드한다."""
        if not self.stm_path.exists():
            self._stm = []
            self._stm_index = {}
            return
        try:
            raw = json.loads(self.stm_path.read_text(encoding="utf-8"))
            items_raw = raw.get("items", [])
            self._stm = [MemoryItem.from_dict(it) for it in items_raw]
            self._stm_index = {it.item_id: i for i, it in enumerate(self._stm)}
        except Exception:
            self._stm = []
            self._stm_index = {}

    def _save_stm(self) -> None:
        """단기 기억을 디스크에 저장한다."""
        try:
            self.state_dir.mkdir(parents=True, exist_ok=True)
            data: dict[str, Any] = {
                "count": len(self._stm),
                "items": [it.to_dict() for it in self._stm],
            }
            self.stm_path.write_text(
                json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8"
            )
        except Exception:
            pass

    def _save_ltm(self) -> None:
        """장기 기억(SemanticMemory)을 디스크에 저장한다."""
        try:
            self.semantic_memory._save()
        except Exception:
            pass

    # ------------------------------------------------------------------
    # 공개 API: 기억 저장
    # ------------------------------------------------------------------

    def store(
        self,
        content: str,
        source: str = "unknown",
        importance: float = 0.5,
        tags: list[str] | None = None,
        item_id: str | None = None,
    ) -> str:
        """단기 기억에 항목을 저장한다.

        Args:
            content: 기억 내용
            source: 기억 출처
            importance: 중요도 (0.0 ~ 1.0)
            tags: 태그 목록
            item_id: 항목 ID (생략 시 자동 생성)

        Returns:
            str: 생성된 항목 ID
        """
        with self._lock:
            if item_id is None:
                self._stm_counter += 1
                item_id = f"mem_{int(time.time() * 1000)}_{self._stm_counter}"

            now = time.time()
            item = MemoryItem(
                item_id=item_id,
                content=content,
                timestamp=now,
                importance=max(0.0, min(1.0, importance)),
                last_access=now,
                source=source,
                tags=tags or [],
            )

            # 단기 기억에 추가 (용량 초과 시 가장 오래된/중요도 낮은 항목 제거)
            if item_id in self._stm_index:
                # 기존 항목 업데이트
                idx = self._stm_index[item_id]
                self._stm[idx] = item
            else:
                self._stm.append(item)
                self._stm_index[item_id] = len(self._stm) - 1

                if len(self._stm) > self.stm_capacity:
                    self._evict_stm()

            self._mark_dirty()
            self._total_stored += 1

            # 통합 주기 도달 시 LTM으로 통합
            if len(self._stm) >= self.consolidate_interval:
                self.consolidate()

            return item_id

    def _evict_stm(self) -> None:
        """단기 기억에서 가장 가치가 낮은 항목을 제거한다."""
        if not self._stm:
            return

        now = time.time()
        # 중요도 * 최근성 점수가 가장 낮은 항목 제거
        worst_idx = 0
        worst_score = float("inf")
        for i, item in enumerate(self._stm):
            score = item.importance * item.recency_score(now)
            if score < worst_score:
                worst_score = score
                worst_idx = i

        evicted = self._stm.pop(worst_idx)
        del self._stm_index[evicted.item_id]

        # LTM으로 이전 후보: 중요도가 높은 경우만
        if evicted.importance >= 0.6:
            self._promote_to_ltm(evicted)

    def _mark_dirty(self) -> None:
        """데이터 변경 표시 및 배치 임계치 도달 시 디스크 동기화."""
        self._dirty = True
        self._ops_since_flush += 1
        if self._ops_since_flush >= self._flush_interval:
            self._save_stm()
            self._save_ltm()
            self._dirty = False
            self._ops_since_flush = 0

    def flush(self) -> None:
        """명시적으로 디스크에 현재 상태를 동기화한다."""
        with self._lock:
            if self._dirty:
                self._save_stm()
                self._save_ltm()
                self._dirty = False
                self._ops_since_flush = 0

    def _promote_to_ltm(self, item: MemoryItem) -> None:
        """단기 기억 항목을 장기 기억으로 승격시킨다."""
        try:
            notes = [
                {
                    "slug": item.item_id,
                    "title": item.item_id,
                    "body": item.content,
                    "category": item.source,
                    "tags": item.tags,
                }
            ]
            self.semantic_memory.ensure_trained(notes)
            self._mark_dirty()
        except Exception:
            pass

    # ------------------------------------------------------------------
    # 공개 API: 기억 회상
    # ------------------------------------------------------------------

    def recall(
        self,
        query: str,
        top_k: int = DEFAULT_LTM_RECALL_TOP_K,
        include_stm: bool = True,
        include_ltm: bool = True,
    ) -> list[dict[str, Any]]:
        """단기 및 장기 기억에서 쿼리와 유사한 항목을 회상한다.

        Args:
            query: 검색 쿼리
            top_k: 반환할 최대 개수
            include_stm: 단기 기억 포함 여부
            include_ltm: 장기 기억 포함 여부

        Returns:
            list[dict]: 회상된 기억 항목 (유사도 순)
        """
        with self._lock:
            results: list[dict[str, Any]] = []

            # 단기 기억에서 키워드/유사도 기반 검색
            if include_stm and self._stm:
                for item in self._stm:
                    score = self._text_similarity(query, item.content)
                    if score > 0.0:
                        item.touch()
                        self._mark_dirty()
                        results.append(
                            {
                                "item_id": item.item_id,
                                "content": item.content,
                                "score": score,
                                "source": "stm",
                                "importance": item.importance,
                                "timestamp": item.timestamp,
                                "tags": item.tags,
                            }
                        )

            # 장기 기억에서 SemanticMemory 유사도 검색
            if include_ltm and self.semantic_memory is not None:
                try:
                    # SemanticMemory의 similarity 메서드는 하나의 노트와 비교하므로,
                    # 저장된 모든 노트를 순회하며 유사도 계산 (작은 규모 전용)
                    # 실제로는 SemanticMemory에 검색 메서드가 없으므로,
                    # SemanticMemory의 vocab/vektors를 활용한 직접 유사도 계산
                    for note in self._get_ltm_notes():
                        n_vec = self.semantic_memory.note_vector(note)
                        q_vec = self.semantic_memory.query_vector(query)
                        if q_vec and n_vec:
                            from brain_engine.semantic_memory import cosine

                            sim = cosine(q_vec, n_vec)
                            if sim > DEFAULT_FORGET_THRESHOLD:
                                results.append(
                                    {
                                        "item_id": note.get("slug", ""),
                                        "content": note.get("body", ""),
                                        "score": sim,
                                        "source": "ltm",
                                        "importance": 0.8,
                                        "timestamp": note.get("updated_at", 0.0),
                                        "tags": note.get("tags", []),
                                    }
                                )
                except Exception:
                    pass

            # 점수 내림차순 정렬, 중복 제거
            seen: set[str] = set()
            unique_results: list[dict[str, Any]] = []
            for r in sorted(results, key=lambda x: x["score"], reverse=True):
                if r["item_id"] not in seen:
                    seen.add(r["item_id"])
                    unique_results.append(r)
                    if len(unique_results) >= top_k:
                        break

            return unique_results[:top_k]

    def _text_similarity(self, a: str, b: str) -> float:
        """두 텍스트 간의 간단한 유사도를 계산한다 (0.0 ~ 1.0)."""
        if not a or not b:
            return 0.0
        a_tokens = set(a.lower().split())
        b_tokens = set(b.lower().split())
        if not a_tokens or not b_tokens:
            return 0.0
        intersection = len(a_tokens & b_tokens)
        union = len(a_tokens | b_tokens)
        return intersection / union if union > 0 else 0.0

    def _get_ltm_notes(self) -> list[dict[str, Any]]:
        """장기 기억(SemanticMemory)의 노트 목록을 반환한다."""
        # SemanticMemory는 노트 목록을 직접 노출하지 않으므로,
        # 저장된 LTM 파일에서 로드
        notes: list[dict[str, Any]] = []
        try:
            if self.ltm_path.exists():
                raw = json.loads(self.ltm_path.read_text(encoding="utf-8"))
                notes = raw.get("notes", [])
            # SemanticMemory의 내부 상태에서도 복원 시도
            # (실제 구현에서는 SemanticMemory에 노트 목록 조회 메서드 추가 필요)
        except Exception:
            pass
        return notes

    # ------------------------------------------------------------------
    # 공개 API: 통합 (Consolidation)
    # ------------------------------------------------------------------

    def consolidate(self) -> dict[str, Any]:
        """단기 기억을 장기 기억으로 통합한다 (Wake-Sleep 사이클의 수면 위상).

        Returns:
            dict: 통합 결과 요약
        """
        with self._lock:
            now = time.time()
            stm_count = len(self._stm)

            if stm_count == 0:
                return {
                    "consolidated": 0,
                    "promoted": 0,
                    "forgotten": 0,
                    "message": "통합할 단기 기억이 없습니다.",
                }

            promoted = 0
            forgotten = 0

            # 중요도가 높은 항목을 LTM으로 승격
            items_to_keep: list[MemoryItem] = []
            for item in self._stm:
                if item.importance >= 0.6:
                    try:
                        self._promote_to_ltm(item)
                        promoted += 1
                    except Exception:
                        items_to_keep.append(item)
                else:
                    # 중요도가 낮으면 잊기 (망각)
                    forgotten += 1
                    continue
                items_to_keep.append(item)

            self._stm = items_to_keep
            self._stm_index = {it.item_id: i for i, it in enumerate(self._stm)}
            self._mark_dirty()

            self._consolidation_count += 1
            self._last_consolidation_time = now

            return {
                "consolidated": stm_count,
                "promoted": promoted,
                "forgotten": forgotten,
                "remaining_stm": len(self._stm),
                "message": f"{promoted}개 승격, {forgotten}개 잊음, {len(self._stm)}개 잔류",
            }

    # ------------------------------------------------------------------
    # 공개 API: 통계 및 상태
    # ------------------------------------------------------------------

    def get_stats(self) -> dict[str, Any]:
        """기억 시스템 통계를 반환한다."""
        with self._lock:
            stm_importance_avg = (
                sum(it.importance for it in self._stm) / len(self._stm)
                if self._stm
                else 0.0
            )
            return {
                "stm_count": len(self._stm),
                "stm_capacity": self.stm_capacity,
                "stm_avg_importance": round(stm_importance_avg, 4),
                "consolidation_count": self._consolidation_count,
                "last_consolidation_time": round(
                    self._last_consolidation_time, 2
                ),
                "total_stored": self._total_stored,
                "semantic_trained": self.semantic_memory.stats.get("trained", False),
                "semantic_vocab_size": self.semantic_memory.stats.get(
                    "vocab_size", 0
                ),
            }

    def clear(self) -> None:
        """모든 기억을 삭제한다."""
        with self._lock:
            self._stm = []
            self._stm_index = {}
            self._save_stm()
            self.semantic_memory.reset()

    # ------------------------------------------------------------------
    # SemanticMemory 연동 헬퍼
    # ------------------------------------------------------------------

    def get_semantic_memory(self) -> SemanticMemory:
        """SemanticMemory 인스턴스를 반환한다."""
        return self.semantic_memory


# ---------------------------------------------------------------------------
# 편의 함수: 기억 시스템 생성
# ---------------------------------------------------------------------------


def create_memory_system(
    state_dir: Path | str,
    stm_capacity: int = DEFAULT_STM_CAPACITY,
    consolidate_interval: int = DEFAULT_CONSOLIDATE_INTERVAL,
    semantic_memory: SemanticMemory | None = None,
) -> MultiTimescaleMemory:
    """다중 시간축 기억 시스템을 생성한다.

    Args:
        state_dir: 상태 파일 디렉토리
        stm_capacity: 단기 기억 최대 항목 수
        consolidate_interval: 통합 주기 (STM 항목 수 기준)
        semantic_memory: 기존 SemanticMemory 인스턴스 (선택)

    Returns:
        MultiTimescaleMemory: 생성된 기억 시스템
    """
    return MultiTimescaleMemory(
        state_dir=state_dir,
        stm_capacity=stm_capacity,
        consolidate_interval=consolidate_interval,
        semantic_memory=semantic_memory,
    )
