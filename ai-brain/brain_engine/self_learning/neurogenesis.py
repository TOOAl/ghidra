#!/usr/bin/env python3
"""
개념 세포 신경생성 모듈 (Concept Cell Neurogenesis)

SERENA(arXiv:2403.14684, 2024/2025) 연구를 바탕으로,
개념별 전담 신경 경로(Concept Cell)를 생성하고 학습 완료 시 동결하여
치명적 망각(Catastrophic Forgetting)을 방지한다.

주요 특징:
  - 개념 변화 감지: 데이터 스트림에서 개념 드리프트 자동 감지
  - 개념 세포 생성: 새 개념에 대한 전담 신경 경로 할당
  - 개념 세포 동결: 학습 완료 후 동결하여 기존 지식 보호
  - 순환 효과(Recency Effect) 앙상블: 최근 경험 가중
  - 순수 Python, CPU-only, 외부 API 불필요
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

DEFAULT_DRIFT_THRESHOLD = 0.3  # 개념 드리프트 감지 임계값
DEFAULT_ACCURACY_WINDOW = 10  # 정확도 추적 윈도우 크기
DEFAULT_FREEZE_CONFIDENCE = 0.8  # 개념 세포 동결 신뢰도 임계값
DEFAULT_MAX_CONCEPT_CELLS = 100  # 최대 개념 세포 수
DEFAULT_STABILITY_WINDOW = 5  # 동결 전 연속 안정 관측 횟수 (SERENA 점진적 동결)
DEFAULT_DRIFT_PROTECTION_SEC = 300.0  # 드리프트 감지 후 동결 보호 기간 (초)
DEFAULT_UNFREEZE_DRIFT_THRESHOLD = 0.5  # 동결 해제용 드리프트 임계값


# ---------------------------------------------------------------------------
# 데이터 모델
# ---------------------------------------------------------------------------


@dataclass
class ConceptCell:
    """개념 세포: 특정 개념에 전담하는 신경 경로.

    Attributes:
        cell_id: 세포 고유 ID
        concept_name: 개념 이름
        created_at: 생성 시각
        frozen: 동결 여부 (동결 시 기존 지식 보호)
        confidence: 현재 신뢰도 (0.0 ~ 1.0)
        accuracy_history: 정확도 이력
        sample_count: 학습 샘플 수
        last_updated: 마지막 업데이트 시각
        weights: 개념별 가중치 (간단한 키-값 저장)
        tags: 관련 태그
    """

    cell_id: str
    concept_name: str
    created_at: float
    frozen: bool = False
    confidence: float = 0.0
    accuracy_history: list[float] = field(default_factory=list)
    sample_count: int = 0
    last_updated: float = 0.0
    weights: dict[str, float] = field(default_factory=dict)
    tags: list[str] = field(default_factory=list)
    # SERENA 강화: 점진적 동결 및 드리프트 보호
    stability_count: int = 0  # 연속 안정 관측 횟수
    drift_protection_until: float = 0.0  # 드리프트 보호 만료 시각
    unfreeze_count: int = 0  # 동결 해제 회수

    def to_dict(self) -> dict[str, Any]:
        """직렬화 가능한 딕셔너리로 변환한다."""
        return asdict(self)

    @staticmethod
    def from_dict(d: dict[str, Any]) -> ConceptCell:
        """딕셔너리에서 ConceptCell을 복원한다."""
        return ConceptCell(
            cell_id=d.get("cell_id", ""),
            concept_name=d.get("concept_name", ""),
            created_at=d.get("created_at", time.time()),
            frozen=d.get("frozen", False),
            confidence=d.get("confidence", 0.0),
            accuracy_history=d.get("accuracy_history", []),
            sample_count=d.get("sample_count", 0),
            last_updated=d.get("last_updated", 0.0),
            weights=d.get("weights", {}),
            tags=d.get("tags", []),
            stability_count=d.get("stability_count", 0),
            drift_protection_until=d.get("drift_protection_until", 0.0),
            unfreeze_count=d.get("unfreeze_count", 0),
        )

    def update_accuracy(self, accuracy: float) -> None:
        """정확도를 업데이트한다."""
        self.accuracy_history.append(max(0.0, min(1.0, accuracy)))
        if len(self.accuracy_history) > 50:
            self.accuracy_history = self.accuracy_history[-50:]
        self.sample_count += 1
        self.last_updated = time.time()
        # 최근 정확도 평균으로 신뢰도 갱신
        if self.accuracy_history:
            self.confidence = sum(self.accuracy_history) / len(
                self.accuracy_history
            )

    def recent_accuracy(self, window: int = 5) -> float:
        """최근 정확도 평균을 반환한다."""
        if not self.accuracy_history:
            return 0.0
        recent = self.accuracy_history[-window:]
        return sum(recent) / len(recent)

    def is_stable(self, window: int = 5, threshold: float = 0.8) -> bool:
        """최근 정확도가 일정 수준 이상이면 안정적이라고 판단한다."""
        return self.recent_accuracy(window) >= threshold


# ---------------------------------------------------------------------------
# 개념 세포 신경생성기
# ---------------------------------------------------------------------------


class ConceptCellNeurogenesis:
    """개념 세포 기반 신경생성기.

    Args:
        semantic_memory: SemanticMemory 인스턴스 (개념 세포 저장소)
        drift_threshold: 개념 드리프트 감지 임계값
        accuracy_window: 정확도 추적 윈도우
        freeze_confidence: 동결 신뢰도 임계값
        max_cells: 최대 개념 세포 수
    """

    def __init__(
        self,
        semantic_memory: SemanticMemory | None = None,
        drift_threshold: float = DEFAULT_DRIFT_THRESHOLD,
        accuracy_window: int = DEFAULT_ACCURACY_WINDOW,
        freeze_confidence: float = DEFAULT_FREEZE_CONFIDENCE,
        max_cells: int = DEFAULT_MAX_CONCEPT_CELLS,
        stability_window: int = DEFAULT_STABILITY_WINDOW,
        drift_protection_sec: float = DEFAULT_DRIFT_PROTECTION_SEC,
        unfreeze_drift_threshold: float = DEFAULT_UNFREEZE_DRIFT_THRESHOLD,
        state_dir: Path | str | None = None,
    ) -> None:
        self._lock = threading.RLock()

        if semantic_memory is None:
            if state_dir is None:
                state_dir = Path("ai-brain/state")
            semantic_memory = SemanticMemory(state_dir=state_dir)
        self.semantic_memory = semantic_memory

        self.drift_threshold = max(0.0, min(1.0, drift_threshold))
        self.accuracy_window = max(1, accuracy_window)
        self.freeze_confidence = max(0.0, min(1.0, freeze_confidence))
        self.max_cells = max(1, max_cells)
        self.stability_window = max(1, stability_window)
        self.drift_protection_sec = max(0.0, drift_protection_sec)
        self.unfreeze_drift_threshold = max(0.0, min(1.0, unfreeze_drift_threshold))

        # 배치 쓰기: 디스크 I/O 병목 완화
        self._dirty: bool = False
        self._flush_interval: int = 5  # 5회 연산마다 디스크 동기화
        self._ops_since_flush: int = 0

        # 개념 세포 저장소
        self._cells: dict[str, ConceptCell] = {}
        self._cell_order: list[str] = []  # 생성 순서 (LRU-like)
        self._concept_to_cell: dict[str, str] = {}  # concept_name -> cell_id

        # 드리프트 감지용 상태
        self._recent_accuracy: list[float] = []
        self._last_concept_change_time = time.time()
        self._total_cells_created = 0

        # 지속성 경로
        self.state_dir = Path(state_dir) if state_dir else Path("ai-brain/state")
        self.cells_path = self.state_dir / "concept_cells.json"

        # 로드
        self._load_cells()

    # ------------------------------------------------------------------
    # 내부: 지속성
    # ------------------------------------------------------------------

    def _load_cells(self) -> None:
        """디스크에서 개념 세포를 로드한다."""
        if not self.cells_path.exists():
            self._cells = {}
            self._cell_order = []
            return
        try:
            raw = json.loads(self.cells_path.read_text(encoding="utf-8"))
            cells_raw = raw.get("cells", [])
            self._cells = {c.cell_id: c for c in (ConceptCell.from_dict(it) for it in cells_raw)}
            self._cell_order = list(self._cells.keys())
            self._concept_to_cell = {
                c.concept_name: c.cell_id for c in self._cells.values()
            }
            self._total_cells_created = len(self._cells)
        except Exception:
            self._cells = {}
            self._cell_order = []
            self._concept_to_cell = {}

    def _save_cells(self) -> None:
        """개념 세포를 디스크에 저장한다."""
        try:
            self.state_dir.mkdir(parents=True, exist_ok=True)
            data: dict[str, Any] = {
                "count": len(self._cells),
                "cells": [c.to_dict() for c in self._cells.values()],
            }
            self.cells_path.write_text(
                json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8"
            )
        except Exception:
            pass

    # ------------------------------------------------------------------
    # 공개 API: 개념 세포 관리
    #     # ------------------------------------------------------------------

    def detect_drift(
        self, current_accuracy: float, context: str | None = None
    ) -> bool:
        """개념 드리프트를 감지한다.

        최근 정확도가 임계치보다 크게 떨어지면 개념 변화로 간주한다.

        Args:
            current_accuracy: 현재 정확도
            context: 감지 맥락 (선택)

        Returns:
            bool: 드리프트 감지 여부
        """
        with self._lock:
            self._recent_accuracy.append(max(0.0, min(1.0, current_accuracy)))
            if len(self._recent_accuracy) > self.accuracy_window:
                self._recent_accuracy = self._recent_accuracy[-self.accuracy_window :]

            if len(self._recent_accuracy) < 2:
                return False

            running_mean = sum(self._recent_accuracy) / len(self._recent_accuracy)
            drop = running_mean - current_accuracy

            if drop >= self.drift_threshold:
                self._last_concept_change_time = time.time()
                return True
            return False

    def create_cell(
        self,
        concept_name: str,
        initial_weights: dict[str, float] | None = None,
        tags: list[str] | None = None,
    ) -> ConceptCell:
        """새로운 개념 세포를 생성한다.

        Args:
            concept_name: 개념 이름
            initial_weights: 초기 가중치
            tags: 관련 태그

        Returns:
            ConceptCell: 생성된 개념 세포
        """
        with self._lock:
            # 이미 존재하는 개념이면 기존 세포 반환
            if concept_name in self._concept_to_cell:
                cell_id = self._concept_to_cell[concept_name]
                return self._cells[cell_id]

            # 최대 세포 수 초과 시 가장 오래된/신뢰도 낮은 세포 제거
            if len(self._cells) >= self.max_cells:
                self._evict_cell()

            cell_id = f"concept_{int(time.time() * 1000)}_{len(self._cells)}"
            now = time.time()
            cell = ConceptCell(
                cell_id=cell_id,
                concept_name=concept_name,
                created_at=now,
                frozen=False,
                confidence=0.0,
                last_updated=now,
                weights=initial_weights or {},
                tags=tags or [],
            )

            self._cells[cell_id] = cell
            self._cell_order.append(cell_id)
            self._concept_to_cell[concept_name] = cell_id
            self._total_cells_created += 1
            self._mark_dirty()

            return cell

    def _evict_cell(self) -> None:
        """가장 가치가 낮은 개념 세포를 제거한다."""
        if not self._cells:
            return

        # 동결되지 않은 세포 중 신뢰도가 가장 낮은 세포 제거
        candidates = [
            c for c in self._cells.values() if not c.frozen
        ]
        if not candidates:
            # 모든 세포가 동결됨 if all frozen, remove oldest
            oldest_id = self._cell_order[0]
            cell = self._cells.pop(oldest_id)
            self._cell_order.pop(0)
            del self._concept_to_cell[cell.concept_name]
            self._mark_dirty()
            return

        worst = min(candidates, key=lambda c: c.confidence)
        cell_id = worst.cell_id
        self._cells.pop(cell_id)
        if cell_id in self._cell_order:
            self._cell_order.remove(cell_id)
        del self._concept_to_cell[worst.concept_name]
        self._mark_dirty()

    def freeze_cell(self, cell_id: str) -> bool:
        """개념 세포를 동결한다 (기존 지식 보호).

        Args:
            cell_id: 동결할 세포 ID

        Returns:
            bool: 동결 성공 여부
        """
        with self._lock:
            cell = self._cells.get(cell_id)
            if cell is None or cell.frozen:
                return False
            cell.frozen = True
            self._mark_dirty()
            return True

    def unfreeze_cell(self, cell_id: str) -> bool:
        """동결된 개념 세포를 해제한다 (재학습 허용).

        Args:
            cell_id: 해제할 세포 ID

        Returns:
            bool: 해제 성공 여부
        """
        with self._lock:
            cell = self._cells.get(cell_id)
            if cell is None or not cell.frozen:
                return False
            cell.frozen = False
            cell.unfreeze_count += 1
            cell.drift_protection_until = 0.0
            self._mark_dirty()
            return True

    def get_cell(self, cell_id: str) -> ConceptCell | None:
        """개념 세포를 반환한다."""
        with self._lock:
            return self._cells.get(cell_id)

    def get_cell_by_concept(self, concept_name: str) -> ConceptCell | None:
        """개념 이름으로 세포를 반환한다."""
        with self._lock:
            cell_id = self._concept_to_cell.get(concept_name)
            if cell_id is None:
                return None
            return self._cells.get(cell_id)

    # ------------------------------------------------------------------
    # 공개 API: 학습 및 적응
    # ------------------------------------------------------------------

    def learn(
        self,
        concept_name: str,
        input_features: dict[str, Any],
        outcome: str,  # "success", "failure", "partial"
        confidence: float = 0.5,
        tags: list[str] | None = None,
    ) -> dict[str, Any]:
        """개념 세포를 통해 학습을 수행한다.

        Args:
            concept_name: 학습할 개념 이름
            input_features: 입력 특성
            outcome: 학습 결과
            confidence: 모델 신뢰도
            tags: 태그

        Returns:
            dict: 학습 결과
        """
        with self._lock:
            # 개념 세포 가져오기 또는 생성
            cell = self.get_cell_by_concept(concept_name)
            if cell is None:
                cell = self.create_cell(
                    concept_name=concept_name,
                    tags=tags,
                    initial_weights={str(k): 0.0 for k in input_features.keys()},
                )

            # 이미 동결된 세포는 가중치 업데이트 제한 (망각 방지)
            # 단, 드리프트가 크게 감지되면 동결 해제 (가소성 유지)
            if cell.frozen:
                now = time.time()
                if (
                    cell.drift_protection_until > 0
                    and now < cell.drift_protection_until
                ):
                    # 드리프트 보호 기간 중이면 완전히 보호
                    return {
                        "cell_id": cell.cell_id,
                        "concept_name": concept_name,
                        "frozen": True,
                        "updated": False,
                        "message": "드리프트 보호 기간 중: 동결 유지",
                    }
                # 드리프트가 임계치 이상이면 동결 해제 (재학습 허용)
                if self.detect_drift(
                    cell.recent_accuracy(window=5), context=concept_name
                ):
                    cell.frozen = False
                    cell.unfreeze_count += 1
                    cell.drift_protection_until = now + self.drift_protection_sec
                    self._mark_dirty()
                    return {
                        "cell_id": cell.cell_id,
                        "concept_name": concept_name,
                        "frozen": False,
                        "updated": True,
                        "unfrozen": True,
                        "message": f"드리프트로 동결 해제 (해제 #{cell.unfreeze_count})",
                    }
                # 그 외 동결 세포는 업데이트 건너뜀
                return {
                    "cell_id": cell.cell_id,
                    "concept_name": concept_name,
                    "frozen": True,
                    "updated": False,
                    "message": "개념 세포가 동결되어 가중치 업데이트 건너뜀",
                }

            # 결과를 보상으로 매핑
            outcome_to_reward = {
                "success": 1.0,
                "partial": 0.5,
                "failure": 0.0,
            }
            reward = outcome_to_reward.get(outcome, 0.0)

            # 신뢰도 반영
            if outcome == "success":
                reward = min(1.0, reward + confidence * 0.2)
            elif outcome == "failure":
                reward = max(0.0, reward - confidence * 0.2)

            # 가중치 업데이트 (Hebbian-like: 성공 시 관련 특성 가중치 증가)
            for feat_name, feat_val in input_features.items():
                if isinstance(feat_val, (int, float)):
                    current = cell.weights.get(feat_name, 0.0)
                    cell.weights[feat_name] = max(
                        -1.0, min(1.0, current + 0.1 * reward)
                    )

            # 정확도 업데이트
            accuracy = 1.0 if outcome == "success" else (0.5 if outcome == "partial" else 0.0)
            cell.update_accuracy(accuracy)

            # SERENA 점진적 동결: 연속 안정 관측이 충분하고 신뢰도도 높을 때만 동결
            recent_acc = cell.recent_accuracy(window=self.accuracy_window)
            if recent_acc >= 0.8:
                cell.stability_count += 1
            else:
                cell.stability_count = 0

            # 드리프트 감지 시 동결 보호 설정 (동결 연기)
            if self.detect_drift(recent_acc, context=concept_name):
                cell.drift_protection_until = (
                    time.time() + self.drift_protection_sec
                )
                cell.stability_count = 0  # 드리프트 시 안정 카운터 리셋

            # 동결 조건: 연속 안정 관측 >= STABILITY_WINDOW AND 신뢰도 >= FREEZE_CONFIDENCE AND 보호 기간 아님
            should_freeze = (
                not cell.frozen
                and cell.stability_count >= self.stability_window
                and cell.confidence >= self.freeze_confidence
                and (
                    cell.drift_protection_until == 0
                    or time.time() >= cell.drift_protection_until
                )
            )

            if should_freeze:
                self.freeze_cell(cell.cell_id)

            self._mark_dirty()

            return {
                "cell_id": cell.cell_id,
                "concept_name": concept_name,
                "frozen": cell.frozen,
                "updated": True,
                "reward": reward,
                "confidence": cell.confidence,
                "sample_count": cell.sample_count,
                "stability_count": cell.stability_count,
                "message": f"개념 '{concept_name}' 학습 완료 (신뢰도: {cell.confidence:.3f}, 안정: {cell.stability_count})",
            }

    # ------------------------------------------------------------------
    # 공개 API: 앙상블 추론 (순환 효과)
    # --------------------------------------------------------------------------

    def ensemble_predict(
        self,
        query: str,
        top_k: int = 3,
    ) -> list[dict[str, Any]]:
        """개념 세포 앙상블로 예측을 수행한다.

        순환 효과(Recency Effect)를 반영해 최근 경험에 더 높은 가중치를 둔다.

        Args:
            query: 예측할 쿼리
            top_k: 반환할 최대 개수

        Returns:
            list[dict]: 예측 결과 (신뢰도 순)
        """
        with self._lock:
            now = time.time()
            scored_cells: list[tuple[ConceptCell, float]] = []

            for cell in self._cells.values():
                # 개념 이름과 쿼리 간 간단한 유사도
                name_sim = self._text_similarity(query, cell.concept_name)
                tag_sim = self._text_similarity(query, " ".join(cell.tags))

                # 신뢰도 + 순환 효과 (최근 업데이트일수록 가중)
                recency = 1.0 / (1.0 + (now - cell.last_updated) / 3600.0)
                score = (
                    cell.confidence * 0.6
                    + max(name_sim, tag_sim) * 0.3
                    + recency * 0.1
                )

                if score > 0.1:
                    scored_cells.append((cell, score))

            # 점수 내림차순 정렬
            scored_cells.sort(key=lambda x: x[1], reverse=True)
            top_cells = scored_cells[:top_k]

            results: list[dict[str, Any]] = []
            for cell, score in top_cells:
                results.append(
                    {
                        "cell_id": cell.cell_id,
                        "concept_name": cell.concept_name,
                        "score": round(score, 4),
                        "confidence": cell.confidence,
                        "frozen": cell.frozen,
                        "sample_count": cell.sample_count,
                        "recent_accuracy": round(cell.recent_accuracy(), 4),
                        "tags": cell.tags,
                    }
                )

            return results

    def _text_similarity(self, a: str, b: str) -> float:
        """두 텍스트 간의 간단한 유사도를 계산한다."""
        if not a or not b:
            return 0.0
        a_tokens = set(a.lower().split())
        b_tokens = set(b.lower().split())
        if not a_tokens or not b_tokens:
            return 0.0
        intersection = len(a_tokens & b_tokens)
        union = len(a_tokens | b_tokens)
        return intersection / union if union > 0 else 0.0

    # ------------------------------------------------------------------
    # 공개 API: 통계
    # ------------------------------------------------------------------

    def get_stats(self) -> dict[str, Any]:
        """신경생성기 통계를 반환한다."""
        with self._lock:
            frozen_count = sum(1 for c in self._cells.values() if c.frozen)
            active_count = len(self._cells) - frozen_count
            avg_confidence = (
                sum(c.confidence for c in self._cells.values()) / len(self._cells)
                if self._cells
                else 0.0
            )
            return {
                "total_cells": len(self._cells),
                "frozen_cells": frozen_count,
                "active_cells": active_count,
                "avg_confidence": round(avg_confidence, 4),
                "total_created": self._total_cells_created,
                "drift_threshold": self.drift_threshold,
                "freeze_confidence": self.freeze_confidence,
                "recent_accuracy": round(
                    sum(self._recent_accuracy) / len(self._recent_accuracy), 4
                )
                if self._recent_accuracy
                else 0.0,
            }

    def _mark_dirty(self) -> None:
        """데이터 변경 표시 및 배치 임계치 도달 시 디스크 동기화."""
        self._dirty = True
        self._ops_since_flush += 1
        if self._ops_since_flush >= self._flush_interval:
            self._save_cells()
            self._dirty = False
            self._ops_since_flush = 0

    def flush(self) -> None:
        """명시적으로 디스크에 현재 상태를 동기화한다."""
        with self._lock:
            if self._dirty:
                self._save_cells()
                self._dirty = False
                self._ops_since_flush = 0

    def clear(self) -> None:
        """모든 개념 세포를 삭제한다."""
        with self._lock:
            self._cells = {}
            self._cell_order = []
            self._concept_to_cell = {}
            self._recent_accuracy = []
            self._mark_dirty()


# ---------------------------------------------------------------------------
# 편의 함수: 신경생성기 생성
# ---------------------------------------------------------------------------


def create_neurogenesis(
    state_dir: Path | str,
    semantic_memory: SemanticMemory | None = None,
    drift_threshold: float = DEFAULT_DRIFT_THRESHOLD,
    accuracy_window: int = DEFAULT_ACCURACY_WINDOW,
    freeze_confidence: float = DEFAULT_FREEZE_CONFIDENCE,
    max_cells: int = DEFAULT_MAX_CONCEPT_CELLS,
    stability_window: int = DEFAULT_STABILITY_WINDOW,
    drift_protection_sec: float = DEFAULT_DRIFT_PROTECTION_SEC,
    unfreeze_drift_threshold: float = DEFAULT_UNFREEZE_DRIFT_THRESHOLD,
) -> ConceptCellNeurogenesis:
    """개념 세포 신경생성기를 생성한다.

    Args:
        state_dir: 상태 파일 디렉토리
        semantic_memory: SemanticMemory 인스턴스
        drift_threshold: 개념 드리프트 감지 임계값
        accuracy_window: 정확도 추적 윈도우 크기
        freeze_confidence: 동결 신뢰도 임계값
        max_cells: 최대 개념 세포 수
        stability_window: 동결 전 연속 안정 관측 횟수
        drift_protection_sec: 드리프트 보호 기간 (초)
        unfreeze_drift_threshold: 동결 해제용 드리프트 임계값

    Returns:
        ConceptCellNeurogenesis: 생성된 신경생성기
    """
    return ConceptCellNeurogenesis(
        semantic_memory=semantic_memory,
        drift_threshold=drift_threshold,
        accuracy_window=accuracy_window,
        freeze_confidence=freeze_confidence,
        max_cells=max_cells,
        stability_window=stability_window,
        drift_protection_sec=drift_protection_sec,
        unfreeze_drift_threshold=unfreeze_drift_threshold,
        state_dir=state_dir,
    )
