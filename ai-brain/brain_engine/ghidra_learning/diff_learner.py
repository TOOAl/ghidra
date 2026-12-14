#!/usr/bin/env python3
"""
프로그램 차이 분석 학습기 (Diff Learner)

두 이진 파일 또는 함수를 비교하여 변경 사항을 탐지한다.
Ghidra Program Diff / Version Tracking 기능을 순수 Python으로 학습:

  - 함수 수준 차이: 추가/수정/삭제된 함수 식별
  - 명령어 수준 차이: 개별 어셈블리 명령어 변경점 탐지
  - 기본 블록 차이: 블록 구조 변경 탐지
  - 자기평가기 + 메타학습기로 변화 패턴 학습 및 적응

CPU-only, 순수 Python, 외부 바이너리 분석 도구 불필요.
"""

from __future__ import annotations

import json
import threading
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

from brain_engine.self_learning import (
    DEFAULT_CONSOLIDATE_INTERVAL,
    DEFAULT_STM_CAPACITY,
    create_memory_system,
    create_meta_learner,
    create_self_evaluator,
)

# ---------------------------------------------------------------------------
# 상수
# ---------------------------------------------------------------------------

DEFAULT_DIFF_THRESHOLD = 0.3  # 차이 임계값 (이상이면 유의미한 변경)
DEFAULT_MAX_DIFF_ENTRIES = 5000  # 최대 차이 항목 수

# 변경 유형
CHANGE_ADDED = "added"
CHANGE_MODIFIED = "modified"
CHANGE_DELETED = "deleted"
CHANGE_UNCHANGED = "unchanged"


# ---------------------------------------------------------------------------
# 데이터 모델
# ---------------------------------------------------------------------------


@dataclass
class DiffEntry:
    """단일 차이 항목.

    Attributes:
        diff_id: 차이 고유 ID
        entity_type: "function", "basic_block", "instruction", "byte"
        entity_id: 엔티티 ID (함수명, 주소 등)
        change_type: "added", "modified", "deleted", "unchanged"
        old_value: 변경 전 값 (문자열 표현)
        new_value: 변경 후 값 (문자열 표현)
        similarity: 유사도 (0.0 ~ 1.0, unchanged이면 1.0)
        significance: 변경 중요도 (0.0 ~ 1.0)
        timestamp: 탐지 시각
    """

    diff_id: str
    entity_type: str
    entity_id: str
    change_type: str = CHANGE_UNCHANGED
    old_value: str = ""
    new_value: str = ""
    similarity: float = 1.0
    significance: float = 0.0
    timestamp: float = 0.0

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @staticmethod
    def from_dict(d: dict[str, Any]) -> DiffEntry:
        return DiffEntry(
            diff_id=d.get("diff_id", ""),
            entity_type=d.get("entity_type", ""),
            entity_id=d.get("entity_id", ""),
            change_type=d.get("change_type", CHANGE_UNCHANGED),
            old_value=d.get("old_value", ""),
            new_value=d.get("new_value", ""),
            similarity=d.get("similarity", 1.0),
            significance=d.get("significance", 0.0),
            timestamp=d.get("timestamp", time.time()),
        )


# ---------------------------------------------------------------------------
# 차이 분석 학습기
# ---------------------------------------------------------------------------


class DiffLearner:
    """이진 파일/함수 차이 분석기.

    Args:
        state_dir: 상태 파일 디렉토리
        memory: 다중 시간축 기억 시스템 (선택)
        meta_learner: 메타학습기 (선택)
        evaluator: 자기평가기 (선택)
        diff_threshold: 차이 임계값
        max_diff_entries: 최대 차이 항목 수
    """

    def __init__(
        self,
        state_dir: Path | str,
        memory: Any = None,
        meta_learner: Any = None,
        evaluator: Any = None,
        diff_threshold: float = DEFAULT_DIFF_THRESHOLD,
        max_diff_entries: int = DEFAULT_MAX_DIFF_ENTRIES,
    ) -> None:
        self.state_dir = Path(state_dir)
        self.diff_threshold = max(0.0, min(1.0, diff_threshold))
        self.max_diff_entries = max(1, max_diff_entries)
        self._lock = threading.RLock()

        # 메타 파라미터 (자기발전 루프에서 적응 가능)
        self._adaptable_params: dict[str, float] = {
            "diff_threshold": self.diff_threshold,
            "max_diff_entries_scale": 1.0,
        }

        self.memory = memory or create_memory_system(
            state_dir=state_dir,
            stm_capacity=DEFAULT_STM_CAPACITY,
            consolidate_interval=DEFAULT_CONSOLIDATE_INTERVAL,
        )
        self.meta_learner = meta_learner or create_meta_learner(state_dir=state_dir)
        self.evaluator = evaluator or create_self_evaluator(state_dir=state_dir)

        # 차이 분석 상태
        self._diff_entries: dict[str, DiffEntry] = {}
        self._diff_order: list[str] = []
        self._total_diffs = 0
        self._total_comparisons = 0
        self._last_diff_summary: dict[str, Any] = {}

        # 지속성 경로
        self.diffs_path = self.state_dir / "diff_entries.json"

        # 배치 쓰기: 디스크 I/O 병목 완화
        self._dirty: bool = False
        self._flush_interval: int = 5
        self._ops_since_flush: int = 0

        # 로드
        self._load_diffs()

    # ------------------------------------------------------------------
    # 내부: 배치 쓰기 (Batched Write)
    # ------------------------------------------------------------------

    def _mark_dirty(self) -> None:
        """데이터 변경 표시 및 배치 임계치 도달 시 디스크 동기화."""
        self._dirty = True
        self._ops_since_flush += 1
        if self._ops_since_flush >= self._flush_interval:
            self._save_diffs()
            self._dirty = False
            self._ops_since_flush = 0

    def flush(self) -> None:
        """명시적으로 디스크에 현재 상태를 동기화한다."""
        with self._lock:
            if self._dirty:
                self._save_diffs()
                self._dirty = False
                self._ops_since_flush = 0

    # ------------------------------------------------------------------
    # 내부: 지속성
    # ------------------------------------------------------------------

    def _load_diffs(self) -> None:
        if not self.diffs_path.exists():
            self._diff_entries = {}
            self._diff_order = []
            return
        try:
            raw = json.loads(self.diffs_path.read_text(encoding="utf-8"))
            diffs_raw = raw.get("diffs", [])
            self._diff_entries = {
                d.diff_id: d for d in (DiffEntry.from_dict(it) for it in diffs_raw)
            }
            self._diff_order = list(self._diff_entries.keys())
            self._total_diffs = len(self._diff_entries)
        except Exception:
            self._diff_entries = {}
            self._diff_order = []

    def _save_diffs(self) -> None:
        try:
            self.state_dir.mkdir(parents=True, exist_ok=True)
            data: dict[str, Any] = {
                "count": len(self._diff_entries),
                "diffs": [d.to_dict() for d in self._diff_entries.values()],
            }
            self.diffs_path.write_text(
                json.dumps(data, ensure_ascii=False, indent=2),
                encoding="utf-8",
            )
        except Exception:
            pass

    # ------------------------------------------------------------------
    # 공개 API: 함수 수준 차이 분석
    # ------------------------------------------------------------------

    def compare_functions(
        self,
        old_functions: list[dict[str, Any]],
        new_functions: list[dict[str, Any]],
        comparison_name: str = "unknown",
    ) -> dict[str, Any]:
        """두 버전의 함수 목록을 비교한다.

        Args:
            old_functions: 이전 버전 함수 목록 (이름, 명령어, 주소 등)
            new_functions: 새 버전 함수 목록
            comparison_name: 비교 이름

        Returns:
            dict: 차이 분석 결과 요약
        """
        with self._lock:
            old_map = {f.get("name", f"unk_{i}"): f for i, f in enumerate(old_functions)}
            new_map = {f.get("name", f"unk_{i}"): f for i, f in enumerate(new_functions)}

            old_names = set(old_map.keys())
            new_names = set(new_map.keys())

            added_names = new_names - old_names
            deleted_names = old_names - new_names
            common_names = old_names & new_names

            diffs: list[DiffEntry] = []

            # 추가된 함수
            for name in added_names:
                diff = DiffEntry(
                    diff_id=f"diff_{comparison_name}_added_{len(diffs)}",
                    entity_type="function",
                    entity_id=name,
                    change_type=CHANGE_ADDED,
                    old_value="",
                    new_value=new_map[name].get("mnemonic_list", []),
                    similarity=0.0,
                    significance=0.9,
                    timestamp=time.time(),
                )
                diffs.append(diff)
                self._diff_entries[diff.diff_id] = diff
                self._diff_order.append(diff.diff_id)

            # 삭제된 함수
            for name in deleted_names:
                diff = DiffEntry(
                    diff_id=f"diff_{comparison_name}_deleted_{len(diffs)}",
                    entity_type="function",
                    entity_id=name,
                    change_type=CHANGE_DELETED,
                    old_value=old_map[name].get("mnemonic_list", []),
                    new_value="",
                    similarity=0.0,
                    significance=0.9,
                    timestamp=time.time(),
                )
                diffs.append(diff)
                self._diff_entries[diff.diff_id] = diff
                self._diff_order.append(diff.diff_id)

            # 공통 함수: 명령어 수준 차이
            for name in common_names:
                old_fn = old_map[name]
                new_fn = new_map[name]

                old_mnemonics = old_fn.get("mnemonic_list", [])
                new_mnemonics = new_fn.get("mnemonic_list", [])

                similarity = self._sequence_similarity(old_mnemonics, new_mnemonics)

                if similarity < 1.0 - self.diff_threshold:
                    # 수정된 함수
                    diff = DiffEntry(
                        diff_id=f"diff_{comparison_name}_modified_{len(diffs)}",
                        entity_type="function",
                        entity_id=name,
                        change_type=CHANGE_MODIFIED,
                        old_value=str(old_mnemonics[:10]),
                        new_value=str(new_mnemonics[:10]),
                        similarity=similarity,
                        significance=1.0 - similarity,
                        timestamp=time.time(),
                    )
                    diffs.append(diff)
                    self._diff_entries[diff.diff_id] = diff
                    self._diff_order.append(diff.diff_id)
                else:
                    # 변경 없음
                    diff = DiffEntry(
                        diff_id=f"diff_{comparison_name}_unchanged_{len(diffs)}",
                        entity_type="function",
                        entity_id=name,
                        change_type=CHANGE_UNCHANGED,
                        old_value=str(old_mnemonics[:5]),
                        new_value=str(new_mnemonics[:5]),
                        similarity=similarity,
                        significance=0.0,
                        timestamp=time.time(),
                    )
                    diffs.append(diff)
                    self._diff_entries[diff.diff_id] = diff
                    self._diff_order.append(diff.diff_id)

            # 크기 제한
            if len(self._diff_entries) > self.max_diff_entries:
                self._diff_entries = dict(
                    list(self._diff_entries.items())[-self.max_diff_entries:]
                )
                self._diff_order = list(self._diff_entries.keys())

            self._total_diffs = len(self._diff_entries)
            self._total_comparisons += 1

            # 요약 생성
            summary = self._generate_diff_summary(diffs, comparison_name)
            self._last_diff_summary = summary

            # 메타학습기로 변화 패턴 학습
            self._meta_learn_diff_pattern(diffs, comparison_name)

            # 자기 평가 기록
            change_rate = (
                (len(added_names) + len(deleted_names) + len(common_names)) / max(len(old_names | new_names), 1)
            )
            self.evaluator.record_inference(
                confidence=1.0 - change_rate,
                latency_ms=0.5,
                feedback="correct",
            )

            # 기억 항목 저장
            self.memory.store(
                content=f"프로그램 차이 분석 '{comparison_name}': 추가 {len(added_names)}, 삭제 {len(deleted_names)}, 수정 {sum(1 for d in diffs if d.change_type == CHANGE_MODIFIED)}",
                source="diff",
                importance=0.8,
                tags=["diff", "program_diff", comparison_name],
            )

            self._save_diffs()
            return summary

    def _sequence_similarity(
        self,
        seq_a: list[str],
        seq_b: list[str],
    ) -> float:
        """두 명령어 시퀀스의 유사도를 계산한다 (간단한 LCS 기반)."""
        if not seq_a and not seq_b:
            return 1.0
        if not seq_a or not seq_b:
            return 0.0

        # 간단한 최장 공통 부분 수열(LCS) 길이 계산
        m, n = len(seq_a), len(seq_b)
        # 메모리 효율을 위해 두 행만 사용
        prev = [0] * (n + 1)
        curr = [0] * (n + 1)

        for i in range(1, m + 1):
            for j in range(1, n + 1):
                if seq_a[i - 1] == seq_b[j - 1]:
                    curr[j] = prev[j - 1] + 1
                else:
                    curr[j] = max(prev[j], curr[j - 1])
            prev, curr = curr, prev

        lcs_length = prev[n]
        max_len = max(m, n)
        return lcs_length / max_len if max_len > 0 else 0.0

    def _generate_diff_summary(
        self,
        diffs: list[DiffEntry],
        comparison_name: str,
    ) -> dict[str, Any]:
        """차이 분석 요약을 생성한다."""
        added = [d for d in diffs if d.change_type == CHANGE_ADDED]
        deleted = [d for d in diffs if d.change_type == CHANGE_DELETED]
        modified = [d for d in diffs if d.change_type == CHANGE_MODIFIED]
        unchanged = [d for d in diffs if d.change_type == CHANGE_UNCHANGED]

        total = len(diffs)
        change_rate = (
            (len(added) + len(deleted) + len(modified)) / total if total > 0 else 0.0
        )

        avg_significance = (
            sum(d.significance for d in diffs) / total if total > 0 else 0.0
        )

        return {
            "comparison_name": comparison_name,
            "total_entities": total,
            "added": len(added),
            "deleted": len(deleted),
            "modified": len(modified),
            "unchanged": len(unchanged),
            "change_rate": round(change_rate, 4),
            "avg_significance": round(avg_significance, 4),
            "is_significant_change": change_rate >= self.diff_threshold,
            "significant_diffs": [
                {
                    "entity_id": d.entity_id,
                    "change_type": d.change_type,
                    "significance": round(d.significance, 4),
                }
                for d in diffs
                if d.significance >= self.diff_threshold
            ][:10],
        }

    def _meta_learn_diff_pattern(
        self,
        diffs: list[DiffEntry],
        comparison_name: str,
    ) -> None:
        """메타학습기로 변화 패턴을 학습한다."""
        [d.change_type for d in diffs]
        support_examples = [
            {
                "outcome": "success" if d.change_type != CHANGE_UNCHANGED else "neutral",
                "confidence": d.significance,
            }
            for d in diffs[: self.meta_learner.support_size]
        ]

        if support_examples:
            self.meta_learner.adapt_few_shot(
                task_type="binary_diff",
                support_examples=support_examples,
                current_params={
                    "learning_rate": 0.1,
                    "confidence_threshold": self.diff_threshold,
                    "adaptation_rate": 0.2,
                    "memory_weight": 0.5,
                    "exploration_rate": 0.1,
                },
            )

    # ------------------------------------------------------------------
    # 공개 API: 바이트 수준 차이 (간단)
    # ------------------------------------------------------------------

    def compare_binaries(
        self,
        old_bytes: bytes,
        new_bytes: bytes,
        comparison_name: str = "binary_diff",
    ) -> dict[str, Any]:
        """두 바이트 시퀀스를 비교한다.

        Args:
            old_bytes: 이전 바이트 시퀀스
            new_bytes: 새 바이트 시퀀스
            comparison_name: 비교 이름

        Returns:
            dict: 바이트 수준 차이 결과
        """
        with self._lock:
            old_len = len(old_bytes)
            new_len = len(new_bytes)
            min_len = min(old_len, new_len)

            byte_diffs = 0
            for i in range(min_len):
                if old_bytes[i] != new_bytes[i]:
                    byte_diffs += 1

            length_diff = abs(new_len - old_len)
            total_diff = byte_diffs + length_diff
            max_len = max(old_len, new_len)

            similarity = 1.0 - (total_diff / max_len) if max_len > 0 else 1.0

            diff_entry = DiffEntry(
                diff_id=f"diff_{comparison_name}_bytes",
                entity_type="binary",
                entity_id=comparison_name,
                change_type=(
                    CHANGE_MODIFIED if similarity < 1.0 else CHANGE_UNCHANGED
                ),
                old_value=f"{old_len} bytes",
                new_value=f"{new_len} bytes",
                similarity=similarity,
                significance=1.0 - similarity,
                timestamp=time.time(),
            )
            self._diff_entries[diff_entry.diff_id] = diff_entry
            self._diff_order.append(diff_entry.diff_id)
            self._total_diffs = len(self._diff_entries)
            self._save_diffs()

            return {
                "comparison_name": comparison_name,
                "old_size": old_len,
                "new_size": new_len,
                "byte_differences": byte_diffs,
                "length_difference": length_diff,
                "similarity": round(similarity, 4),
                "is_modified": similarity < 1.0,
            }

    # ------------------------------------------------------------------
    # 공개 API: 메타 파라미터 적응 (자기발전 루프)
    # ------------------------------------------------------------------

    def get_adaptable_params(self) -> dict[str, float]:
        """적응 가능한 파라미터를 반환한다.

        Returns:
            dict: 파라미터 이름 -> 현재 값
        """
        with self._lock:
            return dict(self._adaptable_params)

    def adapt_params(self, meta_params: dict[str, float]) -> dict[str, Any]:
        """메타학습기의 파라미터를 받아 차이 분석 설정을 재적응한다.

        Args:
            meta_params: 메타 파라미터 (confidence_threshold, adaptation_rate, ...)

        Returns:
            dict: 적용 결과 (변경된 파라미터, 이전 값)
        """
        with self._lock:
            previous = dict(self._adaptable_params)
            changes: dict[str, Any] = {}

            # diff_threshold: confidence_threshold 기반으로 조정
            if "confidence_threshold" in meta_params:
                new_val = max(
                    0.1, min(0.95, float(meta_params["confidence_threshold"]))
                )
                self._adaptable_params["diff_threshold"] = new_val
                self.diff_threshold = new_val
                changes["diff_threshold"] = {
                    "previous": previous["diff_threshold"],
                    "current": new_val,
                }

            # max_diff_entries_scale: memory_weight 기반
            if "memory_weight" in meta_params:
                scale = max(
                    0.5,
                    min(2.0, 1.0 + (float(meta_params["memory_weight"]) - 0.5)),
                )
                self._adaptable_params["max_diff_entries_scale"] = scale
                self.max_diff_entries = max(
                    100, int(DEFAULT_MAX_DIFF_ENTRIES * scale)
                )
                changes["max_diff_entries_scale"] = {
                    "previous": previous["max_diff_entries_scale"],
                    "current": scale,
                }

            self._mark_dirty()

            return {
                "adapted": bool(changes),
                "changes": changes,
                "current_params": dict(self._adaptable_params),
                "message": "Diff 파라미터 재적응 완료",
            }

    # ------------------------------------------------------------------
    # 공개 API: 통계
    # ------------------------------------------------------------------

    def get_stats(self) -> dict[str, Any]:
        """차이 분석 학습기 통계를 반환한다."""
        with self._lock:
            change_types: dict[str, int] = {}
            for d in self._diff_entries.values():
                change_types[d.change_type] = change_types.get(d.change_type, 0) + 1

            avg_significance = (
                sum(d.significance for d in self._diff_entries.values()) / len(self._diff_entries)
                if self._diff_entries
                else 0.0
            )

            return {
                "total_diffs": self._total_diffs,
                "total_comparisons": self._total_comparisons,
                "change_type_distribution": change_types,
                "avg_significance": round(avg_significance, 4),
                "diff_threshold": self.diff_threshold,
                "last_summary": self._last_diff_summary,
                "max_diff_entries": self.max_diff_entries,
            }

    def get_significant_diffs(self, limit: int = 20) -> list[dict[str, Any]]:
        """중요도가 높은 차이 항목을 반환한다."""
        with self._lock:
            significant = [
                d for d in self._diff_entries.values()
                if d.significance >= self.diff_threshold
            ]
            significant.sort(key=lambda d: d.significance, reverse=True)
            return [d.to_dict() for d in significant[:limit]]

    def clear(self) -> None:
        """모든 차이 데이터를 삭제한다."""
        with self._lock:
            self._diff_entries = {}
            self._diff_order = []
            self._total_diffs = 0
            self._total_comparisons = 0
            self._last_diff_summary = {}
            self._save_diffs()


# ---------------------------------------------------------------------------
# 편의 함수: 차이 분석 학습기 생성
# ---------------------------------------------------------------------------


def create_diff_learner(
    state_dir: Path | str,
    memory: Any = None,
    meta_learner: Any = None,
    evaluator: Any = None,
) -> DiffLearner:
    """차이 분석 학습기를 생성한다.

    Args:
        state_dir: 상태 파일 디렉토리
        memory: 다중 시간축 기억 시스템
        meta_learner: 메타학습기
        evaluator: 자기평가기

    Returns:
        DiffLearner: 생성된 차이 분석 학습기
    """
    return DiffLearner(
        state_dir=state_dir,
        memory=memory,
        meta_learner=meta_learner,
        evaluator=evaluator,
    )
