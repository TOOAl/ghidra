#!/usr/bin/env python3
"""
메타학습기 (Meta-Learner)

MAML(Model-Agnostic Meta-Learning), Reptile, ProtoNet(Prototypical Networks)
연구를 바탕으로 "학습하는 학습"과 Few-shot 적응을 구현한다.

주요 특징:
  - Few-shot 적응: 소량 데이터로 새로운 작업에 빠르게 적응
  - Reptile 업데이트: 가중치 근접 기반 메타 업데이트 (1차 미분, 계산 효율적)
  - 메타 하이퍼파라미터 최적화: 학습률, 임계값 등을 스스로 조정
  - 작업 간 지식 전이: 이전 작업의 지식을 새로운 작업에 적용
  - 순수 Python, CPU-only, 외부 API 불필요
"""

from __future__ import annotations

import json
import threading
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

# ---------------------------------------------------------------------------
# 상수
# ---------------------------------------------------------------------------

DEFAULT_META_LR = 0.1  # 메타 학습률
DEFAULT_INNER_STEPS = 5  # 내부 적응 단계 수
DEFAULT_SUPPORT_SIZE = 5  # Few-shot 지원 샘플 수
DEFAULT_QUERY_SIZE = 5  # Few-shot 쿼리 샘플 수
DEFAULT_ADAPTATION_THRESHOLD = 0.1  # 적응 필요 임계값


# ---------------------------------------------------------------------------
# 데이터 모델
# ---------------------------------------------------------------------------


@dataclass
class TaskExperience:
    """작업 경험 기록.

    Attributes:
        task_id: 작업 고유 ID
        task_type: 작업 유형 (sentiment/nli/entity/all)
        support_data: 지원 데이터 (적응용)
        query_data: 쿼리 데이터 (검증용)
        performance: 작업 성능 (0.0 ~ 1.0)
        timestamp: 발생 시각
        context: 추가 맥락
    """

    task_id: str
    task_type: str
    support_data: dict[str, Any]
    query_data: dict[str, Any]
    performance: float
    timestamp: float
    context: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        """직렬화 가능한 딕셔너리로 변환한다."""
        return asdict(self)

    @staticmethod
    def from_dict(d: dict[str, Any]) -> TaskExperience:
        """딕셔너리에서 TaskExperience를 복원한다."""
        return TaskExperience(
            task_id=d.get("task_id", ""),
            task_type=d.get("task_type", ""),
            support_data=d.get("support_data", {}),
            query_data=d.get("query_data", {}),
            performance=d.get("performance", 0.0),
            timestamp=d.get("timestamp", time.time()),
            context=d.get("context", {}),
        )


# ---------------------------------------------------------------------------
# 메타학습기
# ---------------------------------------------------------------------------


class MetaLearner:
    """메타학습기: 새로운 작업에 빠르게 적응하는 학습 전략을 학습한다.

    Args:
        state_dir: 상태 파일 디렉토리
        meta_lr: 메타 학습률
        inner_steps: 내부 적응 단계 수
        support_size: Few-shot 지원 샘플 수
        query_size: Few-shot 쿼리 샘플 수
    """

    def __init__(
        self,
        state_dir: Path | str,
        meta_lr: float = DEFAULT_META_LR,
        inner_steps: int = DEFAULT_INNER_STEPS,
        support_size: int = DEFAULT_SUPPORT_SIZE,
        query_size: int = DEFAULT_QUERY_SIZE,
    ) -> None:
        self.state_dir = Path(state_dir)
        self.meta_lr = max(0.001, min(1.0, meta_lr))
        self.inner_steps = max(1, inner_steps)
        self.support_size = max(1, support_size)
        self.query_size = max(1, query_size)
        self._lock = threading.RLock()

        # 배치 쓰기: 디스크 I/O 병목 완화
        self._dirty: bool = False
        self._flush_interval: int = 5  # 5회 연산마다 디스크 동기화
        self._ops_since_flush: int = 0

        # 메타 파라미터 (학습 전략)
        self._meta_params: dict[str, float] = {
            "learning_rate": 0.1,
            "confidence_threshold": 0.5,
            "adaptation_rate": 0.2,
            "memory_weight": 0.5,
            "exploration_rate": 0.1,
        }

        # 작업 경험 저장소
        self._task_experiences: list[TaskExperience] = []
        self._task_type_performance: dict[str, list[float]] = {}

        # 메타 최적화 상태
        self._meta_update_count = 0
        self._last_meta_update = time.time()
        self._total_adaptations = 0

        # 지속성 경로
        self.params_path = self.state_dir / "meta_params.json"
        self.experiences_path = self.state_dir / "task_experiences.json"

        # 로드
        self._load_state()

    # ------------------------------------------------------------------
    # 내부: 지속성
    # ------------------------------------------------------------------

    def _load_state(self) -> None:
        """디스크에서 메타 상태를 로드한다."""
        try:
            if self.params_path.exists():
                raw = json.loads(self.params_path.read_text(encoding="utf-8"))
                self._meta_params = raw.get("params", self._meta_params)
                self._meta_update_count = raw.get("meta_update_count", 0)
                self._last_meta_update = raw.get("last_meta_update", time.time())
        except Exception:
            pass

        try:
            if self.experiences_path.exists():
                raw = json.loads(self.experiences_path.read_text(encoding="utf-8"))
                exps_raw = raw.get("experiences", [])
                self._task_experiences = [
                    TaskExperience.from_dict(it) for it in exps_raw
                ]
                for exp in self._task_experiences:
                    self._task_type_performance.setdefault(exp.task_type, []).append(
                        exp.performance
                    )
        except Exception:
            pass

    def _save_state(self) -> None:
        """메타 상태를 디스크에 저장한다."""
        try:
            self.state_dir.mkdir(parents=True, exist_ok=True)
            params_data: dict[str, Any] = {
                "params": self._meta_params,
                "meta_update_count": self._meta_update_count,
                "last_meta_update": self._last_meta_update,
            }
            self.params_path.write_text(
                json.dumps(params_data, ensure_ascii=False, indent=2),
                encoding="utf-8",
            )

            exps_data: dict[str, Any] = {
                "count": len(self._task_experiences),
                "experiences": [e.to_dict() for e in self._task_experiences],
            }
            self.experiences_path.write_text(
                json.dumps(exps_data, ensure_ascii=False, indent=2),
                encoding="utf-8",
            )
        except Exception:
            pass

    # ------------------------------------------------------------------
    # 공개 API: Few-shot 적응
    # ------------------------------------------------------------------

    def adapt_few_shot(
        self,
        task_type: str,
        support_examples: list[dict[str, Any]],
        current_params: dict[str, float],
    ) -> dict[str, Any]:
        """Few-shot 적응: 소량 데이터로 새로운 작업에 파라미터를 적응시킨다.

        Reptile 스타일의 1차 메타 업데이트를 사용한다.

        Args:
            task_type: 작업 유형
            support_examples: 지원 예시 목록
            current_params: 현재 파라미터

        Returns:
            dict: 적응된 파라미터와 메타 정보
        """
        with self._lock:
            if not support_examples:
                return {
                    "adapted_params": dict(current_params),
                    "adapted": False,
                    "message": "지원 예시가 없습니다.",
                }

            params = dict(current_params)
            n_support = min(len(support_examples), self.support_size)

            # 내부 적응 단계 (Reptile 스타일)
            adapted_params = dict(params)
            for _step in range(self.inner_steps):
                # 지원 데이터 기반 단순 경사 단계 (근사)
                grad_sum: dict[str, float] = {}
                for ex in support_examples[:n_support]:
                    outcome = ex.get("outcome", "neutral")
                    reward = {
                        "success": 1.0,
                        "partial": 0.5,
                        "failure": 0.0,
                    }.get(outcome, 0.0)
                    conf = ex.get("confidence", 0.5)

                    # 각 파라미터에 대한 근사 gradient
                    for p_name in params:
                        # 성공 시 파라미터 값을 목표 방향으로, 실패 시 반대 방향으로
                        target = 0.8 if reward > 0.5 else 0.2
                        grad = (target - params[p_name]) * reward * conf
                        grad_sum[p_name] = grad_sum.get(p_name, 0.0) + grad

                # 평균 gradient 적용
                for p_name, grad in grad_sum.items():
                    avg_grad = grad / n_support
                    adapted_params[p_name] = max(
                        0.0, min(1.0, params[p_name] + self.meta_lr * avg_grad)
                    )

            # 메타 업데이트: 원본과 적응된 파라미터 간 거리만큼 메타 업데이트
            meta_delta: dict[str, float] = {}
            for p_name in params:
                delta = adapted_params[p_name] - params[p_name]
                meta_delta[p_name] = delta

            # 메타 파라미터 업데이트 (학습률 자체를 적응)
            self._update_meta_params(meta_delta, support_examples)

            # 작업 경험 기록
            avg_performance = sum(
                {
                    "success": 1.0,
                    "partial": 0.5,
                    "failure": 0.0,
                }.get(ex.get("outcome", "neutral"), 0.0)
                for ex in support_examples[:n_support]
            ) / n_support

            exp = TaskExperience(
                task_id=f"task_{int(time.time() * 1000)}",
                task_type=task_type,
                support_data={"examples": support_examples[:n_support]},
                query_data={},
                performance=avg_performance,
                timestamp=time.time(),
            )
            self._task_experiences.append(exp)
            self._task_type_performance.setdefault(task_type, []).append(
                avg_performance
            )
            self._total_adaptations += 1
            self._mark_dirty()

            return {
                "adapted_params": adapted_params,
                "adapted": True,
                "task_type": task_type,
                "inner_steps": self.inner_steps,
                "avg_performance": round(avg_performance, 4),
                "meta_delta": {k: round(v, 4) for k, v in meta_delta.items()},
                "message": f"Few-shot 적응 완료 (성능: {avg_performance:.3f})",
            }

    def _update_meta_params(
        self,
        meta_delta: dict[str, float],
        support_examples: list[dict[str, Any]],
    ) -> None:
        """메타 하이퍼파라미터를 업데이트한다.

        적응 성공 여부에 따라 학습 전략을 스스로 조정한다.
        """
        self._meta_update_count += 1
        self._last_meta_update = time.time()

        # 최근 경험의 평균 보상
        recent_rewards = [
            {
                "success": 1.0,
                "partial": 0.5,
                "failure": 0.0,
            }.get(ex.get("outcome", "neutral"), 0.0)
            for ex in support_examples[-5:]
        ]
        avg_reward = sum(recent_rewards) / len(recent_rewards) if recent_rewards else 0.5

        # 학습률 적응: 보상이 낮으면 학습률 증가, 높으면 감소
        if avg_reward < 0.4:
            self._meta_params["learning_rate"] = min(
                0.5, self._meta_params["learning_rate"] * 1.1
            )
        elif avg_reward > 0.8:
            self._meta_params["learning_rate"] = max(
                0.01, self._meta_params["learning_rate"] * 0.95
            )

        # 탐험률 적응: 성능이 낮으면 탐험 증가
        self._meta_params["exploration_rate"] = max(
            0.01, min(0.5, 0.1 + (0.5 - avg_reward) * 0.2)
        )

    # ------------------------------------------------------------------
    # 공개 API: 작업 간 지식 전이
    # ------------------------------------------------------------------

    def transfer_knowledge(
        self,
        source_task_type: str,
        target_task_type: str,
        source_params: dict[str, float],
    ) -> dict[str, float]:
        """소스 작업의 지식을 타겟 작업으로 전이한다.

        Args:
            source_task_type: 소스 작업 유형
            target_task_type: 타겟 작업 유형
            source_params: 소스 파라미터

        Returns:
            dict: 전이된 파라미터
        """
        with self._lock:
            source_perfs = self._task_type_performance.get(source_task_type, [])
            target_perfs = self._task_type_performance.get(target_task_type, [])

            # 소스 성능이 높을수록 전이 가중치 증가
            source_avg = sum(source_perfs) / len(source_perfs) if source_perfs else 0.5
            target_avg = sum(target_perfs) / len(target_perfs) if target_perfs else 0.5

            # 전이 가중치: 소스 성능이 높고 타겟 성능이 낮으면 높게
            transfer_weight = max(0.0, min(1.0, source_avg * (1.0 - target_avg) * 0.5))

            transferred: dict[str, float] = {}
            for p_name, source_val in source_params.items():
                target_val = self._meta_params.get(p_name, source_val)
                # 전이 가중치만큼 혼합
                transferred[p_name] = max(
                    0.0,
                    min(1.0, target_val * (1.0 - transfer_weight) + source_val * transfer_weight),
                )

            return {
                "transferred_params": transferred,
                "transfer_weight": round(transfer_weight, 4),
                "source_avg_performance": round(source_avg, 4),
                "target_avg_performance": round(target_avg, 4),
            }

    # ------------------------------------------------------------------
    # 공개 API: 적응 필요 여부 판단
    # ------------------------------------------------------------------

    def adapt_from_evaluation(
        self, evaluation_context: dict[str, Any]
    ) -> dict[str, Any]:
        """자기평가기 결과를 받아 메타 파라미터와 학습 전략을 재적응한다.

        자기발전 루프의 핵심: 성능이 낮을수록 메타 학습률을 높이고,
        적응률을 공격적으로 조정하여 학습기가 스스로 회복하도록 유도한다.

        Args:
            evaluation_context: SelfEvaluator.get_improvement_context() 결과

        Returns:
            dict: 조정된 메타 파라미터와 적응 정보
        """
        with self._lock:
            overall_score = evaluation_context.get("overall_score", 0.5)
            degraded = evaluation_context.get("degraded", False)
            degradation_streak = evaluation_context.get("degradation_streak", 0)
            suggested_meta_lr = evaluation_context.get(
                "suggested_meta_lr", self.meta_lr
            )
            suggested_conf_thresh = evaluation_context.get(
                "suggested_confidence_threshold", 0.5
            )
            suggested_adapt_rate = evaluation_context.get(
                "suggested_adaptation_rate", 0.2
            )

            # 이전 메타 파라미터 백업 (전이 비교용)
            previous_params = dict(self._meta_params)

            # --- 메타 학습률 적응 ---
            # 성능이 임계값 이하이면 메타 학습률을 높여 빠르게 적응
            if degraded:
                self.meta_lr = min(0.5, max(suggested_meta_lr, self.meta_lr * 1.2))
                degradation_streak = max(degradation_streak, 1)
            else:
                # 성능이 정상이면 메타 학습률을 서서히 낮춰 안정화
                self.meta_lr = max(0.01, self.meta_lr * 0.98)

            # --- 메타 파라미터 개별 조정 ---
            # 학습률: 전체 메타 학습률과 연동
            self._meta_params["learning_rate"] = max(
                0.01, min(0.5, self.meta_lr)
            )

            # 신뢰도 임계값: 성능이 낮으면 더 엄격하게 (거짓 긍정 방지)
            self._meta_params["confidence_threshold"] = max(
                0.1, min(0.9, suggested_conf_thresh)
            )

            # 적응률: 성능이 낮을수록 높게 (공격적 재학습)
            self._meta_params["adaptation_rate"] = max(
                0.05, min(0.9, suggested_adapt_rate)
            )

            # 메모리 가중치: 성능이 낮으면 기억 의존도 증가
            self._meta_params["memory_weight"] = max(
                0.1, min(0.9, 0.5 + (0.5 - overall_score) * 0.5)
            )

            # 탐험률: 성능이 낮으면 탐험 증가 (새로운 패턴 발굴)
            self._meta_params["exploration_rate"] = max(
                0.01, min(0.5, 0.1 + (0.5 - overall_score) * 0.3)
            )

            # 메타 업데이트 카운트 증가
            self._meta_update_count += 1
            self._last_meta_update = time.time()
            self._total_adaptations += 1
            self._mark_dirty()

            # 파라미터 변경량 계산
            param_changes: dict[str, float] = {}
            for p_name in previous_params:
                if p_name in self._meta_params:
                    change = self._meta_params[p_name] - previous_params[p_name]
                    param_changes[p_name] = round(change, 4)

            return {
                "adapted": True,
                "overall_score": round(overall_score, 4),
                "degraded": degraded,
                "meta_lr": round(self.meta_lr, 4),
                "meta_params": dict(self._meta_params),
                "param_changes": param_changes,
                "meta_update_count": self._meta_update_count,
                "message": (
                    f"메타 파라미터 재적응 완료 "
                    f"(점수={overall_score:.3f}, 저하={'예' if degraded else '아니오'})"
                ),
            }

    def needs_adaptation(
        self, task_type: str, recent_performance: float
    ) -> tuple[bool, str]:
        """작업에 적응이 필요한지 판단한다.

        Args:
            task_type: 작업 유형
            recent_performance: 최근 성능

        Returns:
            (필요 여부, 이유)
        """
        past_perfs = self._task_type_performance.get(task_type, [])
        if not past_perfs:
            return True, "기존 경험 없음"

        past_avg = sum(past_perfs) / len(past_perfs)
        if recent_performance < past_avg - DEFAULT_ADAPTATION_THRESHOLD:
            return True, f"성능 저하: {recent_performance:.3f} < {past_avg:.3f}"

        return False, "적응 불필요"

    # ------------------------------------------------------------------
    # 공개 API: 통계
    # ------------------------------------------------------------------

    def get_stats(self) -> dict[str, Any]:
        """메타학습기 통계를 반환한다."""
        with self._lock:
            type_stats: dict[str, dict[str, Any]] = {}
            for t_type, perfs in self._task_type_performance.items():
                type_stats[t_type] = {
                    "count": len(perfs),
                    "avg_performance": round(sum(perfs) / len(perfs), 4),
                    "best_performance": round(max(perfs), 4),
                    "worst_performance": round(min(perfs), 4),
                }

            return {
                "meta_params": dict(self._meta_params),
                "meta_update_count": self._meta_update_count,
                "total_adaptations": self._total_adaptations,
                "task_experiences": len(self._task_experiences),
                "task_type_stats": type_stats,
                "last_meta_update": round(self._last_meta_update, 2),
            }

    def get_meta_params(self) -> dict[str, float]:
        """현재 메타 파라미터를 반환한다."""
        with self._lock:
            return dict(self._meta_params)

    def _mark_dirty(self) -> None:
        """데이터 변경 표시 및 배치 임계치 도달 시 디스크 동기화."""
        self._dirty = True
        self._ops_since_flush += 1
        if self._ops_since_flush >= self._flush_interval:
            self._save_state()
            self._dirty = False
            self._ops_since_flush = 0

    def flush(self) -> None:
        """명시적으로 디스크에 현재 상태를 동기화한다."""
        with self._lock:
            if self._dirty:
                self._save_state()
                self._dirty = False
                self._ops_since_flush = 0

    def clear(self) -> None:
        """모든 메타 상태를 삭제한다."""
        with self._lock:
            self._task_experiences = []
            self._task_type_performance = {}
            self._meta_update_count = 0
            self._mark_dirty()


# ---------------------------------------------------------------------------
# 편의 함수: 메타학습기 생성
# ---------------------------------------------------------------------------


def create_meta_learner(
    state_dir: Path | str,
    meta_lr: float = DEFAULT_META_LR,
) -> MetaLearner:
    """메타학습기를 생성한다.

    Args:
        state_dir: 상태 파일 디렉토리
        meta_lr: 메타 학습률

    Returns:
        MetaLearner: 생성된 메타학습기
    """
    return MetaLearner(
        state_dir=state_dir,
        meta_lr=meta_lr,
    )
