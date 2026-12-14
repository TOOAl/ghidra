#!/usr/bin/env python3
"""
교차 홈스타시스 가소성 (Homeostatic Plasticity)

Nature Communications(2025)의 교차 홈스타시스 가소성 연구를 바탕으로,
흥분성 및 억성 시냅스의 균형을 자동으로 유지하여 네트워크가
자기지속적 억제-안정 체제(inhibition-stabilized regime)로 수렴하도록 한다.

주요 특징:
  - Hebbian 학습: "동시에 발화하는 뉴런은 함께 연결된다" 국소 학습 규칙
  - 홈스타시스 가소성: 뉴런 활동 범위를 목표 범위 내로 유지
  - 교차 홈스타시스: 흥분-억제 시냅스 가중치 동시 조정
  - 순수 Python, CPU-only, 외부 API 불필요
"""

from __future__ import annotations

import json
import threading
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

# ---------------------------------------------------------------------------
# 상수
# ---------------------------------------------------------------------------

DEFAULT_EXC_SETPOINT = 5.0  # 흥분성 뉴런 활동 목표치 (Hz)
DEFAULT_INH_SETPOINT = 10.0  # 억제성 뉴런 활동 목표치 (Hz)
DEFAULT_LEARNING_RATE = 0.01  # 가소성 학습률
DEFAULT_HOMEOSTASIS_RATE = 0.005  # 홈스타시스 조정 학습률
DEFAULT_WEIGHT_BOUND = 2.0  # 가중치 상한/하한
DEFAULT_SETPOINT_ADAPT_RATE = 0.001  # setpoint 자동 조정 학습률
DEFAULT_EI_RATIO_TARGET = 0.5  # 목표 흥분-억제 비율 (E/(E+I))
DEFAULT_ACTIVITY_HISTORY_WINDOW = 50  # 활동 이력 윈도우 크기


# ---------------------------------------------------------------------------
# 데이터 모델
# ---------------------------------------------------------------------------


@dataclass
class SynapticWeight:
    """시냅스 가중치.

    Attributes:
        synapse_id: 시냅스 고유 ID
        pre_neuron: 선회 뉴런 ID
        post_neuron: 후회 뉴런 ID
        weight: 현재 가중치
        weight_type: "excitatory" 또는 "inhibitory"
        last_updated: 마지막 업데이트 시각
    """

    synapse_id: str
    pre_neuron: str
    post_neuron: str
    weight: float = 0.5
    weight_type: str = "excitatory"
    last_updated: float = 0.0

    def to_dict(self) -> dict[str, Any]:
        """직렬화 가능한 딕셔너리로 변환한다."""
        return {
            "synapse_id": self.synapse_id,
            "pre_neuron": self.pre_neuron,
            "post_neuron": self.post_neuron,
            "weight": self.weight,
            "weight_type": self.weight_type,
            "last_updated": self.last_updated,
        }

    @staticmethod
    def from_dict(d: dict[str, Any]) -> SynapticWeight:
        """딕셔너리에서 SynapticWeight를 복원한다."""
        return SynapticWeight(
            synapse_id=d.get("synapse_id", ""),
            pre_neuron=d.get("pre_neuron", ""),
            post_neuron=d.get("post_neuron", ""),
            weight=d.get("weight", 0.5),
            weight_type=d.get("weight_type", "excitatory"),
            last_updated=d.get("last_updated", time.time()),
        )


# ---------------------------------------------------------------------------
# 교차 홈스타시스 가소성기
# ---------------------------------------------------------------------------


class HomeostaticPlasticity:
    """교차 홈스타시스 가소성기.

    흥분성 및 억성 시냅스 가중치를 동시 조정하여 네트워크가
    안정적인 억제-안정 체제로 수렴하도록 한다.

    Args:
        exc_setpoint: 흥분성 뉴런 활동 목표치
        inh_setpoint: 억제성 뉴런 활동 목표치
        learning_rate: Hebbian 학습률
        homeostasis_rate: 홈스타시스 조정 학습률
        weight_bound: 가중치 절댓값 상한
    """

    def __init__(
        self,
        exc_setpoint: float = DEFAULT_EXC_SETPOINT,
        inh_setpoint: float = DEFAULT_INH_SETPOINT,
        learning_rate: float = DEFAULT_LEARNING_RATE,
        homeostasis_rate: float = DEFAULT_HOMEOSTASIS_RATE,
        weight_bound: float = DEFAULT_WEIGHT_BOUND,
        setpoint_adapt_rate: float = DEFAULT_SETPOINT_ADAPT_RATE,
        ei_ratio_target: float = DEFAULT_EI_RATIO_TARGET,
        activity_history_window: int = DEFAULT_ACTIVITY_HISTORY_WINDOW,
        state_dir: Path | str | None = None,
    ) -> None:
        self._lock = threading.RLock()

        self.exc_setpoint = max(0.1, exc_setpoint)
        self.inh_setpoint = max(0.1, inh_setpoint)
        self.learning_rate = max(0.001, min(1.0, learning_rate))
        self.homeostasis_rate = max(0.0001, min(0.1, homeostasis_rate))
        self.weight_bound = max(0.1, weight_bound)
        self.setpoint_adapt_rate = max(0.0, min(0.1, setpoint_adapt_rate))
        self.ei_ratio_target = max(0.0, min(1.0, ei_ratio_target))
        self.activity_history_window = max(10, activity_history_window)

        # 시냅스 가중치 저장소
        self._weights: dict[str, SynapticWeight] = {}

        # 뉴런 활동 추적
        self._neuron_activity: dict[str, float] = {}  # neuron_id -> 현재 발화 rate
        self._neuron_activity_history: dict[str, list[float]] = {}

        # E/I 비율 추적 (교차 홈스타시스)
        self._ei_ratio_history: list[float] = []

        # 가소성 통계
        self._hebbian_updates = 0
        self._homeostasis_updates = 0
        self._setpoint_adaptations = 0
        self._last_update_time = time.time()

        # 배치 쓰기: 디스크 I/O 병목 완화
        self._dirty: bool = False
        self._flush_interval: int = 5  # 5회 연산마다 디스크 동기화
        self._ops_since_flush: int = 0

        # 지속성 경로
        self.state_dir = Path(state_dir) if state_dir else Path("ai-brain/state")
        self.weights_path = self.state_dir / "synaptic_weights.json"

        # 로드
        self._load_weights()

    # ------------------------------------------------------------------
    # 내부: 지속성
    # ------------------------------------------------------------------

    def _load_weights(self) -> None:
        """디스크에서 시냅스 가중치를 로드한다."""
        if not self.weights_path.exists():
            self._weights = {}
            return
        try:
            raw = json.loads(self.weights_path.read_text(encoding="utf-8"))
            weights_raw = raw.get("weights", [])
            self._weights = {
                w.synapse_id: w for w in (SynapticWeight.from_dict(it) for it in weights_raw)
            }
        except Exception:
            self._weights = {}

    def _save_weights(self) -> None:
        """시냅스 가중치를 디스크에 저장한다."""
        try:
            self.state_dir.mkdir(parents=True, exist_ok=True)
            data: dict[str, Any] = {
                "count": len(self._weights),
                "weights": [w.to_dict() for w in self._weights.values()],
            }
            self.weights_path.write_text(
                json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8"
            )
        except Exception:
            pass

    def _mark_dirty(self) -> None:
        """데이터 변경 표시 및 배치 임계치 도달 시 디스크 동기화."""
        self._dirty = True
        self._ops_since_flush += 1
        if self._ops_since_flush >= self._flush_interval:
            self._save_weights()
            self._dirty = False
            self._ops_since_flush = 0

    def flush(self) -> None:
        """명시적으로 디스크에 현재 상태를 동기화한다."""
        with self._lock:
            if self._dirty:
                self._save_weights()
                self._dirty = False
                self._ops_since_flush = 0

    # ------------------------------------------------------------------
    # 공개 API: 시냅스 관리
    # ------------------------------------------------------------------

    def add_synapse(
        self,
        pre_neuron: str,
        post_neuron: str,
        weight_type: str = "excitatory",
        initial_weight: float = 0.5,
    ) -> str:
        """시냅스를 추가한다.

        Args:
            pre_neuron: 선회 뉴런 ID
            post_neuron: 후회 뉴런 ID
            weight_type: "excitatory" 또는 "inhibitory"
            initial_weight: 초기 가중치

        Returns:
            str: 생성된 시냅스 ID
        """
        with self._lock:
            syn_id = f"syn_{int(time.time() * 1000)}_{len(self._weights)}"
            now = time.time()
            weight = SynapticWeight(
                synapse_id=syn_id,
                pre_neuron=pre_neuron,
                post_neuron=post_neuron,
                weight=max(-self.weight_bound, min(self.weight_bound, initial_weight)),
                weight_type=weight_type,
                last_updated=now,
            )
            self._weights[syn_id] = weight
            self._mark_dirty()
            return syn_id

    def get_weight(self, synapse_id: str) -> float | None:
        """시냅스 가중치를 반환한다."""
        with self._lock:
            w = self._weights.get(synapse_id)
            return w.weight if w else None

    def set_neuron_activity(self, neuron_id: str, activity: float) -> None:
        """뉴런 활동률을 설정한다.

        Args:
            neuron_id: 뉴런 ID
            activity: 활동률 (Hz 또는 정규화된 값)
        """
        with self._lock:
            self._neuron_activity[neuron_id] = max(0.0, activity)
            if neuron_id not in self._neuron_activity_history:
                self._neuron_activity_history[neuron_id] = []
            self._neuron_activity_history[neuron_id].append(max(0.0, activity))
            if len(self._neuron_activity_history[neuron_id]) > 100:
                self._neuron_activity_history[neuron_id] = self._neuron_activity_history[
                    neuron_id
                ][-100:]

    def get_neuron_activity(self, neuron_id: str) -> float:
        """뉴런 활동률을 반환한다."""
        with self._lock:
            return self._neuron_activity.get(neuron_id, 0.0)

    # ------------------------------------------------------------------
    # 공개 API: Hebbian 학습
    # ------------------------------------------------------------------

    def hebbian_update(
        self,
        pre_neuron: str,
        post_neuron: str,
        synapse_id: str | None = None,
    ) -> float:
        """Hebbian 학습 규칙을 적용한다.

        "동시에 발화하는 뉴런은 함께 연결된다" - 선회와 후회가 동시에
        발화하면 시냅스 가중치를 증가시킨다.

        Args:
            pre_neuron: 선회 뉴런 ID
            post_neuron: 후회 뉴런 ID
            synapse_id: 시냅스 ID (생략 시 자동 생성/조회)

        Returns:
            float: 업데이트된 가중치
        """
        with self._lock:
            # 시냅스 조회 또는 생성
            if synapse_id is None:
                synapse_id = self._find_synapse(pre_neuron, post_neuron)
                if synapse_id is None:
                    synapse_id = self.add_synapse(
                        pre_neuron, post_neuron, "excitatory"
                    )

            weight = self._weights.get(synapse_id)
            if weight is None:
                return 0.0

            pre_act = self._neuron_activity.get(pre_neuron, 0.0)
            post_act = self._neuron_activity.get(post_neuron, 0.0)

            # Hebbian 규칙: Δw = η * pre * post
            delta = self.learning_rate * pre_act * post_act
            new_weight = max(
                -self.weight_bound,
                min(self.weight_bound, weight.weight + delta),
            )
            weight.weight = new_weight
            weight.last_updated = time.time()
            self._hebbian_updates += 1

            return new_weight

    def _find_synapse(
        self, pre_neuron: str, post_neuron: str
    ) -> str | None:
        """두 뉴런 사이의 시냅스 ID를 찾는다."""
        for syn_id, w in self._weights.items():
            if w.pre_neuron == pre_neuron and w.post_neuron == post_neuron:
                return syn_id
        return None

    # ------------------------------------------------------------------
    # 공개 API: 교차 홈스타시스 조정
    # ------------------------------------------------------------------

    def homeostatic_adjust(self) -> dict[str, Any]:
        """교차 홈스타시스 가소성을 적용한다.

        흥분성과 억성 시냅스 가중치를 동시 조정하여 뉴런 활동이
        목표치(setpoint)에 수렴하도록 한다.

        Returns:
            dict: 조정 결과
        """
        with self._lock:
            adjusted = 0
            now = time.time()

            for _syn_id, weight in self._weights.items():
                post_act = self._neuron_activity.get(weight.post_neuron, 0.0)

                # 뉴런 유형에 따른 목표치 설정
                if weight.weight_type == "excitatory":
                    setpoint = self.exc_setpoint
                else:
                    setpoint = self.inh_setpoint

                # 활동 오차: 목표치 - 현재 활동
                error = setpoint - post_act

                # 홈스타시스 조정: Δw = η_homeo * error * 선회 활동
                pre_act = self._neuron_activity.get(weight.pre_neuron, 0.0)
                delta = self.homeostasis_rate * error * pre_act

                new_weight = max(
                    -self.weight_bound,
                    min(self.weight_bound, weight.weight + delta),
                )

                if abs(new_weight - weight.weight) > 1e-6:
                    weight.weight = new_weight
                    weight.last_updated = now
                    adjusted += 1

            self._homeostasis_updates += adjusted
            self._last_update_time = now

            # E/I 비율 계산 및 추적 (교차 홈스타시스)
            exc_acts = [
                a for nid, a in self._neuron_activity.items()
                if "exc" in nid.lower()
            ]
            inh_acts = [
                a for nid, a in self._neuron_activity.items()
                if "inh" in nid.lower()
            ]
            exc_total = sum(exc_acts)
            inh_total = sum(inh_acts)
            ei_total = exc_total + inh_total
            ei_ratio = exc_total / ei_total if ei_total > 0 else 0.5
            self._ei_ratio_history.append(ei_ratio)
            if len(self._ei_ratio_history) > self.activity_history_window:
                self._ei_ratio_history = self._ei_ratio_history[
                    -self.activity_history_window:
                ]

            # 적응형 setpoint 조정: E/I 비율이 목표에서 벗어나면 setpoint 보정
            if self.setpoint_adapt_rate > 0:
                ei_error = self.ei_ratio_target - ei_ratio
                if abs(ei_error) > 0.05:
                    # E/I 비율 불균형 시 setpoint를 서서히 보정
                    self.exc_setpoint = max(
                        0.1,
                        self.exc_setpoint + self.setpoint_adapt_rate * ei_error,
                    )
                    self.inh_setpoint = max(
                        0.1,
                        self.inh_setpoint - self.setpoint_adapt_rate * ei_error,
                    )
                    self._setpoint_adaptations += 1

            self._mark_dirty()

            return {
                "adjusted_synapses": adjusted,
                "total_synapses": len(self._weights),
                "ei_ratio": round(ei_ratio, 4),
                "ei_ratio_target": self.ei_ratio_target,
                "exc_setpoint": round(self.exc_setpoint, 4),
                "inh_setpoint": round(self.inh_setpoint, 4),
                "setpoint_adaptations": self._setpoint_adaptations,
                "timestamp": now,
            }

    def get_network_stability(self) -> dict[str, Any]:
        """네트워크 안정성 상태를 반환한다.

        흥분-억제 균형이 얼마나 잘 유지되는지 평가한다.
        """
        with self._lock:
            exc_weights = [
                w.weight for w in self._weights.values()
                if w.weight_type == "excitatory"
            ]
            inh_weights = [
                w.weight for w in self._weights.values()
                if w.weight_type == "inhibitory"
            ]

            exc_avg = sum(exc_weights) / len(exc_weights) if exc_weights else 0.0
            inh_avg = sum(inh_weights) / len(inh_weights) if inh_weights else 0.0

            # 활동 오차 계산
            exc_activities = [
                a for nid, a in self._neuron_activity.items()
                if "exc" in nid.lower()
            ]
            inh_activities = [
                a for nid, a in self._neuron_activity.items()
                if "inh" in nid.lower()
            ]

            exc_act_avg = sum(exc_activities) / len(exc_activities) if exc_activities else 0.0
            inh_act_avg = sum(inh_activities) / len(inh_activities) if inh_activities else 0.0

            exc_error = abs(self.exc_setpoint - exc_act_avg)
            inh_error = abs(self.inh_setpoint - inh_act_avg)

            # 안정성 점수: 오차가 작을수록 높음
            stability = max(0.0, 1.0 - (exc_error + inh_error) / 20.0)

            return {
                "stability_score": round(stability, 4),
                "exc_weight_avg": round(exc_avg, 4),
                "inh_weight_avg": round(inh_avg, 4),
                "exc_activity_avg": round(exc_act_avg, 4),
                "inh_activity_avg": round(inh_act_avg, 4),
                "exc_setpoint": self.exc_setpoint,
                "inh_setpoint": self.inh_setpoint,
                "exc_error": round(exc_error, 4),
                "inh_error": round(inh_error, 4),
                "is_stable": stability > 0.8,
            }

    # ------------------------------------------------------------------
    # 공개 API: 통계
    # ------------------------------------------------------------------

    def get_stats(self) -> dict[str, Any]:
        """가소성기 통계를 반환한다."""
        with self._lock:
            ei_ratio_avg = (
                sum(self._ei_ratio_history) / len(self._ei_ratio_history)
                if self._ei_ratio_history
                else 0.5
            )
            return {
                "total_synapses": len(self._weights),
                "excitatory_synapses": sum(
                    1 for w in self._weights.values() if w.weight_type == "excitatory"
                ),
                "inhibitory_synapses": sum(
                    1 for w in self._weights.values() if w.weight_type == "inhibitory"
                ),
                "hebbian_updates": self._hebbian_updates,
                "homeostasis_updates": self._homeostasis_updates,
                "setpoint_adaptations": self._setpoint_adaptations,
                "learning_rate": self.learning_rate,
                "homeostasis_rate": self.homeostasis_rate,
                "setpoint_adapt_rate": self.setpoint_adapt_rate,
                "exc_setpoint": self.exc_setpoint,
                "inh_setpoint": self.inh_setpoint,
                "ei_ratio_target": self.ei_ratio_target,
                "ei_ratio_avg": round(ei_ratio_avg, 4),
                "last_update": round(self._last_update_time, 2),
            }

    def clear(self) -> None:
        """모든 가중치와 활동을 삭제한다."""
        with self._lock:
            self._weights = {}
            self._neuron_activity = {}
            self._neuron_activity_history = {}
            self._ei_ratio_history = []
            self._hebbian_updates = 0
            self._homeostasis_updates = 0
            self._setpoint_adaptations = 0
            self._mark_dirty()


# ---------------------------------------------------------------------------
# 편의 함수: 가소성기 생성
# ---------------------------------------------------------------------------


def create_homeostatic_plasticity(
    state_dir: Path | str,
    exc_setpoint: float = DEFAULT_EXC_SETPOINT,
    inh_setpoint: float = DEFAULT_INH_SETPOINT,
    learning_rate: float = DEFAULT_LEARNING_RATE,
    homeostasis_rate: float = DEFAULT_HOMEOSTASIS_RATE,
    weight_bound: float = DEFAULT_WEIGHT_BOUND,
    setpoint_adapt_rate: float = DEFAULT_SETPOINT_ADAPT_RATE,
    ei_ratio_target: float = DEFAULT_EI_RATIO_TARGET,
    activity_history_window: int = DEFAULT_ACTIVITY_HISTORY_WINDOW,
) -> HomeostaticPlasticity:
    """교차 홈스타시스 가소성기를 생성한다.

    Args:
        state_dir: 상태 파일 디렉토리
        exc_setpoint: 흥분성 활동 목표치
        inh_setpoint: 억제성 활동 목표치
        learning_rate: Hebbian 학습률
        homeostasis_rate: 홈스타시스 조정 학습률
        weight_bound: 가중치 절댓값 상한
        setpoint_adapt_rate: setpoint 자동 조정 학습률
        ei_ratio_target: 목표 흥분-억제 비율
        activity_history_window: 활동 이력 윈도우 크기

    Returns:
        HomeostaticPlasticity: 생성된 가소성기
    """
    return HomeostaticPlasticity(
        state_dir=state_dir,
        exc_setpoint=exc_setpoint,
        inh_setpoint=inh_setpoint,
        learning_rate=learning_rate,
        homeostasis_rate=homeostasis_rate,
        weight_bound=weight_bound,
        setpoint_adapt_rate=setpoint_adapt_rate,
        ei_ratio_target=ei_ratio_target,
        activity_history_window=activity_history_window,
    )
