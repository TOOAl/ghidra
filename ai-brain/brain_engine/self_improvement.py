"""
자기 개선 루프 모듈 (Self-Improvement)

성능 추세를 분석하고, 개선 제안을 생성하여 적용하며,
적용 결과를 추적하는 자기 개선 엔진이다.
외부 라이브러리 없이 순수 Python 표준 라이브러리만 사용한다.

주요 기능:
  - 성능 스냅샷 기록 및 시계열 추적
  - 지표 추세 분석 (향상/하락/정체)
  - 개선 제안 생성 (임계값, 전략, 가중치 등)
  - 제안 적용 및 결과 추적 (적용/미적용/롤백)
  - 개선 사이클 실행 및 요약
  - 스레드 안전성 (RLock 사용)

순수 Python 구현, 외부 의존 없음.
"""

from __future__ import annotations

import threading
import time
from dataclasses import dataclass, field
from typing import Optional


@dataclass
class PerformanceSnapshot:
    """성능 스냅샷."""

    timestamp: float
    metric_name: str
    value: float
    context: Optional[str] = None

    def to_dict(self) -> dict:
        return {
            "timestamp": self.timestamp,
            "metric_name": self.metric_name,
            "value": self.value,
            "context": self.context,
        }

    @staticmethod
    def from_dict(d: dict) -> "PerformanceSnapshot":
        return PerformanceSnapshot(
            timestamp=d["timestamp"],
            metric_name=d["metric_name"],
            value=d["value"],
            context=d.get("context"),
        )


@dataclass
class ImprovementProposal:
    """개선 제안."""

    proposal_id: str
    area: str  # 예: "confidence_threshold", "accuracy_window", "strategy"
    description: str
    before_value: object
    after_value: object
    expected_impact: float  # 0.0 ~ 1.0
    applied: bool = False
    applied_at: Optional[float] = None
    result: Optional[str] = None  # "success", "failure", "neutral"

    def to_dict(self) -> dict:
        return {
            "proposal_id": self.proposal_id,
            "area": self.area,
            "description": self.description,
            "before_value": self.before_value,
            "after_value": self.after_value,
            "expected_impact": self.expected_impact,
            "applied": self.applied,
            "applied_at": self.applied_at,
            "result": self.result,
        }

    @staticmethod
    def from_dict(d: dict) -> "ImprovementProposal":
        return ImprovementProposal(
            proposal_id=d["proposal_id"],
            area=d["area"],
            description=d["description"],
            before_value=d.get("before_value"),
            after_value=d.get("after_value"),
            expected_impact=d.get("expected_impact", 0.0),
            applied=d.get("applied", False),
            applied_at=d.get("applied_at"),
            result=d.get("result"),
        )


@dataclass
class ImprovementCycle:
    """개선 사이클 실행 결과."""

    cycle_id: str
    timestamp: float
    proposals: list[ImprovementProposal] = field(default_factory=list)
    applied_count: int = 0
    summary: str = ""

    def to_dict(self) -> dict:
        return {
            "cycle_id": self.cycle_id,
            "timestamp": self.timestamp,
            "proposals": [p.to_dict() for p in self.proposals],
            "applied_count": self.applied_count,
            "summary": self.summary,
        }

    @staticmethod
    def from_dict(d: dict) -> "ImprovementCycle":
        return ImprovementCycle(
            cycle_id=d["cycle_id"],
            timestamp=d["timestamp"],
            proposals=[ImprovementProposal.from_dict(p) for p in d.get("proposals", [])],
            applied_count=d.get("applied_count", 0),
            summary=d.get("summary", ""),
        )


class SelfImprovementEngine:
    """
    자기 개선 엔진.

    기록된 성능 지표의 추세를 분석해 개선 제안을 만들고,
    제안을 적용한 뒤 결과를 추적한다. 스레드 안전성을 위해
    RLock을 사용한다.
    """

    def __init__(
        self,
        config_loader: Optional[object] = None,
        trend_window: int = 10,
        min_samples_for_trend: int = 3,
    ) -> None:
        """
        SelfImprovementEngine 초기화.

        Args:
            config_loader: 설정 로더 인스턴스 (선택)
            trend_window: 추세 분석용 최근 샘플 수
            min_samples_for_trend: 추세 분석 최소 샘플 수
        """
        self.config_loader = config_loader
        self.trend_window = max(1, trend_window)
        self.min_samples_for_trend = max(1, min_samples_for_trend)
        self._lock = threading.RLock()

        if config_loader is not None:
            try:
                self.trend_window = config_loader.get_int(
                    "self_improvement", "trend_window", self.trend_window
                )
                self.min_samples_for_trend = config_loader.get_int(
                    "self_improvement", "min_samples_for_trend",
                    self.min_samples_for_trend,
                )
            except Exception:
                pass

        self._snapshots: dict[str, list[PerformanceSnapshot]] = {}
        self._proposals: list[ImprovementProposal] = []
        self._cycles: list[ImprovementCycle] = []
        self._proposal_counter = 0
        self._cycle_counter = 0

    # ------------------------------------------------------------------
    # 성능 기록
    # ------------------------------------------------------------------

    def record_performance(
        self,
        metric_name: str,
        value: float,
        context: Optional[str] = None,
    ) -> PerformanceSnapshot:
        """
        성능 스냅샷을 기록한다.

        Args:
            metric_name: 지표 이름 (예: "accuracy", "confidence")
            value: 측정 값
            context: 측정 맥락 (선택)

        Returns:
            PerformanceSnapshot: 기록된 스냅샷
        """
        with self._lock:
            snapshot = PerformanceSnapshot(
                timestamp=time.time(),
                metric_name=metric_name,
                value=float(value),
                context=context,
            )
            self._snapshots.setdefault(metric_name, []).append(snapshot)
            return snapshot

    def get_recent_performance(
        self, metric_name: str, window: Optional[int] = None
    ) -> list[PerformanceSnapshot]:
        """최근 스냅샷 목록을 반환한다."""
        with self._lock:
            snapshots = self._snapshots.get(metric_name, [])
            if window is None:
                window = self.trend_window
            return list(snapshots[-window:])

    # ------------------------------------------------------------------
    # 추세 분석
    # ------------------------------------------------------------------

    def analyze_trend(
        self, metric_name: str, window: Optional[int] = None
    ) -> str:
        """
        지표의 추세를 분석한다.

        Returns:
            str: "improving" | "declining" | "stable" | "insufficient_data"
        """
        with self._lock:
            snapshots = self.get_recent_performance(metric_name, window)
            if len(snapshots) < self.min_samples_for_trend:
                return "insufficient_data"

            values = [s.value for s in snapshots]
            n = len(values)
            mid = n // 2
            first_half = sum(values[:mid]) / max(1, mid)
            second_half = sum(values[mid:]) / max(1, n - mid)

            diff = second_half - first_half
            if abs(diff) < 1e-9:
                return "stable"
            if diff > 0:
                return "improving"
            return "declining"

    def slope(self, metric_name: str, window: Optional[int] = None) -> float:
        """
        단순 추세 기울기를 반환한다 (최근 값 - 가장 오래된 값).
        """
        with self._lock:
            snapshots = self.get_recent_performance(metric_name, window)
            if len(snapshots) < 2:
                return 0.0
            return snapshots[-1].value - snapshots[0].value

    # ------------------------------------------------------------------
    # 개선 제안 생성
    # ------------------------------------------------------------------

    def propose_improvements(
        self, metrics: Optional[dict[str, float]] = None
    ) -> list[ImprovementProposal]:
        """
        현재 지표를 바탕으로 개선 제안을 생성한다.

        Args:
            metrics: 외부 지표 딕셔너리 (선택). 누락된 지표는
                     최근 성능 기록에서 유도한다.

        Returns:
            list[ImprovementProposal]: 제안 목록
        """
        with self._lock:
            proposals: list[ImprovementProposal] = []
            metrics = metrics or {}

            # 정확도 기반 제안
            accuracy = metrics.get("accuracy")
            if accuracy is None:
                recent = self.get_recent_performance("accuracy")
                accuracy = recent[-1].value if recent else None
            if accuracy is not None:
                if accuracy < 0.6:
                    proposals.append(self._create_proposal(
                        area="accuracy_strategy",
                        description=(
                            "정확도가 낮습니다(%.2f). 더 많은 근거 수집 및 "
                            "보수적 임계값 상향을 권장합니다."
                        ) % accuracy,
                        before_value=accuracy,
                        after_value=min(1.0, accuracy + 0.1),
                        expected_impact=0.3,
                    ))
                elif accuracy > 0.9:
                    proposals.append(self._create_proposal(
                        area="accuracy_strategy",
                        description=(
                            "정확도가 높습니다(%.2f). 탐색적 전략 완화로 "
                            "처리 속도를 높일 수 있습니다."
                        ) % accuracy,
                        before_value=accuracy,
                        after_value=accuracy,
                        expected_impact=0.1,
                    ))

            # 신뢰도 기반 제안
            confidence = metrics.get("average_confidence")
            if confidence is None:
                recent = self.get_recent_performance("average_confidence")
                confidence = recent[-1].value if recent else None
            if confidence is not None and confidence < 0.5:
                proposals.append(self._create_proposal(
                    area="confidence_calibration",
                    description=(
                        "평균 신뢰도가 낮습니다(%.2f). 신뢰도 보정 및 "
                        "추론 단계 검토를 권장합니다."
                    ) % confidence,
                    before_value=confidence,
                    after_value=min(1.0, confidence + 0.15),
                    expected_impact=0.25,
                ))

            # 추세 기반 제안
            for metric_name in ("accuracy", "average_confidence"):
                trend = self.analyze_trend(metric_name)
                if trend == "declining":
                    proposals.append(self._create_proposal(
                        area=f"{metric_name}_trend",
                        description=(
                            f"{metric_name} 지표가 하락 추세입니다. "
                            f"최근 오류 패턴을 재검토하십시오."
                        ),
                        before_value=trend,
                        after_value="improving",
                        expected_impact=0.35,
                    ))

            self._proposals.extend(proposals)
            return proposals

    def _create_proposal(
        self,
        area: str,
        description: str,
        before_value: object,
        after_value: object,
        expected_impact: float,
    ) -> ImprovementProposal:
        """개선 제안 인스턴스를 생성하고 ID를 할당한다."""
        self._proposal_counter += 1
        return ImprovementProposal(
            proposal_id=f"prop_{self._proposal_counter:04d}",
            area=area,
            description=description,
            before_value=before_value,
            after_value=after_value,
            expected_impact=max(0.0, min(1.0, expected_impact)),
        )

    # ------------------------------------------------------------------
    # 제안 적용 및 롤백
    # ------------------------------------------------------------------

    def apply_proposal(self, proposal_id: str) -> bool:
        """
        제안을 적용 상태로 표시한다.

        Args:
            proposal_id: 적용할 제안 ID

        Returns:
            bool: 적용 성공 여부
        """
        with self._lock:
            for proposal in self._proposals:
                if proposal.proposal_id == proposal_id:
                    if proposal.applied:
                        return True
                    proposal.applied = True
                    proposal.applied_at = time.time()
                    proposal.result = "applied"
                    return True
            return False

    def rollback_proposal(self, proposal_id: str) -> bool:
        """
        적용된 제안을 롤백한다.

        Args:
            proposal_id: 롤백할 제안 ID

        Returns:
            bool: 롤백 성공 여부
        """
        with self._lock:
            for proposal in self._proposals:
                if proposal.proposal_id == proposal_id:
                    if not proposal.applied:
                        return False
                    proposal.applied = False
                    proposal.applied_at = None
                    proposal.result = "rolled_back"
                    return True
            return False

    def set_proposal_result(
        self, proposal_id: str, result: str
    ) -> bool:
        """
        제안 적용 결과를 기록한다 ("success" | "failure" | "neutral").

        Args:
            proposal_id: 제안 ID
            result: 결과 판정

        Returns:
            bool: 기록 성공 여부
        """
        with self._lock:
            for proposal in self._proposals:
                if proposal.proposal_id == proposal_id:
                    proposal.result = result
                    return True
            return False

    # ------------------------------------------------------------------
    # 개선 사이클 실행
    # ------------------------------------------------------------------

    def run_improvement_cycle(
        self, metrics: Optional[dict[str, float]] = None
    ) -> ImprovementCycle:
        """
        개선 사이클 하나를 실행한다.

        제안 생성 → 적용 → 결과 기록 순으로 진행한다.

        Args:
            metrics: 외부 지표 (선택)

        Returns:
            ImprovementCycle: 사이클 결과
        """
        with self._lock:
            self._cycle_counter += 1
            cycle_id = f"cycle_{self._cycle_counter:04d}"
            timestamp = time.time()

            proposals = self.propose_improvements(metrics)
            applied_count = 0
            for proposal in proposals:
                if self.apply_proposal(proposal.proposal_id):
                    applied_count += 1

            summary = (
                f"제안 {len(proposals)}건 생성, {applied_count}건 적용 "
                f"(사이클 {cycle_id})"
            )
            cycle = ImprovementCycle(
                cycle_id=cycle_id,
                timestamp=timestamp,
                proposals=list(proposals),
                applied_count=applied_count,
                summary=summary,
            )
            self._cycles.append(cycle)
            return cycle

    # ------------------------------------------------------------------
    # 조회 및 초기화
    # ------------------------------------------------------------------

    def get_proposals(self) -> list[ImprovementProposal]:
        """모든 개선 제안을 반환한다."""
        with self._lock:
            return list(self._proposals)

    def get_cycles(self) -> list[ImprovementCycle]:
        """모든 개선 사이클을 반환한다."""
        with self._lock:
            return list(self._cycles)

    def get_applied_proposals(self) -> list[ImprovementProposal]:
        """적용된 제안만 반환한다."""
        with self._lock:
            return [p for p in self._proposals if p.applied]

    def reset(self) -> None:
        """모든 기록을 초기화한다."""
        with self._lock:
            self._snapshots.clear()
            self._proposals.clear()
            self._cycles.clear()
            self._proposal_counter = 0
            self._cycle_counter = 0

    # ------------------------------------------------------------------
    # 상태 직렬화 (모듈 간 연동 및 영속성 지원)
    # ------------------------------------------------------------------

    def to_dict(self) -> dict:
        """엔진 상태를 직렬화 가능한 딕셔너리로 변환한다."""
        with self._lock:
            return {
                "trend_window": self.trend_window,
                "min_samples_for_trend": self.min_samples_for_trend,
                "snapshots": {
                    name: [s.to_dict() for s in snaps]
                    for name, snaps in self._snapshots.items()
                },
                "proposals": [p.to_dict() for p in self._proposals],
                "cycles": [c.to_dict() for c in self._cycles],
                "proposal_counter": self._proposal_counter,
                "cycle_counter": self._cycle_counter,
            }

    @classmethod
    def from_dict(cls, data: dict) -> "SelfImprovementEngine":
        """딕셔너리에서 엔진 상태를 복원한다."""
        instance = cls(
            trend_window=data.get("trend_window", 10),
            min_samples_for_trend=data.get("min_samples_for_trend", 3),
        )
        for name, snaps in data.get("snapshots", {}).items():
            instance._snapshots[name] = [
                PerformanceSnapshot.from_dict(s) for s in snaps
            ]
        for p in data.get("proposals", []):
            instance._proposals.append(ImprovementProposal.from_dict(p))
        for c in data.get("cycles", []):
            instance._cycles.append(ImprovementCycle.from_dict(c))
        instance._proposal_counter = data.get("proposal_counter", 0)
        instance._cycle_counter = data.get("cycle_counter", 0)
        return instance

    def get_state(self) -> dict:
        """외부 저장소 연동을 위한 상태 스냅샷을 반환한다."""
        return self.to_dict()

    def set_state(self, state: dict) -> None:
        """외부 저장소에서 복원된 상태를 적용한다."""
        restored = SelfImprovementEngine.from_dict(state)
        with self._lock:
            self._snapshots = restored._snapshots
            self._proposals = restored._proposals
            self._cycles = restored._cycles
            self._proposal_counter = restored._proposal_counter
            self._cycle_counter = restored._cycle_counter
            self.trend_window = restored.trend_window
            self.min_samples_for_trend = restored.min_samples_for_trend
