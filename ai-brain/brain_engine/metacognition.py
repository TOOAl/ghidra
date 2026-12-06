"""
메타인지 및 자기 수정 모듈 (Metacognition)

자신의 추론 및 예측 결과를 모니터링하고 평가하며,
필요에 따라 스스로 수정하는 메타인지 엔진이다.
외부 라이브러리 없이 순수 Python 표준 라이브러리만 사용한다.

주요 기능:
  - 추론/예측 결과에 대한 자기 평가 (신뢰도, 정확도 추정)
  - 성능 모니터링 및 정확도 측정 (슬라이딩 윈도우)
  - 오류/저신뢰도 결과 탐지
  - 자기 수정 제안 및 적용
  - 성능에 따른 적응형 신뢰도 임계값 조정
  - 성찰/반성 기록 및 요약
  - 스레드 안전성 (RLock 사용)

순수 Python 구현, 외부 의존 없음.
"""

from __future__ import annotations

import threading
import time
from dataclasses import dataclass, field
from typing import Optional


@dataclass
class MetacognitiveAssessment:
    """메타인지 평가 결과."""

    target: str  # 평가 대상 (추론 결과, 예측값 등)
    confidence: float  # 입력된 신뢰도 (0.0 ~ 1.0)
    accuracy_estimate: float  # 예상 정확도 (0.0 ~ 1.0)
    is_reliable: bool  # 신뢰할 만한 결과인지
    issues: list[str]  # 탐지된 문제점
    suggestions: list[str]  # 개선 제안

    def to_dict(self) -> dict:
        return {
            "target": self.target,
            "confidence": self.confidence,
            "accuracy_estimate": self.accuracy_estimate,
            "is_reliable": self.is_reliable,
            "issues": self.issues,
            "suggestions": self.suggestions,
        }

    @staticmethod
    def from_dict(d: dict) -> "MetacognitiveAssessment":
        return MetacognitiveAssessment(
            target=d["target"],
            confidence=d.get("confidence", 0.0),
            accuracy_estimate=d.get("accuracy_estimate", 0.0),
            is_reliable=d.get("is_reliable", False),
            issues=d.get("issues", []),
            suggestions=d.get("suggestions", []),
        )


@dataclass
class PerformanceRecord:
    """개별 성능 기록."""

    prediction: str
    actual: Optional[str]
    confidence: float
    correct: Optional[bool]  # 실제와 일치 여부 (actual이 None이면 None)
    timestamp: float
    context: Optional[str] = None

    def to_dict(self) -> dict:
        return {
            "prediction": self.prediction,
            "actual": self.actual,
            "confidence": self.confidence,
            "correct": self.correct,
            "timestamp": self.timestamp,
            "context": self.context,
        }

    @staticmethod
    def from_dict(d: dict) -> "PerformanceRecord":
        return PerformanceRecord(
            prediction=d["prediction"],
            actual=d.get("actual"),
            confidence=d.get("confidence", 0.0),
            correct=d.get("correct"),
            timestamp=d.get("timestamp", 0.0),
            context=d.get("context"),
        )


@dataclass
class CorrectionRecord:
    """자기 수정 기록."""

    original: str
    corrected: str
    reason: str
    timestamp: float

    def to_dict(self) -> dict:
        return {
            "original": self.original,
            "corrected": self.corrected,
            "reason": self.reason,
            "timestamp": self.timestamp,
        }

    @staticmethod
    def from_dict(d: dict) -> "CorrectionRecord":
        return CorrectionRecord(
            original=d["original"],
            corrected=d["corrected"],
            reason=d.get("reason", ""),
            timestamp=d.get("timestamp", 0.0),
        )


@dataclass
class MetacognitionMetrics:
    """메타인지 종합 메트릭."""

    total_assessments: int = 0
    total_predictions: int = 0
    correct_predictions: int = 0
    average_confidence: float = 0.0
    recent_accuracy: float = 0.0
    confidence_threshold: float = 0.6
    correction_count: int = 0
    unreliable_count: int = 0

    def to_dict(self) -> dict:
        return {
            "total_assessments": self.total_assessments,
            "total_predictions": self.total_predictions,
            "correct_predictions": self.correct_predictions,
            "average_confidence": self.average_confidence,
            "recent_accuracy": self.recent_accuracy,
            "confidence_threshold": self.confidence_threshold,
            "correction_count": self.correction_count,
            "unreliable_count": self.unreliable_count,
        }

    @staticmethod
    def from_dict(d: dict) -> "MetacognitionMetrics":
        return MetacognitionMetrics(
            total_assessments=d.get("total_assessments", 0),
            total_predictions=d.get("total_predictions", 0),
            correct_predictions=d.get("correct_predictions", 0),
            average_confidence=d.get("average_confidence", 0.0),
            recent_accuracy=d.get("recent_accuracy", 0.0),
            confidence_threshold=d.get("confidence_threshold", 0.6),
            correction_count=d.get("correction_count", 0),
            unreliable_count=d.get("unreliable_count", 0),
        )


class MetacognitionEngine:
    """
    메타인지 및 자기 수정 엔진.

    자신의 인지 과정을 모니터링하고, 정확도를 추적하며,
    저신뢰도 결과를 탐지해 자기 수정 제안을 생성한다.
    스레드 안전성을 위해 RLock을 사용한다.
    """

    def __init__(
        self,
        config_loader: Optional[object] = None,
        confidence_threshold: float = 0.6,
        accuracy_window: int = 100,
    ) -> None:
        """
        MetacognitionEngine 초기화.

        Args:
            config_loader: 설정 로더 인스턴스 (선택)
            confidence_threshold: 기본 신뢰도 임계값 (0.0 ~ 1.0)
            accuracy_window: 정확도 측정용 슬라이딩 윈도우 크기
        """
        self.config_loader = config_loader
        self.confidence_threshold = max(0.0, min(1.0, confidence_threshold))
        self.accuracy_window = max(1, accuracy_window)
        self._lock = threading.RLock()

        # 설정 로더에서 값 읽기 (설정 파일이 있는 경우)
        if config_loader is not None:
            try:
                self.confidence_threshold = config_loader.get_float(
                    "metacognition", "confidence_threshold", self.confidence_threshold
                )
                self.accuracy_window = config_loader.get_int(
                    "metacognition", "accuracy_window", self.accuracy_window
                )
            except Exception:
                pass

        # 평가 및 성능 기록 저장소
        self._assessments: list[MetacognitiveAssessment] = []
        self._performance_records: list[PerformanceRecord] = []
        self._corrections: list[CorrectionRecord] = []

    # ------------------------------------------------------------------
    # 자기 평가
    # ------------------------------------------------------------------

    def assess(
        self,
        target: str,
        confidence: float,
        evidence: Optional[list[str]] = None,
        context: Optional[str] = None,
    ) -> MetacognitiveAssessment:
        """
        대상 결과에 대해 메타인지 평가를 수행한다.

        Args:
            target: 평가 대상 텍스트
            confidence: 시스템이 산출한 신뢰도 (0.0 ~ 1.0)
            evidence: 근거 증거 목록 (선택)
            context: 평가 맥락 (선택)

        Returns:
            MetacognitiveAssessment: 평가 결과
        """
        with self._lock:
            confidence = max(0.0, min(1.0, confidence))
            evidence = evidence or []
            issues: list[str] = []
            suggestions: list[str] = []

            # 1. 신뢰도 기반 판정
            if confidence < self.confidence_threshold:
                issues.append(
                    f"신뢰도가 임계값 이하입니다 ({confidence:.2f} < "
                    f"{self.confidence_threshold:.2f})"
                )
                suggestions.append(
                    "추가 근거 수집 또는 재추론을 권장합니다."
                )

            # 2. 증거 일관성 확인 (간단한 휴리스틱)
            if evidence:
                consistent = self._check_evidence_consistency(target, evidence)
                if not consistent:
                    issues.append("제시된 증거와 대상 결과 간 일관성이 낮습니다.")
                    suggestions.append("근거 증거를 재검토하거나 보강하십시오.")
            elif confidence >= self.confidence_threshold:
                suggestions.append(
                    "근거 증거가 없습니다. 가능하다면 증거를 첨부하십시오."
                )

            # 3. 빈약한 대상 확인
            if not target or len(target.strip()) < 2:
                issues.append("평가 대상이 너무 짧거나 비어 있습니다.")
                suggestions.append("충분한 내용의 대상을 제공하십시오.")

            # 정확도 추정: 신뢰도와 증거 일관성을 반영
            accuracy_estimate = confidence
            if evidence and not self._check_evidence_consistency(target, evidence):
                accuracy_estimate *= 0.7
            if not evidence:
                accuracy_estimate *= 0.9
            accuracy_estimate = max(0.0, min(1.0, accuracy_estimate))

            is_reliable = (
                len(issues) == 0 and accuracy_estimate >= self.confidence_threshold
            )

            assessment = MetacognitiveAssessment(
                target=target,
                confidence=confidence,
                accuracy_estimate=round(accuracy_estimate, 3),
                is_reliable=is_reliable,
                issues=issues,
                suggestions=suggestions,
            )
            self._assessments.append(assessment)
            return assessment

    @staticmethod
    def _check_evidence_consistency(target: str, evidence: list[str]) -> bool:
        """대상과 증거 간의 간단한 일관성을 확인한다."""
        target_words = set(w for w in target.lower().split() if len(w) >= 2)
        if not target_words:
            return True
        matched = 0
        for ev in evidence:
            ev_words = set(w for w in ev.lower().split() if len(w) >= 2)
            if target_words & ev_words:
                matched += 1
        return matched >= max(1, len(evidence) * 0.5)

    # ------------------------------------------------------------------
    # 성능 모니터링
    # ------------------------------------------------------------------

    def record_prediction(
        self,
        prediction: str,
        actual: Optional[str] = None,
        confidence: float = 0.0,
        context: Optional[str] = None,
    ) -> PerformanceRecord:
        """
        예측 결과와 실제 결과를 기록한다.

        Args:
            prediction: 시스템이 내린 예측/추론 결과
            actual: 실제 정답 또는 관측값 (선택, 없으면 미정)
            confidence: 예측 시 신뢰도 (0.0 ~ 1.0)
            context: 예측 맥락 (선택)

        Returns:
            PerformanceRecord: 기록된 성능 항목
        """
        with self._lock:
            confidence = max(0.0, min(1.0, confidence))
            correct: Optional[bool] = None
            if actual is not None:
                correct = self._judge_correct(prediction, actual)

            record = PerformanceRecord(
                prediction=prediction,
                actual=actual,
                confidence=confidence,
                correct=correct,
                timestamp=time.time(),
                context=context,
            )
            self._performance_records.append(record)
            # 윈도우 크기 초과 시 오래된 기록 제거
            if len(self._performance_records) > self.accuracy_window * 10:
                self._performance_records = self._performance_records[
                    -self.accuracy_window * 10 :
                ]
            return record

    @staticmethod
    def _judge_correct(prediction: str, actual: str) -> bool:
        """예측과 실제가 일치하는지 간단히 판단한다."""
        p = prediction.strip().lower()
        a = actual.strip().lower()
        if not p or not a:
            return False
        if p == a:
            return True
        # 부분 포함 관계도 일치로 간주 (추상화 수준 차이 허용)
        return p in a or a in p

    def evaluate_accuracy(self) -> float:
        """
        최근 윈도우 내 예측 정확도를 반환한다.

        Returns:
            float: 정확도 (0.0 ~ 1.0). 기록이 없으면 0.0.
        """
        with self._lock:
            window = self._performance_records[-self.accuracy_window :]
            judged = [r for r in window if r.correct is not None]
            if not judged:
                return 0.0
            return sum(1 for r in judged if r.correct) / len(judged)

    def recent_confidence_average(self) -> float:
        """최근 기록의 평균 신뢰도를 반환한다."""
        with self._lock:
            window = self._performance_records[-self.accuracy_window :]
            if not window:
                return 0.0
            return sum(r.confidence for r in window) / len(window)

    # ------------------------------------------------------------------
    # 오류 탐지 및 필요 수정 판정
    # ------------------------------------------------------------------

    def needs_revision(
        self, confidence: float, target: Optional[str] = None
    ) -> bool:
        """
        결과가 수정이 필요한지 판단한다.

        Args:
            confidence: 결과 신뢰도
            target: 평가 대상 텍스트 (선택, 제공 시 추가 평가 수행)

        Returns:
            bool: 수정이 필요하면 True
        """
        confidence = max(0.0, min(1.0, confidence))
        if confidence < self.confidence_threshold:
            return True
        if target is not None:
            assessment = self.assess(target, confidence)
            return not assessment.is_reliable
        return False

    def detect_errors(
        self, results: list[tuple[str, float]]
    ) -> list[dict]:
        """
        결과 리스트에서 저신뢰도/오류 가능성 항목을 탐지한다.

        Args:
            results: (결과 텍스트, 신뢰도) 튜플 리스트

        Returns:
            list[dict]: 탐지된 오류 항목 목록
        """
        with self._lock:
            errors: list[dict] = []
            for text, confidence in results:
                confidence = max(0.0, min(1.0, confidence))
                if confidence < self.confidence_threshold or not text.strip():
                    errors.append(
                        {
                            "text": text,
                            "confidence": confidence,
                            "reason": "저신뢰도 또는 빈 결과",
                            "severity": "high"
                            if confidence < self.confidence_threshold / 2
                            else "medium",
                        }
                    )
            return errors

    # ------------------------------------------------------------------
    # 자기 수정
    # ------------------------------------------------------------------

    def self_correct(
        self,
        output: str,
        issues: Optional[list[str]] = None,
        hint: Optional[str] = None,
    ) -> str:
        """
        출력 결과에 대해 자기 수정을 시도한다.

        Args:
            output: 수정할 출력 텍스트
            issues: 알려진 문제점 목록 (선택)
            hint: 수정 힌트 (선택)

        Returns:
            str: 수정된 출력 텍스트 (수정이 불필요하면 원본 반환)
        """
        with self._lock:
            if not output or not output.strip():
                return output

            issues = issues or []
            corrected = output.strip()

            # 빈 출력 보정
            if len(corrected) < 2:
                corrected = hint or "(내용 없음 - 재생성 필요)"
                self._log_correction(output, corrected, "빈 출력 보정")
                return corrected

            # 불확실성 표현 완화 (과도한 추측 표현 순화)
            hedge_markers = ["아마도", "아마", "maybe", "perhaps", "추정되면"]
            for marker in hedge_markers:
                if marker in corrected.lower():
                    corrected = corrected.replace(marker, "").strip()
                    suggestions_note = "과도한 불확실성 표현 제거"
                    if suggestions_note not in issues:
                        issues.append(suggestions_note)

            # 힌트가 있으면 반영
            if hint and hint not in corrected:
                corrected = f"{corrected} ({hint})"

            if corrected != output.strip():
                self._log_correction(output, corrected, "; ".join(issues) or "일반 정제")
            return corrected

    def _log_correction(
        self, original: str, corrected: str, reason: str
    ) -> None:
        """수정 기록을 저장한다."""
        self._corrections.append(
            CorrectionRecord(
                original=original,
                corrected=corrected,
                reason=reason,
                timestamp=time.time(),
            )
        )

    # ------------------------------------------------------------------
    # 적응형 임계값 조정
    # ------------------------------------------------------------------

    def adjust_threshold(self, target_accuracy: float = 0.8) -> float:
        """
        최근 성능에 따라 신뢰도 임계값을 적응형으로 조정한다.

        정확도가 목표치보다 낮으면 임계값을 올려 보수적으로 동작하고,
        높으면 임계값을 낮춰 유연하게 동작한다.

        Args:
            target_accuracy: 목표 정확도 (0.0 ~ 1.0)

        Returns:
            float: 조정된 새 임계값
        """
        with self._lock:
            window = self._performance_records[-self.accuracy_window :]
            judged = [r for r in window if r.correct is not None]
            if not judged:
                # 판정 가능한 기록이 없으면 임계값 유지
                return self.confidence_threshold
            accuracy = sum(1 for r in judged if r.correct) / len(judged)

            if accuracy < target_accuracy:
                self.confidence_threshold = min(0.95, self.confidence_threshold + 0.05)
            elif accuracy > target_accuracy + 0.1:
                self.confidence_threshold = max(0.3, self.confidence_threshold - 0.05)

            self.confidence_threshold = round(
                self.confidence_threshold, 2
            )
            return self.confidence_threshold

    # ------------------------------------------------------------------
    # 성찰 및 메트릭
    # ------------------------------------------------------------------

    def reflect(self) -> str:
        """
        지금까지의 평가/성능 기록에 대한 성찰 요약을 생성한다.

        Returns:
            str: 성찰 요약 문자열
        """
        with self._lock:
            n_assess = len(self._assessments)
            n_records = len(self._performance_records)
            judged = [r for r in self._performance_records if r.correct is not None]
            n_correct = sum(1 for r in judged if r.correct)
            accuracy = n_correct / len(judged) if judged else 0.0
            unreliable = sum(
                1 for a in self._assessments if not a.is_reliable
            )

            parts: list[str] = []
            parts.append(f"총 평가 횟수: {n_assess}회")
            parts.append(f"신뢰할 수 없는 평가: {unreliable}회")
            if n_records:
                parts.append(f"예측 기록: {n_records}건 (판정 가능 {len(judged)}건)")
                parts.append(f"최근 정확도: {accuracy:.2f}")
            parts.append(f"현재 신뢰도 임계값: {self.confidence_threshold:.2f}")
            parts.append(f"자기 수정 횟수: {len(self._corrections)}회")

            if unreliable > n_assess * 0.5 if n_assess else False:
                parts.append("진단: 전반적으로 신뢰도가 낮아 재검토가 필요합니다.")
            elif accuracy < 0.6 and judged:
                parts.append("진단: 예측 정확도가 낮아 보수적 임계값 상향을 권장합니다.")
            else:
                parts.append("진단: 전반적으로 양호한 상태입니다.")

            return " | ".join(parts)

    def get_metrics(self) -> MetacognitionMetrics:
        """현재 메타인지 메트릭을 반환한다."""
        with self._lock:
            judged = [
                r for r in self._performance_records if r.correct is not None
            ]
            n_correct = sum(1 for r in judged if r.correct)
            avg_conf = (
                sum(r.confidence for r in self._performance_records)
                / len(self._performance_records)
                if self._performance_records
                else 0.0
            )
            unreliable = sum(1 for a in self._assessments if not a.is_reliable)

            return MetacognitionMetrics(
                total_assessments=len(self._assessments),
                total_predictions=len(self._performance_records),
                correct_predictions=n_correct,
                average_confidence=round(avg_conf, 3),
                recent_accuracy=round(self.evaluate_accuracy(), 3),
                confidence_threshold=self.confidence_threshold,
                correction_count=len(self._corrections),
                unreliable_count=unreliable,
            )

    def get_assessments(self) -> list[MetacognitiveAssessment]:
        """모든 평가 기록을 반환한다."""
        with self._lock:
            return list(self._assessments)

    def get_corrections(self) -> list[CorrectionRecord]:
        """모든 수정 기록을 반환한다."""
        with self._lock:
            return list(self._corrections)

    def reset(self) -> None:
        """모든 기록을 초기화한다."""
        with self._lock:
            self._assessments.clear()
            self._performance_records.clear()
            self._corrections.clear()
            self.confidence_threshold = max(0.0, min(1.0, self.confidence_threshold))

    # ------------------------------------------------------------------
    # 상태 직렬화 (모듈 간 연동 및 영속성 지원)
    # ------------------------------------------------------------------

    def to_dict(self) -> dict:
        """엔진 상태를 직렬화 가능한 딕셔너리로 변환한다."""
        with self._lock:
            return {
                "confidence_threshold": self.confidence_threshold,
                "accuracy_window": self.accuracy_window,
                "assessments": [a.to_dict() for a in self._assessments],
                "performance_records": [r.to_dict() for r in self._performance_records],
                "corrections": [c.to_dict() for c in self._corrections],
            }

    @classmethod
    def from_dict(cls, data: dict) -> "MetacognitionEngine":
        """딕셔너리에서 엔진 상태를 복원한다."""
        instance = cls(
            confidence_threshold=data.get("confidence_threshold", 0.6),
            accuracy_window=data.get("accuracy_window", 100),
        )
        for a in data.get("assessments", []):
            instance._assessments.append(MetacognitiveAssessment.from_dict(a))
        for r in data.get("performance_records", []):
            instance._performance_records.append(PerformanceRecord.from_dict(r))
        for c in data.get("corrections", []):
            instance._corrections.append(CorrectionRecord.from_dict(c))
        return instance

    def get_state(self) -> dict:
        """외부 저장소 연동을 위한 상태 스냅샷을 반환한다."""
        return self.to_dict()

    def set_state(self, state: dict) -> None:
        """외부 저장소에서 복원된 상태를 적용한다."""
        restored = MetacognitionEngine.from_dict(state)
        with self._lock:
            self._assessments = restored._assessments
            self._performance_records = restored._performance_records
            self._corrections = restored._corrections
            self.confidence_threshold = restored.confidence_threshold
            self.accuracy_window = restored.accuracy_window
