#!/usr/bin/env python3
"""신뢰도 실증 검증 모듈 (P3-2).

추출된 관계의 신뢰도 점수와 실제 추출 품질(정확도)의 상관관계를 TREK
데이터셋을 기반으로 검증한다. 순수 Python 기반, 외부 라이브러리 미사용,
CPU 전용, KLUE 미사용.
"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

from brain_engine.long_term_dependency_tracker import (
    LongTermDependencyTracker,
    get_entity_normalizer,
)


@dataclass
class ConfidenceBucket:
    """신뢰도 구간별 집계 결과."""

    min_conf: float
    max_conf: float
    sample_count: int = 0
    correct_count: int = 0
    precision: float = 0.0


@dataclass
class ConfidenceVerificationReport:
    """신뢰도 실증 검증 보고서."""

    total_documents: int = 0
    total_gt_relations: int = 0
    total_extracted_relations: int = 0
    overall_precision: float = 0.0
    overall_recall: float = 0.0
    overall_f1: float = 0.0
    confidence_buckets: list[ConfidenceBucket] = field(default_factory=list)
    correlation_coefficient: float = 0.0  # 신뢰도 vs 정확도 피어슨 상관계수
    calibration_error: float = 0.0  # 기대 신뢰도와 실제 정확도의 차이 (ECE)
    notes: list[str] = field(default_factory=list)


class ConfidenceEmpiricalVerifier:
    """신뢰도 점수와 실제 추출 품질의 상관관계를 실증 검증한다.

    TREK 데이터셋의 Ground Truth 라벨과 추출된 관계를 비교하여,
    신뢰도 구간별 정확도를 계산하고, 신뢰도 보정 오차(ECE)를 측정한다.
    """

    def __init__(self) -> None:
        self.tracker = LongTermDependencyTracker()
        self.normalizer = get_entity_normalizer()

    def _extract_text_from_doc(self, doc: dict) -> str:
        """TREK 문서에서 텍스트를 추출한다."""
        sents = doc.get("sents", [])
        parts = []
        for sent in sents:
            if isinstance(sent, list):
                parts.append(" ".join(str(t) for t in sent))
            else:
                parts.append(str(sent))
        return " ".join(parts)

    def _extract_gt_relations(self, doc: dict) -> set[tuple[str, str, str]]:
        """TREK 문서에서 Ground Truth 관계를 추출한다."""
        vertex_set = doc.get("vertexSet", [])
        labels = doc.get("labels", [])

        # 엔티티 id → 이름 매핑 (첫 번째 mention 사용)
        entity_id_to_name: dict[int, str] = {}
        for mentions in vertex_set:
            if mentions:
                eid = mentions[0].get("id")
                ename = mentions[0].get("name", f"entity_{eid}")
                if eid is not None:
                    entity_id_to_name[eid] = ename

        gt_relations: set[tuple[str, str, str]] = set()
        for label in labels:
            h_id = label.get("h")
            t_id = label.get("t")
            r_name = label.get("r_name", "unknown")
            if h_id is not None and t_id is not None:
                h_name = entity_id_to_name.get(h_id, f"entity_{h_id}")
                t_name = entity_id_to_name.get(t_id, f"entity_{t_id}")
                h_norm = self.normalizer.normalize(h_name)
                t_norm = self.normalizer.normalize(t_name)
                gt_relations.add((h_norm, t_norm, r_name))
        return gt_relations

    def _extract_pred_relations(self, ekg) -> set[tuple[str, str, str]]:
        """EKG에서 추출된 관계를 추출한다."""
        pred_relations: set[tuple[str, str, str]] = set()
        if ekg is None:
            return pred_relations
        for edge in ekg.edges:
            from_node = ekg.nodes.get(edge.from_node)
            to_node = ekg.nodes.get(edge.to_node)
            if from_node and to_node:
                from_name = self.normalizer.normalize(from_node.name)
                to_name = self.normalizer.normalize(to_node.name)
                rel_type = edge.relation_type
                pred_relations.add((from_name, to_name, rel_type))
        return pred_relations

    def verify(
        self,
        trek_test_path: str | Path,
        max_documents: Optional[int] = None,
        num_buckets: int = 10,
    ) -> ConfidenceVerificationReport:
        """TREK 테스트 데이터로 신뢰도 실증 검증을 수행한다.

        Args:
            trek_test_path: TREK 테스트 JSON 파일 경로.
            max_documents: 최대 처리 문서 수 (None이면 전체).
            num_buckets: 신뢰도 구간 수 (기본 10개, 0.1씩).

        Returns:
            ConfidenceVerificationReport: 검증 결과 보고서.
        """
        trek_path = Path(trek_test_path)
        if not trek_path.exists():
            raise FileNotFoundError(f"TREK 테스트 파일을 찾을 수 없음: {trek_path}")

        with open(trek_path, "r", encoding="utf-8") as f:
            data = json.load(f)

        if max_documents is not None:
            data = data[:max_documents]

        # 신뢰도 구간 초기화 (0.0~1.0을 num_buckets개로 분할)
        bucket_size = 1.0 / num_buckets
        buckets = [
            ConfidenceBucket(min_conf=i * bucket_size, max_conf=(i + 1) * bucket_size)
            for i in range(num_buckets)
        ]

        total_gt = 0
        total_pred = 0
        total_correct = 0

        # 신뢰도-정확도 상관관계 계산을 위한 데이터 수집
        conf_values: list[float] = []
        correct_flags: list[float] = []  # 1.0 = 정확, 0.0 = 부정확

        for i, doc in enumerate(data):
            content_id = doc.get("content_id", f"doc_{i}")
            text = self._extract_text_from_doc(doc)

            # 문서 처리
            lt_result = self.tracker.track_document(text=text, document_id=content_id)
            ekg = lt_result.ekg
            overall_conf = lt_result.overall_confidence

            # Ground Truth 관계
            gt_relations = self._extract_gt_relations(doc)
            # 예측 관계
            pred_relations = self._extract_pred_relations(ekg)

            total_gt += len(gt_relations)
            total_pred += len(pred_relations)

            # 정확한 관계 매칭 (엔티티 쌍 + 관계 타입)
            correct = len(gt_relations & pred_relations)
            total_correct += correct

            # 신뢰도 구간별 집계
            bucket_idx = min(int(overall_conf / bucket_size), num_buckets - 1)
            bucket = buckets[bucket_idx]
            bucket.sample_count += 1
            bucket.correct_count += correct

            # 상관관계 계산용
            conf_values.append(overall_conf)
            correct_flags.append(1.0 if correct > 0 else 0.0)

            if (i + 1) % 50 == 0:
                print(f"  진행: {i + 1}/{len(data)}")

        # 구간별 정밀도 계산
        for bucket in buckets:
            if bucket.sample_count > 0:
                bucket.precision = bucket.correct_count / bucket.sample_count

        # 전체 메트릭
        overall_precision = total_correct / total_pred if total_pred > 0 else 0.0
        overall_recall = total_correct / total_gt if total_gt > 0 else 0.0
        overall_f1 = (
            2 * overall_precision * overall_recall / (overall_precision + overall_recall)
            if (overall_precision + overall_recall) > 0
            else 0.0
        )

        # 피어슨 상관계수 (신뢰도 vs 정확도)
        correlation = self._pearson_correlation(conf_values, correct_flags)

        # 기대 보정 오차 (ECE)
        ece = self._expected_calibration_error(buckets)

        report = ConfidenceVerificationReport(
            total_documents=len(data),
            total_gt_relations=total_gt,
            total_extracted_relations=total_pred,
            overall_precision=overall_precision,
            overall_recall=overall_recall,
            overall_f1=overall_f1,
            confidence_buckets=buckets,
            correlation_coefficient=correlation,
            calibration_error=ece,
        )

        # 메모 추가
        if correlation > 0.5:
            report.notes.append(
                f"신뢰도와 정확도의 양의 상관관계가 관찰됨 (r={correlation:.3f})"
            )
        elif correlation > 0.0:
            report.notes.append(
                f"신뢰도와 정확도의 약한 양의 상관관계 (r={correlation:.3f})"
            )
        else:
            report.notes.append(
                f"신뢰도와 정확도의 상관관계가 약음 또는 없음 (r={correlation:.3f})"
            )

        if ece < 0.1:
            report.notes.append(
                f"신뢰도 보정 오차가 낮음 (ECE={ece:.3f}): 신뢰도 점수가 실제 정확도를 잘 반영함"
            )
        elif ece < 0.2:
            report.notes.append(
                f"신뢰도 보정 오차가 보통 수준 (ECE={ece:.3f})"
            )
        else:
            report.notes.append(
                f"신뢰도 보정 오차가 높음 (ECE={ece:.3f}): 신뢰도 점수 보정 필요"
            )

        return report

    @staticmethod
    def _pearson_correlation(x: list[float], y: list[float]) -> float:
        """두 리스트 간의 피어슨 상관계수를 계산한다."""
        n = len(x)
        if n < 2:
            return 0.0

        mean_x = sum(x) / n
        mean_y = sum(y) / n

        num = sum((xi - mean_x) * (yi - mean_y) for xi, yi in zip(x, y))
        den_x = math.sqrt(sum((xi - mean_x) ** 2 for xi in x))
        den_y = math.sqrt(sum((yi - mean_y) ** 2 for yi in y))

        if den_x == 0.0 or den_y == 0.0:
            return 0.0

        return num / (den_x * den_y)

    @staticmethod
    def _expected_calibration_error(
        buckets: list[ConfidenceBucket],
    ) -> float:
        """기대 보정 오차(ECE)를 계산한다.

        ECE = sum(|accuracy(bucket) - confidence(bucket)| * sample_count(bucket)) / total_samples
        """
        total = sum(b.sample_count for b in buckets)
        if total == 0:
            return 0.0

        ece = 0.0
        for b in buckets:
            if b.sample_count > 0:
                avg_conf = (b.min_conf + b.max_conf) / 2.0
                ece += abs(b.precision - avg_conf) * b.sample_count
        return ece / total

    def to_report(self, report: ConfidenceVerificationReport) -> str:
        """검증 보고서를 사람이 읽기 쉬운 텍스트로 반환한다."""
        lines = [
            "=" * 60,
            "신뢰도 실증 검증 보고서 (P3-2)",
            "=" * 60,
            f"처리 문서 수: {report.total_documents}건",
            f"Ground Truth 관계: {report.total_gt_relations}건",
            f"추출된 관계: {report.total_extracted_relations}건",
            "",
            "--- 전체 메트릭 ---",
            f"정밀도 (Precision): {report.overall_precision:.4f} ({report.overall_precision*100:.2f}%)",
            f"재현율 (Recall): {report.overall_recall:.4f} ({report.overall_recall*100:.2f}%)",
            f"F1-Score: {report.overall_f1:.4f} ({report.overall_f1*100:.2f}%)",
            "",
            "--- 신뢰도 구간별 정확도 ---",
            f"{'구간':<12} {'샘플 수':<8} {'정확도':<8} {'예상 신뢰도':<10} {'차이':<8}",
        ]

        for b in report.confidence_buckets:
            if b.sample_count > 0:
                avg_conf = (b.min_conf + b.max_conf) / 2.0
                diff = b.precision - avg_conf
                lines.append(
                    f"{b.min_conf:.1f}-{b.max_conf:.1f}  "
                    f"{b.sample_count:<8} "
                    f"{b.precision:<8.3f} "
                    f"{avg_conf:<10.1f} "
                    f"{diff:+.3f}"
                )

        lines.extend(
            [
                "",
                "--- 상관관계 및 보정 ---",
                f"신뢰도-정확도 피어슨 상관계수: {report.correlation_coefficient:.4f}",
                f"기대 보정 오차 (ECE): {report.calibration_error:.4f}",
                "",
            ]
        )

        for note in report.notes:
            lines.append(f"• {note}")

        lines.append("=" * 60)
        return "\n".join(lines)


# 전역 검증기 인스턴스 (싱글톤)
_verifier: Optional[ConfidenceEmpiricalVerifier] = None
_verifier_lock = __import__("threading").Lock()


def get_confidence_verifier() -> ConfidenceEmpiricalVerifier:
    """전역 ConfidenceEmpiricalVerifier 인스턴스를 반환한다 (싱글톤)."""
    global _verifier
    with _verifier_lock:
        if _verifier is None:
            _verifier = ConfidenceEmpiricalVerifier()
        return _verifier
