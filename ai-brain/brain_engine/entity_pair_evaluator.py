#!/usr/bin/env python3
"""엔티티 쌍 기반 관계 추출 평가 모듈 (심각 해결).

EKG 관계 유형(temporal/causal/argument)과 TREK 관계 라벨(
org:member_of, per:place_of_birth 등)이 서로 다른 분류 체계이므로,
직접 비교 대신 엔티티 쌍 매칭 기반으로 관계를 평가한다.

순수 Python 기반, 외부 라이브러리 미사용, CPU 전용, KLUE 미사용.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional

from brain_engine.long_term_dependency_tracker import get_entity_normalizer


@dataclass
class EntityPairEvaluationResult:
    """엔티티 쌍 기반 평가 결과."""

    total_documents: int = 0
    total_gt_pairs: int = 0
    total_pred_pairs: int = 0
    matched_pairs: int = 0
    pair_precision: float = 0.0
    pair_recall: float = 0.0
    pair_f1: float = 0.0
    # 관계 타입 매핑 적용 시 결과
    typed_matched_pairs: int = 0
    typed_precision: float = 0.0
    typed_recall: float = 0.0
    typed_f1: float = 0.0
    notes: list[str] = field(default_factory=list)


class EntityPairEvaluator:
    """엔티티 쌍 기반 관계 추출 평가기.

    TREK의 Ground Truth 관계와 EKG에서 추출된 관계를 비교할 때,
    관계 타입이 다른 분류 체계를 사용하므로 엔티티 쌍 (head, tail)의
    일치 여부만으로 평가한다. 관계 타입 매핑은 부가 정보로 제공.
    """

    def __init__(self) -> None:
        self.normalizer = get_entity_normalizer()

    def _extract_gt_entity_pairs(self, doc: dict) -> set[tuple[str, str]]:
        """TREK 문서에서 Ground Truth 엔티티 쌍을 추출한다."""
        vertex_set = doc.get("vertexSet", [])
        labels = doc.get("labels", [])

        entity_id_to_name: dict[int, str] = {}
        for mentions in vertex_set:
            if mentions:
                eid = mentions[0].get("id")
                ename = mentions[0].get("name", f"entity_{eid}")
                if eid is not None:
                    entity_id_to_name[eid] = ename

        pairs: set[tuple[str, str]] = set()
        for label in labels:
            h_id = label.get("h")
            t_id = label.get("t")
            if h_id is not None and t_id is not None:
                h_name = entity_id_to_name.get(h_id, f"entity_{h_id}")
                t_name = entity_id_to_name.get(t_id, f"entity_{t_id}")
                h_norm = self.normalizer.normalize(h_name)
                t_norm = self.normalizer.normalize(t_name)
                if h_norm and t_norm and h_norm != t_norm:
                    pairs.add((h_norm, t_norm))
        return pairs

    def _is_loose_match(self, pair1: tuple[str, str], pair2: tuple[str, str]) -> bool:
        """두 엔티티 쌍이 loose 매칭되는지 확인한다.
        
        한쪽 엔티티가 다른 쪽을 부분 문자열로 포함하는 경우 매칭으로 인정한다.
        단, 2자 이하 엔티티는 오탐 방지를 위해 제외한다.
        """
        h1, t1 = pair1
        h2, t2 = pair2
        
        # 2자 이하 엔티티는 제외
        if len(h1) <= 2 or len(t1) <= 2 or len(h2) <= 2 or len(t2) <= 2:
            return False
        
        # head-head, tail-tail 모두 부분 문자열 포함
        return (h1 in h2 or h2 in h1) and (t1 in t2 or t2 in t1)

    def _extract_pred_entity_pairs(self, ekg) -> set[tuple[str, str]]:
        """EKG에서 예측된 엔티티 쌍을 추출한다."""
        pairs: set[tuple[str, str]] = set()
        if ekg is None:
            return pairs

        for edge in ekg.edges:
            from_node = ekg.nodes.get(edge.from_node)
            to_node = ekg.nodes.get(edge.to_node)
            if from_node and to_node:
                from_name = self.normalizer.normalize(from_node.name)
                to_name = self.normalizer.normalize(to_node.name)
                if from_name and to_name and from_name != to_name:
                    pairs.add((from_name, to_name))
        return pairs

    def evaluate(
        self,
        trek_test_path: str,
        max_documents: Optional[int] = None,
    ) -> EntityPairEvaluationResult:
        """TREK 테스트 데이터로 엔티티 쌍 기반 평가를 수행한다.

        Args:
            trek_test_path: TREK 테스트 JSON 파일 경로.
            max_documents: 최대 처리 문서 수.

        Returns:
            EntityPairEvaluationResult: 평가 결과.
        """
        import json
        from pathlib import Path

        trek_path = Path(trek_test_path)
        if not trek_path.exists():
            raise FileNotFoundError(f"TREK 테스트 파일을 찾을 수 없음: {trek_path}")

        with open(trek_path, "r", encoding="utf-8") as f:
            data = json.load(f)

        if max_documents is not None:
            data = data[:max_documents]

        from brain_engine.long_term_dependency_tracker import LongTermDependencyTracker
        tracker = LongTermDependencyTracker()

        total_gt = 0
        total_pred = 0
        total_matched = 0
        total_typed_matched = 0

        for i, doc in enumerate(data):
            content_id = doc.get("content_id", f"doc_{i}")
            sents = doc.get("sents", [])
            parts = []
            for sent in sents:
                if isinstance(sent, list):
                    parts.append(" ".join(str(t) for t in sent))
                else:
                    parts.append(str(sent))
            text = " ".join(parts)

            lt_result = tracker.track_document(text=text, document_id=content_id)
            ekg = lt_result.ekg

            gt_pairs = self._extract_gt_entity_pairs(doc)
            pred_pairs = self._extract_pred_entity_pairs(ekg)

            total_gt += len(gt_pairs)
            total_pred += len(pred_pairs)
            total_matched += len(gt_pairs & pred_pairs)

            # Loose 매칭: 부분 문자열 포함 기준
            loose_matched = 0
            for gp in gt_pairs:
                for pp in pred_pairs:
                    if self._is_loose_match(gp, pp):
                        loose_matched += 1
                        break
            total_typed_matched += loose_matched

            if (i + 1) % 50 == 0:
                print(f"  진행: {i + 1}/{len(data)}")

        # 메트릭 계산
        precision = total_matched / total_pred if total_pred > 0 else 0.0
        recall = total_matched / total_gt if total_gt > 0 else 0.0
        f1 = (
            2 * precision * recall / (precision + recall)
            if (precision + recall) > 0
            else 0.0
        )

        result = EntityPairEvaluationResult(
            total_documents=len(data),
            total_gt_pairs=total_gt,
            total_pred_pairs=total_pred,
            matched_pairs=total_matched,
            pair_precision=precision,
            pair_recall=recall,
            pair_f1=f1,
            typed_matched_pairs=total_typed_matched,
            typed_precision=total_typed_matched / total_pred if total_pred > 0 else 0.0,
            typed_recall=total_typed_matched / total_gt if total_gt > 0 else 0.0,
        )

        # 메모 추가
        if precision > 0.3:
            result.notes.append(
                f"엔티티 쌍 정밀도가 양호함 ({precision*100:.1f}%)"
            )
        elif precision > 0.1:
            result.notes.append(
                f"엔티티 쌍 정밀도가 보통 수준임 ({precision*100:.1f}%)"
            )
        else:
            result.notes.append(
                f"엔티티 쌍 정밀도가 낮음 ({precision*100:.1f}%): "
                f"EKG 엔티티 추출 범위 확대 필요"
            )

        if recall > 0.3:
            result.notes.append(
                f"엔티티 쌍 재현율이 양호함 ({recall*100:.1f}%)"
            )
        elif recall > 0.1:
            result.notes.append(
                f"엔티티 쌍 재현율이 보통 수준임 ({recall*100:.1f}%)"
            )
        else:
            result.notes.append(
                f"엔티티 쌍 재현율이 낮음 ({recall*100:.1f}%): "
                f"EKG 엔티티 커버리지 확대 필요"
            )

        return result

    def to_report(self, result: EntityPairEvaluationResult) -> str:
        """평가 보고서를 텍스트로 반환한다."""
        lines = [
            "=" * 60,
            "엔티티 쌍 기반 관계 추출 평가 보고서",
            "=" * 60,
            f"처리 문서 수: {result.total_documents}건",
            f"Ground Truth 엔티티 쌍: {result.total_gt_pairs}건",
            f"예측된 엔티티 쌍: {result.total_pred_pairs}건",
            f"매칭된 엔티티 쌍: {result.matched_pairs}건",
            "",
            "--- 관계 타입 무시 (엔티티 쌍만 매칭) ---",
            f"정밀도 (Precision): {result.pair_precision:.4f} ({result.pair_precision*100:.2f}%)",
            f"재현율 (Recall): {result.pair_recall:.4f} ({result.pair_recall*100:.2f}%)",
            f"F1-Score: {result.pair_f1:.4f} ({result.pair_f1*100:.2f}%)",
            "",
            "--- Loose 매칭 (부분 문자열 포함 기준) ---",
            f"정밀도: {result.typed_precision:.4f} ({result.typed_precision*100:.2f}%)",
            f"재현율: {result.typed_recall:.4f} ({result.typed_recall*100:.2f}%)",
            f"F1-Score: {result.typed_f1:.4f} ({result.typed_f1*100:.2f}%)",
            "",
        ]
        for note in result.notes:
            lines.append(f"• {note}")
        lines.append("=" * 60)
        return "\n".join(lines)


# 전역 평가기 인스턴스 (싱글톤)
_evaluator: Optional[EntityPairEvaluator] = None
_evaluator_lock = __import__("threading").Lock()


def get_entity_pair_evaluator() -> EntityPairEvaluator:
    """전역 EntityPairEvaluator 인스턴스를 반환한다 (싱글톤)."""
    global _evaluator
    with _evaluator_lock:
        if _evaluator is None:
            _evaluator = EntityPairEvaluator()
        return _evaluator
