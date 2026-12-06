#!/usr/bin/env python3
"""P3 한계 해결 통합 검증 (한계 해결 1~3).

1. 관계 유형 매핑: EKG(temporal/causal/argument) ↔ TREK(org:member_of 등)
2. 신뢰도 보정: Platt scaling 기반 보정
3. 엔티티 커버리지 개선: EKG 엔티티 추출 범위 확대

순수 Python 기반, 외부 라이브러리 미사용, CPU 전용, KLUE 미사용.
"""

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from brain_engine.long_term_dependency_tracker import (
    LongTermDependencyTracker,
    get_entity_normalizer,
)
from brain_engine.relation_type_mapper import get_relation_mapper
from brain_engine.confidence_calibration import (
    PlattScaling,
    HistogramBinning,
    calculate_ece,
)
from brain_engine.entity_coverage_improver import get_entity_coverage_improver


def extract_text_from_doc(doc: dict) -> str:
    """TREK 문서에서 텍스트를 추출한다."""
    sents = doc.get("sents", [])
    parts = []
    for sent in sents:
        if isinstance(sent, list):
            parts.append(" ".join(str(t) for t in sent))
        else:
            parts.append(str(sent))
    return " ".join(parts)


def extract_gt_relations(doc: dict, normalizer) -> set[tuple[str, str, str]]:
    """TREK 문서에서 Ground Truth 관계를 추출한다."""
    vertex_set = doc.get("vertexSet", [])
    labels = doc.get("labels", [])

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
            h_norm = normalizer.normalize(h_name)
            t_norm = normalizer.normalize(t_name)
            gt_relations.add((h_norm, t_norm, r_name))
    return gt_relations


def extract_pred_relations_mapped(ekg, normalizer, mapper) -> set[tuple[str, str, str]]:
    """EKG에서 관계를 추출하고 TREK 라벨로 매핑한다."""
    pred_relations: set[tuple[str, str, str]] = set()
    if ekg is None:
        return pred_relations

    for edge in ekg.edges:
        from_node = ekg.nodes.get(edge.from_node)
        to_node = ekg.nodes.get(edge.to_node)
        if from_node and to_node:
            from_name = normalizer.normalize(from_node.name)
            to_name = normalizer.normalize(to_node.name)
            ekg_type = edge.relation_type

            # EKG 유형을 TREK 라벨로 매핑 (가중치 0.5 이상만)
            trek_mappings = mapper.map_ekg_to_trek(ekg_type)
            for m in trek_mappings:
                if m.confidence_weight >= 0.5:
                    pred_relations.add((from_name, to_name, m.trek_type))

    return pred_relations


def main():
    trek_path = Path("research/alternative_datasets/trek_data/test.json")
    if not trek_path.exists():
        print(f"TREK 테스트 파일을 찾을 수 없음: {trek_path}")
        return

    with open(trek_path, "r", encoding="utf-8") as f:
        data = json.load(f)

    tracker = LongTermDependencyTracker()
    normalizer = get_entity_normalizer()
    mapper = get_relation_mapper()
    coverage_improver = get_entity_coverage_improver()

    print("=" * 70)
    print("P3 한계 해결 통합 재검증 (TREK 354건 전체)")
    print("=" * 70)

    # === 1단계: 데이터 수집 ===
    print("\n[1단계] 데이터 수집 중...")
    all_raw_confs: list[float] = []
    all_accuracies: list[float] = []  # 1.0=정확, 0.0=부정확
    all_trek_entities: set[str] = set()
    all_ekg_entities: set[str] = set()

    total_gt = 0
    total_pred = 0
    total_correct = 0

    for i, doc in enumerate(data):
        content_id = doc.get("content_id", f"doc_{i}")
        text = extract_text_from_doc(doc)

        lt_result = tracker.track_document(text=text, document_id=content_id)
        ekg = lt_result.ekg
        raw_conf = lt_result.overall_confidence

        gt_relations = extract_gt_relations(doc, normalizer)
        pred_relations = extract_pred_relations_mapped(ekg, normalizer, mapper)

        total_gt += len(gt_relations)
        total_pred += len(pred_relations)
        correct = len(gt_relations & pred_relations)
        total_correct += correct

        all_raw_confs.append(raw_conf)
        all_accuracies.append(1.0 if correct > 0 else 0.0)

        # 엔티티 커버리지 수집
        trek_ents = coverage_improver.extract_trek_entities(doc)
        ekg_ents = coverage_improver.extract_ekg_entities(ekg)
        all_trek_entities.update(trek_ents)
        all_ekg_entities.update(ekg_ents)

        if (i + 1) % 50 == 0:
            print(f"  진행: {i + 1}/{len(data)}")

    print(f"  수집 완료: {len(data)}건, GT {total_gt}건, Pred {total_pred}건, Correct {total_correct}건")

    # === 2단계: 보정 전 ECE ===
    print("\n[2단계] 신뢰도 보정 전 ECE 계산...")
    ece_before = calculate_ece(all_raw_confs, all_accuracies, num_bins=10)
    precision_before = total_correct / total_pred if total_pred > 0 else 0.0
    recall_before = total_correct / total_gt if total_gt > 0 else 0.0
    f1_before = (
        2 * precision_before * recall_before / (precision_before + recall_before)
        if (precision_before + recall_before) > 0 else 0.0
    )
    print(f"  ECE (보정 전): {ece_before:.4f}")
    print(f"  정밀도: {precision_before:.4f}, 재현율: {recall_before:.4f}, F1: {f1_before:.4f}")

    # === 3단계: Platt scaling 학습 및 보정 ===
    print("\n[3단계] Platt scaling 학습 및 신뢰도 보정...")
    platt = PlattScaling()
    # 80% 학습, 20% 검증
    split_idx = int(len(all_raw_confs) * 0.8)
    train_confs = all_raw_confs[:split_idx]
    train_accs = all_accuracies[:split_idx]
    test_confs = all_raw_confs[split_idx:]
    test_accs = all_accuracies[split_idx:]

    platt.train(train_confs, train_accs)
    calibrated_test = platt.calibrate_batch(test_confs)
    ece_after = calculate_ece(calibrated_test, test_accs, num_bins=10)

    print(f"  Platt 파라미터: A={platt.A:.4f}, B={platt.B:.4f}")
    print(f"  ECE (보정 후, 테스트 세트): {ece_after:.4f}")
    print(f"  ECE 개선: {ece_before - ece_after:+.4f}")

    # === 4단계: 엔티티 커버리지 (개선 전/후) ===
    print("\n[4단계] 엔티티 커버리지 분석...")
    # 기존 방식 (entity 타입 노드만)
    old_ekg_ents = set()
    for i, doc in enumerate(data):
        content_id = doc.get("content_id", f"doc_{i}")
        text = extract_text_from_doc(doc)
        lt_result = tracker.track_document(text=text, document_id=f"cov_{i}")
        ekg = lt_result.ekg
        if ekg:
            for node in ekg.nodes.values():
                if getattr(node, "node_type", "") == "entity":
                    name = getattr(node, "name", "")
                    if name:
                        old_ekg_ents.add(normalizer.normalize(name))

    old_coverage = len(all_trek_entities & old_ekg_ents) / len(all_trek_entities) if all_trek_entities else 0
    new_coverage = len(all_trek_entities & all_ekg_entities) / len(all_trek_entities) if all_trek_entities else 0

    print(f"  TREK 엔티티: {len(all_trek_entities)}개")
    print(f"  EKG 엔티티 (기존, entity 타입만): {len(old_ekg_ents)}개 → 커버리지 {old_coverage*100:.2f}%")
    print(f"  EKG 엔티티 (개선, 모든 노드+에지): {len(all_ekg_entities)}개 → 커버리지 {new_coverage*100:.2f}%")
    print(f"  커버리지 개선: {(new_coverage - old_coverage)*100:+.2f}%p")

    # === 5단계: 최종 보고서 ===
    print("\n" + "=" * 70)
    print("최종 결과 요약")
    print("=" * 70)
    print(f"처리 문서: {len(data)}건")
    print(f"\n[관계 유형 매핑 적용]")
    print(f"  정밀도: {precision_before:.4f} ({precision_before*100:.2f}%)")
    print(f"  재현율: {recall_before:.4f} ({recall_before*100:.2f}%)")
    print(f"  F1: {f1_before:.4f} ({f1_before*100:.2f}%)")
    print(f"\n[신뢰도 보정]")
    print(f"  ECE 보정 전: {ece_before:.4f}")
    print(f"  ECE 보정 후: {ece_after:.4f}")
    print(f"  개선: {ece_before - ece_after:+.4f}")
    print(f"\n[엔티티 커버리지]")
    print(f"  기존: {old_coverage*100:.2f}%")
    print(f"  개선: {new_coverage*100:.2f}%")
    print(f"  개선폭: {(new_coverage - old_coverage)*100:+.2f}%p")

    print("\n" + "=" * 70)
    print("한계 해결 평가")
    print("=" * 70)

    # 한계 1: 관계 유형 매핑
    trek_types = mapper.get_supported_trek_types()
    print(f"\n1. 관계 유형 매핑: {len(trek_types)}개 TREK 라벨 지원")
    print(f"   지원 라벨: {', '.join(trek_types[:10])}...")

    # 한계 2: 신뢰도 보정
    ece_improved = ece_after < ece_before * 0.5
    print(f"\n2. 신뢰도 보정: ECE {ece_before:.4f} → {ece_after:.4f} {'✅ 개선' if ece_improved else '⚠️ 부분 개선'}")

    # 한계 3: 엔티티 커버리지
    cov_improved = new_coverage > old_coverage * 1.5
    print(f"\n3. 엔티티 커버리지: {old_coverage*100:.2f}% → {new_coverage*100:.2f}% {'✅ 개선' if cov_improved else '⚠️ 부분 개선'}")

    print("\n✅ P3 한계 해결 통합 검증 완료")


if __name__ == "__main__":
    main()