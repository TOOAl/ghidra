#!/usr/bin/env python3
"""
데이터 누수 검증 스크립트 (Data Leakage Verification)

학습/검증/테스트 데이터 세트 간의 데이터 누수를 탐지한다.
주요 검증 항목:
  1. 분할 간 문서 중복 (Train/Valid/Test 교차 중복)
  2. 라벨 분포 불균형 (누수 가능성 지표)
  3. 피처-라벨 누수 (입력 텍스트에 라벨 정보 직접 포함)
  4. 인접 문서 유사도 (근접 중복, Near-duplicate)

순수 Python 표준 라이브러리만 사용한다.

사용 예:
    python scripts/data_leakage_check.py --train train.jsonl --valid valid.jsonl --test test.jsonl --output report.json
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path

# ---------------------------------------------------------------------------
# 유틸리티
# ---------------------------------------------------------------------------


def _load_jsonl(path: Path) -> list[dict]:
    """JSONL 파일을 로드하여 레코드 리스트를 반환한다.

    파일이 존재하지 않으면 빈 리스트를 반환한다.
    """
    if not path.exists():
        return []
    records: list[dict] = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                records.append(json.loads(line))
            except json.JSONDecodeError:
                continue
    return records


def _text_hash(text: str) -> str:
    """텍스트의 SHA-256 해시를 반환한다 (중복 탐지용)."""
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _normalize_text(text: str) -> str:
    """텍스트를 정규화한다 (공백, 특수문자 제거, 소문자 변환)."""
    text = text.lower()
    text = re.sub(r"\s+", " ", text)
    text = re.sub(r"[^\w\s가-힣]", "", text)
    return text.strip()


def _jaccard_similarity(set_a: set[str], set_b: set[str]) -> float:
    """두 집합의 자카드 유사도를 반환한다."""
    if not set_a and not set_b:
        return 1.0
    if not set_a or not set_b:
        return 0.0
    intersection = len(set_a & set_b)
    union = len(set_a | set_b)
    return intersection / union if union > 0 else 0.0


# ---------------------------------------------------------------------------
# 누수 탐지 함수들
# ---------------------------------------------------------------------------


def check_split_overlap(
    splits: dict[str, list[dict]],
    text_field: str = "text",
    id_field: str | None = None,
) -> dict:
    """분할 간 문서 중복을 탐지한다.

    Args:
        splits: {"train": [...], "valid": [...], "test": [...]} 형태의 딕셔너리
        text_field: 텍스트가 담긴 필드 이름
        id_field: 문서 ID가 담긴 필드 이름 (없으면 텍스트 해시 사용)

    Returns:
        {
            "split_pair_overlaps": {
                "train_valid": {"count": N, "overlap_ratio": 0.0, "ids": [...]},
                ...
            },
            "total_overlap_count": int,
            "has_overlap": bool
        }
    """
    split_hashes: dict[str, set[str]] = {}
    split_ids: dict[str, set[str]] = {}
    hash_to_splits: dict[str, list[str]] = defaultdict(list)
    id_to_splits: dict[str, list[str]] = defaultdict(list)

    for split_name, records in splits.items():
        hashes = set()
        ids = set()
        for rec in records:
            if id_field and id_field in rec:
                doc_id = str(rec[id_field])
                ids.add(doc_id)
                id_to_splits[doc_id].append(split_name)
            text = rec.get(text_field, "")
            h = _text_hash(text)
            hashes.add(h)
            hash_to_splits[h].append(split_name)
        split_hashes[split_name] = hashes
        split_ids[split_name] = ids

    split_pair_overlaps: dict[str, dict] = {}
    split_names = list(splits.keys())
    total_overlap = 0

    for i in range(len(split_names)):
        for j in range(i + 1, len(split_names)):
            a, b = split_names[i], split_names[j]
            pair_key = f"{a}_{b}"

            common_hashes = split_hashes[a] & split_hashes[b]
            common_ids = split_ids[a] & split_ids[b]

            overlap_count = len(common_hashes) + len(common_ids)
            min_size = min(len(split_hashes[a]), len(split_hashes[b]))
            overlap_ratio = overlap_count / min_size if min_size > 0 else 0.0

            overlap_ids = list(common_hashes | common_ids)

            split_pair_overlaps[pair_key] = {
                "count": overlap_count,
                "overlap_ratio": round(overlap_ratio, 4),
                "ids": overlap_ids[:20],  # 최대 20개만 포함
            }
            total_overlap += overlap_count

    return {
        "split_pair_overlaps": split_pair_overlaps,
        "total_overlap_count": total_overlap,
        "has_overlap": total_overlap > 0,
    }


def check_label_distribution(
    splits: dict[str, list[dict]],
    label_field: str = "label",
) -> dict:
    """각 분할별 라벨 분포를 계산하고 불균형을 탐지한다.

    Returns:
        {
            "split_label_distributions": {
                "train": {0: 0.6, 1: 0.4},
                ...
            },
            "distribution_imbalance": {
                "label_0": {"train": 0.6, "valid": 0.5, "test": 0.4, "max_diff": 0.2},
                ...
            },
            "has_severe_imbalance": bool
        }
    """
    split_distributions: dict[str, dict] = {}
    all_labels: set = set()

    for split_name, records in splits.items():
        label_counts: Counter = Counter()
        total = 0
        for rec in records:
            if label_field in rec:
                label = rec[label_field]
                label_counts[label] += 1
                all_labels.add(label)
                total += 1

        if total > 0:
            dist = {str(k): round(v / total, 4) for k, v in label_counts.items()}
        else:
            dist = {}
        split_distributions[split_name] = dist

    # 라벨별 분할 간 분포 차이 계산
    distribution_imbalance: dict[str, dict] = {}
    has_severe = False

    for label in sorted(all_labels, key=str):
        label_str = str(label)
        values: dict[str, float] = {}
        for split_name in splits:
            values[split_name] = split_distributions.get(split_name, {}).get(label_str, 0.0)

        if values:
            max_diff = round(max(values.values()) - min(values.values()), 4)
            if max_diff > 0.2:  # 20% 이상 차이면 심각한 불균형
                has_severe = True
            distribution_imbalance[label_str] = {
                **values,
                "max_diff": max_diff,
            }

    return {
        "split_label_distributions": split_distributions,
        "distribution_imbalance": distribution_imbalance,
        "has_severe_imbalance": has_severe,
    }


def check_feature_label_leakage(
    splits: dict[str, list[dict]],
    text_field: str = "text",
    label_field: str = "label",
    leakage_patterns: list[str] | None = None,
) -> dict:
    """입력 텍스트에 라벨 정보가 직접 포함되는 피처-라벨 누수를 탐지한다.

    예: "이 문장은 긍정입니다.", "정답: 부정", "label=positive" 등

    Returns:
        {
            "suspicious_records": [
                {"split": "train", "index": 5, "text": "...", "label": 1, "matched_pattern": "긍정입니다"},
                ...
            ],
            "suspicious_count": int,
            "has_leakage": bool
        }
    """
    if leakage_patterns is None:
        # 기본 라벨 누수 패턴 (한국어/영어)
        leakage_patterns = [
            r"정답\s*[:=]\s*(\w+)",
            r"label\s*[:=]\s*(\w+)",
            r"답\s*[:=]\s*(\w+)",
            r"이 문장은\s*(\w+)\s*입니다",
            r"this sentence is\s*(\w+)",
            r"the answer is\s*(\w+)",
            r"sentiment\s*[:=]\s*(\w+)",
            r"감정\s*[:=]\s*(\w+)",
        ]

    compiled_patterns = [re.compile(p, re.IGNORECASE) for p in leakage_patterns]
    suspicious: list[dict] = []

    for split_name, records in splits.items():
        for idx, rec in enumerate(records):
            text = rec.get(text_field, "")
            label = rec.get(label_field, "")

            for pattern in compiled_patterns:
                match = pattern.search(text)
                if match:
                    matched_text = match.group(0)
                    suspicious.append({
                        "split": split_name,
                        "index": idx,
                        "text": text[:100],
                        "label": label,
                        "matched_pattern": matched_text,
                    })
                    break  # 한 레코드당 하나의 패턴만 기록

    return {
        "suspicious_records": suspicious[:50],  # 최대 50개만 포함
        "suspicious_count": len(suspicious),
        "has_leakage": len(suspicious) > 0,
    }


def check_near_duplicates(
    splits: dict[str, list[dict]],
    text_field: str = "text",
    similarity_threshold: float = 0.85,
) -> dict:
    """근접 중복 문서(Near-duplicate)를 탐지한다.

    동일한 분할 내외에서 텍스트 유사도가 임계값 이상인 쌍을 찾는다.
    O(n^2) 비교이므로 샘플 수가 많으면 시간이 걸릴 수 있다.

    Returns:
        {
            "near_duplicate_pairs": [
                {"split_a": "train", "index_a": 0, "split_b": "valid", "index_b": 5, "similarity": 0.92},
                ...
            ],
            "near_duplicate_count": int,
            "has_near_duplicates": bool
        }
    """
    # 모든 레코드를 (split, index, normalized_tokens)로 수집
    all_records: list[tuple[str, int, set[str]]] = []
    for split_name, records in splits.items():
        for idx, rec in enumerate(records):
            text = _normalize_text(rec.get(text_field, ""))
            tokens = set(text.split())
            if tokens:
                all_records.append((split_name, idx, tokens))

    near_duplicates: list[dict] = []
    n = len(all_records)

    for i in range(n):
        split_a, idx_a, tokens_a = all_records[i]
        for j in range(i + 1, n):
            split_b, idx_b, tokens_b = all_records[j]
            sim = _jaccard_similarity(tokens_a, tokens_b)
            if sim >= similarity_threshold:
                near_duplicates.append({
                    "split_a": split_a,
                    "index_a": idx_a,
                    "split_b": split_b,
                    "index_b": idx_b,
                    "similarity": round(sim, 4),
                })

    return {
        "near_duplicate_pairs": near_duplicates[:50],  # 최대 50개만 포함
        "near_duplicate_count": len(near_duplicates),
        "has_near_duplicates": len(near_duplicates) > 0,
    }


# ---------------------------------------------------------------------------
# 통합 검증
# ---------------------------------------------------------------------------


def run_leakage_verification(
    train_path: Path,
    valid_path: Path | None = None,
    test_path: Path | None = None,
    text_field: str = "text",
    label_field: str = "label",
    id_field: str | None = None,
    check_near_dup: bool = False,
    near_dup_threshold: float = 0.85,
) -> dict:
    """모든 데이터 누수 검증을 실행한다.

    Returns:
        전체 검증 결과 딕셔너리
    """
    splits: dict[str, list[dict]] = {"train": _load_jsonl(train_path)}
    if valid_path:
        splits["valid"] = _load_jsonl(valid_path)
    if test_path:
        splits["test"] = _load_jsonl(test_path)

    result: dict = {
        "train_path": str(train_path),
        "valid_path": str(valid_path) if valid_path else None,
        "test_path": str(test_path) if test_path else None,
        "split_sizes": {k: len(v) for k, v in splits.items()},
        "text_field": text_field,
        "label_field": label_field,
    }

    # 1. 분할 간 문서 중복
    result["split_overlap"] = check_split_overlap(splits, text_field=text_field, id_field=id_field)

    # 2. 라벨 분포 불균형
    result["label_distribution"] = check_label_distribution(splits, label_field=label_field)

    # 3. 피처-라벨 누수
    result["feature_label_leakage"] = check_feature_label_leakage(
        splits, text_field=text_field, label_field=label_field
    )

    # 4. 근접 중복 (선택적, 계산 비용 높음)
    if check_near_dup:
        result["near_duplicates"] = check_near_duplicates(
            splits, text_field=text_field, similarity_threshold=near_dup_threshold
        )
    else:
        result["near_duplicates"] = {
            "skipped": True,
            "reason": "근접 중복 검사는 --check-near-dup 플래그로 활성화할 수 있습니다.",
        }

    # 종합 판단
    has_issues = (
        result["split_overlap"]["has_overlap"]
        or result["label_distribution"]["has_severe_imbalance"]
        or result["feature_label_leakage"]["has_leakage"]
        or result["near_duplicates"].get("has_near_duplicates", False)
    )
    result["has_data_leakage"] = has_issues

    return result


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def _parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="데이터 누수 검증 (Train/Valid/Test 분할 간 중복, 라벨 분포, 피처-라벨 누수)"
    )
    parser.add_argument(
        "--train",
        type=str,
        required=True,
        help="학습 데이터 JSONL 파일 경로",
    )
    parser.add_argument(
        "--valid",
        type=str,
        default=None,
        help="검증 데이터 JSONL 파일 경로 (선택)",
    )
    parser.add_argument(
        "--test",
        type=str,
        default=None,
        help="테스트 데이터 JSONL 파일 경로 (선택)",
    )
    parser.add_argument(
        "--output",
        type=str,
        default="data_leakage_report.json",
        help="검증 결과 출력 JSON 파일 경로",
    )
    parser.add_argument(
        "--text-field",
        type=str,
        default="text",
        help="텍스트 필드 이름 (기본: text)",
    )
    parser.add_argument(
        "--label-field",
        type=str,
        default="label",
        help="라벨 필드 이름 (기본: label)",
    )
    parser.add_argument(
        "--id-field",
        type=str,
        default=None,
        help="문서 ID 필드 이름 (선택, 없으면 텍스트 해시 사용)",
    )
    parser.add_argument(
        "--check-near-dup",
        action="store_true",
        help="근접 중복 문서 검사 활성화 (계산 비용 높음)",
    )
    parser.add_argument(
        "--near-dup-threshold",
        type=float,
        default=0.85,
        help="근접 중복 유사도 임계값 (기본: 0.85)",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = _parse_args(argv)

    train_path = Path(args.train)
    valid_path = Path(args.valid) if args.valid else None
    test_path = Path(args.test) if args.test else None

    if not train_path.exists():
        print(f"오류: 학습 데이터 파일이 존재하지 않습니다: {train_path}", file=sys.stderr)
        return 1
    if valid_path and not valid_path.exists():
        print(f"오류: 검증 데이터 파일이 존재하지 않습니다: {valid_path}", file=sys.stderr)
        return 1
    if test_path and not test_path.exists():
        print(f"오류: 테스트 데이터 파일이 존재하지 않습니다: {test_path}", file=sys.stderr)
        return 1

    result = run_leakage_verification(
        train_path=train_path,
        valid_path=valid_path,
        test_path=test_path,
        text_field=args.text_field,
        label_field=args.label_field,
        id_field=args.id_field,
        check_near_dup=args.check_near_dup,
        near_dup_threshold=args.near_dup_threshold,
    )

    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(
        json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    print("=" * 60)
    print("데이터 누수 검증 결과")
    print("=" * 60)
    print(f"분할 크기: {result['split_sizes']}")
    print(f"데이터 누수 탐지: {'예' if result['has_data_leakage'] else '아니오'}")
    print(f"  - 분할 간 중복: {result['split_overlap']['total_overlap_count']}개")
    print(f"  - 라벨 분포 불균형: {'심각' if result['label_distribution']['has_severe_imbalance'] else '정상'}")
    print(f"  - 피처-라벨 누수: {result['feature_label_leakage']['suspicious_count']}개 의심 레코드")
    if not result["near_duplicates"].get("skipped"):
        print(f"  - 근접 중복: {result['near_duplicates']['near_duplicate_count']}개 쌍")
    print(f"보고서 저장: {output_path}")
    print("=" * 60)

    return 1 if result["has_data_leakage"] else 0


if __name__ == "__main__":
    raise SystemExit(main())

__all__ = [
    "run_leakage_verification",
    "check_split_overlap",
    "check_label_distribution",
    "check_feature_label_leakage",
    "check_near_duplicates",
]
