#!/usr/bin/env python3
"""
슬라이스 평가 스크립트 (Slice Evaluation)

모델 성능을 데이터의 하위 그룹(슬라이스)별로 평가하여,
특정 그룹에서만 성능이 떨어지는지 탐지한다.
모델이 전체적으로는 양호해도 특정 인구통계학적 그룹이나
도메인에서 성능이 현저히 낮을 수 있음을 발견하는 데 사용한다.

주요 기능:
  1. 슬라이스 정의 (언어별, 라벨별, 텍스트 길이별, 도메인별, 사용자 정의)
  2. 각 슬라이스별 성능 평가 (정확도, 정밀도, 재현율, F1)
  3. 슬라이스 간 성능 차이 분석 (성능 격차 탐지)
  4. 최악 성능 슬라이스 식별
  5. JSON 보고서 생성

순수 Python 표준 라이브러리만 사용한다.

사용 예:
    python scripts/slice_evaluation.py \
        --predictions predictions.jsonl \
        --slice-func language \
        --output slice_report.json
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from collections import defaultdict
from collections.abc import Callable
from pathlib import Path

# ---------------------------------------------------------------------------
# 유틸리티
# ---------------------------------------------------------------------------


def _load_jsonl(path: Path) -> list[dict]:
    """JSONL 파일을 로드하여 레코드 리스트를 반환한다."""
    records: list[dict] = []
    if not path.exists():
        return records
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


def _safe_divide(numerator: float, denominator: float) -> float:
    """0으로 나누기를 안전하게 처리한다."""
    if abs(denominator) < 1e-10:
        return 0.0
    return round(numerator / denominator, 4)


# ---------------------------------------------------------------------------
# 성능 지표 계산
# ---------------------------------------------------------------------------


def _compute_classification_metrics(
    y_true: list,
    y_pred: list,
) -> dict:
    """분류 태스크 성능 지표를 계산한다.

    Returns:
        {
            "accuracy": float,
            "precision": float,
            "recall": float,
            "f1": float,
            "support": int,
            "per_class": {
                "class_0": {"precision": float, "recall": float, "f1": float, "support": int},
                ...
            }
        }
    """
    total = len(y_true)
    if total == 0:
        return {
            "accuracy": 0.0,
            "precision": 0.0,
            "recall": 0.0,
            "f1": 0.0,
            "support": 0,
            "per_class": {},
        }

    # 정확도
    correct = sum(1 for t, p in zip(y_true, y_pred, strict=False) if t == p)
    accuracy = _safe_divide(correct, total)

    # 클래스별 지표
    classes = sorted(set(y_true) | set(y_pred))
    per_class: dict = {}
    for cls in classes:
        tp = sum(1 for t, p in zip(y_true, y_pred, strict=False) if t == cls and p == cls)
        fp = sum(1 for t, p in zip(y_true, y_pred, strict=False) if t != cls and p == cls)
        fn = sum(1 for t, p in zip(y_true, y_pred, strict=False) if t == cls and p != cls)

        precision = _safe_divide(tp, tp + fp)
        recall = _safe_divide(tp, tp + fn)
        f1 = _safe_divide(2 * precision * recall, precision + recall) if (precision + recall) > 0 else 0.0
        support = sum(1 for t in y_true if t == cls)

        per_class[str(cls)] = {
            "precision": precision,
            "recall": recall,
            "f1": f1,
            "support": support,
        }

    # 매크로 평균 (클래스 간 평균)
    macro_precision = _safe_divide(
        sum(p["precision"] for p in per_class.values()), len(per_class)
    )
    macro_recall = _safe_divide(
        sum(p["recall"] for p in per_class.values()), len(per_class)
    )
    macro_f1 = _safe_divide(
        sum(p["f1"] for p in per_class.values()), len(per_class)
    )

    return {
        "accuracy": round(accuracy, 4),
        "precision": round(macro_precision, 4),
        "recall": round(macro_recall, 4),
        "f1": round(macro_f1, 4),
        "support": total,
        "per_class": per_class,
    }


# ---------------------------------------------------------------------------
# 슬라이스 정의 함수들
# ---------------------------------------------------------------------------


def slice_by_language(record: dict, lang_field: str = "language") -> str | None:
    """언어별 슬라이스."""
    return record.get(lang_field)


def slice_by_label(record: dict, label_field: str = "label") -> str | None:
    """라벨별 슬라이스."""
    label = record.get(label_field)
    return str(label) if label is not None else None


def slice_by_text_length(
    record: dict,
    text_field: str = "text",
    short_threshold: int = 20,
    long_threshold: int = 100,
) -> str | None:
    """텍스트 길이별 슬라이스 (short/medium/long)."""
    text = record.get(text_field, "")
    length = len(str(text))
    if length < short_threshold:
        return "short"
    elif length > long_threshold:
        return "long"
    else:
        return "medium"


def slice_by_domain(
    record: dict,
    text_field: str = "text",
) -> str | None:
    """도메인 키워드별 슬라이스."""
    domain_keywords = {
        "정치": ["정치", "대통령", "국회", "정부", "선거", "정당", "politics", "government", "election"],
        "경제": ["경제", "주식", "금융", "기업", "시장", "투자", "economy", "stock", "finance", "market"],
        "사회": ["사회", "범죄", "교육", "복지", "노동", "환경", "society", "crime", "education"],
        "기술": ["기술", "인공지능", "소프트웨어", "인터넷", "computer", "ai", "software", "internet", "technology"],
        "문화": ["문화", "예술", "영화", "음악", "책", "문학", "culture", "art", "movie", "music"],
        "스포츠": ["스포츠", "축구", "야구", "농구", "운동", "경기", "sports", "soccer", "baseball"],
    }

    text = str(record.get(text_field, "")).lower()
    for domain, keywords in domain_keywords.items():
        for kw in keywords:
            if kw in text:
                return domain
    return "기타"


def slice_by_hash_bucket(
    record: dict,
    text_field: str = "text",
    num_buckets: int = 10,
) -> str | None:
    """텍스트 해시 버킷별 슬라이스 (데이터 분할 무작위성 확인용)."""
    text = record.get(text_field, "")
    h = int(hashlib.sha256(str(text).encode("utf-8")).hexdigest(), 16)
    bucket = h % num_buckets
    return f"bucket_{bucket}"


# 슬라이스 함수 레지스트리
SLICE_FUNCTIONS: dict[str, Callable] = {
    "language": slice_by_language,
    "label": slice_by_label,
    "text_length": slice_by_text_length,
    "domain": slice_by_domain,
    "hash_bucket": slice_by_hash_bucket,
}


# ---------------------------------------------------------------------------
# 슬라이스 평가
# ---------------------------------------------------------------------------


def evaluate_slices(
    records: list[dict],
    slice_func: Callable,
    y_true_field: str = "label",
    y_pred_field: str = "prediction",
    text_field: str = "text",
    min_slice_size: int = 1,
) -> dict:
    """슬라이스별 성능을 평가한다.

    Args:
        records: 예측 결과를 포함한 레코드 리스트
        slice_func: 슬라이스를 결정하는 함수 (record -> slice_name)
        y_true_field: 실제 라벨 필드 이름
        y_pred_field: 예측 라벨 필드 이름
        text_field: 텍스트 필드 이름
        min_slice_size: 최소 슬라이스 크기 (이하이면 평가에서 제외)

    Returns:
        {
            "total_records": int,
            "num_slices": int,
            "slices": {
                "slice_name": {
                    "size": int,
                    "metrics": {...},
                    "performance_tier": "good|fair|poor",
                },
                ...
            },
            "overall_metrics": {...},
            "worst_slices": [...],
            "best_slices": [...],
            "performance_gap": float,
        }
    """
    # 슬라이스별로 레코드 그룹화
    slice_records: dict[str, list[dict]] = defaultdict(list)
    for rec in records:
        slice_name = slice_func(rec)
        if slice_name is not None:
            slice_records[str(slice_name)].append(rec)

    # 전체 성능
    y_true_all = [r.get(y_true_field) for r in records if y_true_field in r and y_pred_field in r]
    y_pred_all = [r.get(y_pred_field) for r in records if y_true_field in r and y_pred_field in r]
    overall_metrics = _compute_classification_metrics(y_true_all, y_pred_all)

    # 슬라이스별 성능
    slices: dict[str, dict] = {}
    for slice_name, slice_recs in slice_records.items():
        if len(slice_recs) < min_slice_size:
            continue

        y_true = [r.get(y_true_field) for r in slice_recs if y_true_field in r and y_pred_field in r]
        y_pred = [r.get(y_pred_field) for r in slice_recs if y_true_field in r and y_pred_field in r]

        # 예측/라벨 쌍이 하나도 없는 슬라이스는 평가 대상에서 제외
        if len(y_true) == 0:
            continue

        metrics = _compute_classification_metrics(y_true, y_pred)

        # 성능 등급 (F1 기준)
        f1 = metrics["f1"]
        if f1 >= 0.8:
            tier = "good"
        elif f1 >= 0.6:
            tier = "fair"
        else:
            tier = "poor"

        slices[slice_name] = {
            "size": len(slice_recs),
            "metrics": metrics,
            "performance_tier": tier,
        }

    # 성능 순위로 정렬 (F1 기준)
    sorted_slices = sorted(
        slices.items(),
        key=lambda x: x[1]["metrics"]["f1"],
        reverse=True,
    )

    best_slices = [
        {"name": name, "f1": info["metrics"]["f1"], "size": info["size"]}
        for name, info in sorted_slices[:3]
    ]
    worst_slices = [
        {"name": name, "f1": info["metrics"]["f1"], "size": info["size"]}
        for name, info in sorted_slices[-3:]
    ]

    # 성능 격차 (최고 F1 - 최저 F1)
    if sorted_slices:
        best_f1 = sorted_slices[0][1]["metrics"]["f1"]
        worst_f1 = sorted_slices[-1][1]["metrics"]["f1"]
        performance_gap = round(best_f1 - worst_f1, 4)
    else:
        performance_gap = 0.0

    return {
        "total_records": len(records),
        "num_slices": len(slices),
        "slices": slices,
        "overall_metrics": overall_metrics,
        "best_slices": best_slices,
        "worst_slices": worst_slices,
        "performance_gap": performance_gap,
    }


# ---------------------------------------------------------------------------
# 다중 슬라이스 평가
# ---------------------------------------------------------------------------


def evaluate_multiple_slices(
    records: list[dict],
    slice_names: list[str],
    y_true_field: str = "label",
    y_pred_field: str = "prediction",
    text_field: str = "text",
    min_slice_size: int = 5,
) -> dict:
    """여러 슬라이스 함수로 차례로 평가한다.

    Args:
        records: 예측 결과를 포함한 레코드 리스트
        slice_names: 사용할 슬라이스 함수 이름 리스트
        y_true_field: 실제 라벨 필드 이름
        y_pred_field: 예측 라벨 필드 이름
        text_field: 텍스트 필드 이름
        min_slice_size: 최소 슬라이스 크기

    Returns:
        {
            "slice_results": {
                "language": {...},
                "label": {...},
                ...
            },
            "summary": {...}
        }
    """
    slice_results: dict[str, dict] = {}

    for slice_name in slice_names:
        if slice_name not in SLICE_FUNCTIONS:
            slice_results[slice_name] = {
                "error": f"알려지지 않은 슬라이스 함수: {slice_name}",
                "available": list(SLICE_FUNCTIONS.keys()),
            }
            continue

        slice_func = SLICE_FUNCTIONS[slice_name]
        result = evaluate_slices(
            records=records,
            slice_func=slice_func,
            y_true_field=y_true_field,
            y_pred_field=y_pred_field,
            text_field=text_field,
            min_slice_size=min_slice_size,
        )
        slice_results[slice_name] = result

    # 요약: 각 슬라이스 방식의 성능 격차
    summary = {}
    for name, result in slice_results.items():
        if "performance_gap" in result:
            summary[name] = {
                "num_slices": result["num_slices"],
                "performance_gap": result["performance_gap"],
                "overall_f1": result["overall_metrics"]["f1"],
                "has_poor_slices": any(
                    s["performance_tier"] == "poor" for s in result["slices"].values()
                ),
            }

    return {
        "slice_results": slice_results,
        "summary": summary,
    }


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def _parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="슬라이스 평가 (데이터 하위 그룹별 모델 성능 평가)"
    )
    parser.add_argument(
        "--predictions",
        type=str,
        required=True,
        help="예측 결과 JSONL 파일 경로 (각 레코드에 label과 prediction 필드 필요)",
    )
    parser.add_argument(
        "--slice",
        type=str,
        default="language",
        choices=list(SLICE_FUNCTIONS.keys()) + ["all"],
        help="사용할 슬라이스 함수 (기본: language, 'all'로 모든 함수 사용)",
    )
    parser.add_argument(
        "--output",
        type=str,
        default="slice_evaluation_report.json",
        help="평가 결과 출력 JSON 파일 경로",
    )
    parser.add_argument(
        "--y-true-field",
        type=str,
        default="label",
        help="실제 라벨 필드 이름 (기본: label)",
    )
    parser.add_argument(
        "--y-pred-field",
        type=str,
        default="prediction",
        help="예측 라벨 필드 이름 (기본: prediction)",
    )
    parser.add_argument(
        "--text-field",
        type=str,
        default="text",
        help="텍스트 필드 이름 (기본: text)",
    )
    parser.add_argument(
        "--min-slice-size",
        type=int,
        default=1,
        help="최소 슬라이스 크기 (기본: 1)",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = _parse_args(argv)

    predictions_path = Path(args.predictions)
    if not predictions_path.exists():
        print(f"오류: 예측 결과 파일이 존재하지 않습니다: {predictions_path}", file=sys.stderr)
        return 1

    records = _load_jsonl(predictions_path)
    if not records:
        print("오류: 예측 결과 파일에 유효한 레코드가 없습니다.", file=sys.stderr)
        return 1

    if args.slice == "all":
        slice_names = list(SLICE_FUNCTIONS.keys())
        result = evaluate_multiple_slices(
            records=records,
            slice_names=slice_names,
            y_true_field=args.y_true_field,
            y_pred_field=args.y_pred_field,
            text_field=args.text_field,
            min_slice_size=args.min_slice_size,
        )
    else:
        slice_func = SLICE_FUNCTIONS.get(args.slice)
        if slice_func is None:
            print(f"오류: 알려지지 않은 슬라이스 함수: {args.slice}", file=sys.stderr)
            print(f"사용 가능: {list(SLICE_FUNCTIONS.keys())}", file=sys.stderr)
            return 1
        result = evaluate_slices(
            records=records,
            slice_func=slice_func,
            y_true_field=args.y_true_field,
            y_pred_field=args.y_pred_field,
            text_field=args.text_field,
            min_slice_size=args.min_slice_size,
        )

    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8") as f:
        json.dump(result, f, ensure_ascii=False, indent=2)

    print("=" * 60)
    print("슬라이스 평가 결과")
    print("=" * 60)
    print(f"총 레코드 수: {len(records)}")
    print(f"슬라이스 함수: {args.slice}")

    if "summary" in result and result["summary"]:
        print()
        print("슬라이스 방식별 요약:")
        for name, summary in result["summary"].items():
            print(f"  [{name}]")
            print(f"    슬라이스 수: {summary['num_slices']}")
            print(f"    성능 격차: {summary['performance_gap']}")
            print(f"    전체 F1: {summary['overall_f1']}")
            print(f"    성능 저하 슬라이스 존재: {summary['has_poor_slices']}")

    if args.slice == "all" and "slice_results" in result:
        for name, slice_result in result["slice_results"].items():
            if "performance_gap" in slice_result:
                print()
                print(f"[{name}] 최악 슬라이스: {slice_result['worst_slices']}")
                print(f"[{name}] 최고 슬라이스: {slice_result['best_slices']}")
    elif "worst_slices" in result:
        print()
        print(f"최악 슬라이스: {result['worst_slices']}")
        print(f"최고 슬라이스: {result['best_slices']}")
        print(f"성능 격차: {result['performance_gap']}")

    print("=" * 60)
    print(f"보고서 저장: {output_path}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())

__all__ = [
    "evaluate_slices",
    "evaluate_multiple_slices",
    "SLICE_FUNCTIONS",
]
