#!/usr/bin/env python3
"""
라벨 오류 탐지 스크립트 (Label Error Detection)

cleanlab의 Confident Learning 기법을 활용하여 학습 데이터의 라벨 오류를 탐지한다.
순수 Python 인터페이스를 제공하며, cleanlab이 설치되지 않은 경우 폴백 모드로 동작한다.

사용 예:
    python scripts/label_error_detection.py --labels labels.npy --probs probs.npy --output report.json
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

# ---------------------------------------------------------------------------
# cleanlab 선택적 임포트 (설치되지 않으면 폴백 모드)
# ---------------------------------------------------------------------------

try:
    import numpy as np
    from cleanlab.filter import find_label_issues

    _HAS_CLEANLAB = True
except ImportError:  # pragma: no cover - cleanlab 미설치 환경
    _HAS_CLEANLAB = False
    np = None  # type: ignore[assignment]


# ---------------------------------------------------------------------------
# 폴백 구현: 순수 Python 기반 신뢰도 임계값 라벨 오류 탐지
# ---------------------------------------------------------------------------


def _fallback_find_label_issues(
    labels: list[int],
    pred_probs: list[list[float]],
    threshold: float = 0.5,
) -> list[int]:
    """cleanlab 없이도 동작하는 간단한 라벨 오류 탐지.

    예측 확률이 가장 높은 클래스와 실제 라벨이 다르면서,
    최대 확률이 threshold 이하인 샘플을 라벨 오류 후보로 표시한다.
    """
    issues: list[int] = []
    for i, (label, probs) in enumerate(zip(labels, pred_probs, strict=False)):
        if not probs:
            continue
        max_prob = max(probs)
        pred_class = int(probs.index(max_prob))
        if pred_class != label and max_prob <= threshold:
            issues.append(i)
    return issues


# ---------------------------------------------------------------------------
# 메인 탐지 함수
# ---------------------------------------------------------------------------


def find_label_errors(
    labels: list[int],
    pred_probs: list[list[float]],
    threshold: float = 0.5,
    use_cleanlab: bool = True,
) -> dict:
    """라벨 오류 후보 샘플 인덱스를 반환한다.

    Args:
        labels: 실제 라벨 리스트 (정수 클래스 ID)
        pred_probs: 모델 예측 확률 리스트 (각 샘플당 클래스별 확률)
        threshold: 신뢰도 임계값 (이하이면 오류 후보로 표시)
        use_cleanlab: cleanlab 사용 여부 (설치되어 있으면 우선 사용)

    Returns:
        {
            "label_error_indices": [int, ...],
            "label_error_count": int,
            "total_samples": int,
            "method": "cleanlab" | "fallback",
            "threshold": float,
        }
    """
    if use_cleanlab and _HAS_CLEANLAB and np is not None:
        try:
            labels_arr = np.asarray(labels)
            probs_arr = np.asarray(pred_probs)
            issue_mask = find_label_issues(
                labels=labels_arr,
                pred_probs=probs_arr,
            )
            indices = [i for i, is_issue in enumerate(issue_mask) if is_issue]
            return {
                "label_error_indices": indices,
                "label_error_count": len(indices),
                "total_samples": len(labels),
                "method": "cleanlab",
                "threshold": threshold,
            }
        except Exception:  # cleanlab 실패 시 폴백
            pass

    indices = _fallback_find_label_issues(labels, pred_probs, threshold=threshold)
    return {
        "label_error_indices": indices,
        "label_error_count": len(indices),
        "total_samples": len(labels),
        "method": "fallback",
        "threshold": threshold,
    }


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def _parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="라벨 오류 탐지 (cleanlab Confident Learning 기반)"
    )
    parser.add_argument(
        "--labels",
        type=str,
        required=True,
        help="실제 라벨 JSON 파일 경로 (리스트 형태)",
    )
    parser.add_argument(
        "--probs",
        type=str,
        required=True,
        help="예측 확률 JSON 파일 경로 (리스트 형태)",
    )
    parser.add_argument(
        "--output",
        type=str,
        default="label_error_report.json",
        help="탐지 결과 출력 JSON 파일 경로",
    )
    parser.add_argument(
        "--threshold",
        type=float,
        default=0.5,
        help="폴백 모드 신뢰도 임계값 (기본 0.5)",
    )
    parser.add_argument(
        "--no-cleanlab",
        action="store_true",
        help="cleanlab 미사용 (폴백 모드 강제)",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = _parse_args(argv)

    labels_path = Path(args.labels)
    probs_path = Path(args.probs)
    output_path = Path(args.output)

    if not labels_path.exists():
        print(f"오류: 라벨 파일이 존재하지 않습니다: {labels_path}", file=sys.stderr)
        return 1
    if not probs_path.exists():
        print(f"오류: 확률 파일이 존재하지 않습니다: {probs_path}", file=sys.stderr)
        return 1

    labels = json.loads(labels_path.read_text(encoding="utf-8"))
    pred_probs = json.loads(probs_path.read_text(encoding="utf-8"))

    result = find_label_errors(
        labels=labels,
        pred_probs=pred_probs,
        threshold=args.threshold,
        use_cleanlab=not args.no_cleanlab,
    )

    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(
        json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    print(f"라벨 오류 탐지 완료: {result['label_error_count']}개 오류 후보 발견")
    print(f"  방법: {result['method']}")
    print(f"  전체 샘플: {result['total_samples']}")
    print(f"  보고서: {output_path}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())

__all__ = ["find_label_errors", "find_label_issues", "_HAS_CLEANLAB"]
