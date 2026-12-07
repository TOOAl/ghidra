#!/usr/bin/env python3
"""
라벨 오류 탐지 스크립트 테스트
"""

from __future__ import annotations

import json
import tempfile
from pathlib import Path

import pytest

from scripts.label_error_detection import (
    _HAS_CLEANLAB,
    _fallback_find_label_issues,
    find_label_errors,
)


def test_fallback_find_label_issues_basic():
    """폴백 모드: pred != label AND max_prob <= threshold 인 샘플을 오류 후보로 표시."""
    labels = [0, 1, 0, 1]
    probs = [
        [0.9, 0.1],   # pred=0==label=0 → 아님
        [0.5, 0.5],   # pred=0!=label=1, max=0.5 <= 0.5 → 오류 후보 (인덱스 1)
        [0.4, 0.6],   # pred=1!=label=0, max=0.6 > 0.5 → 아님 (높은 신뢰도로 틀림)
        [0.3, 0.7],   # pred=1==label=1 → 아님 (예측이 맞음)
    ]
    issues = _fallback_find_label_issues(labels, probs, threshold=0.5)
    assert issues == [1]


def test_fallback_find_label_issues_no_errors():
    """모든 예측이 맞거나 신뢰도가 높으면 오류 후보 없음."""
    labels = [0, 1, 0, 1]
    probs = [
        [0.9, 0.1],   # pred=0==label=0 → 아님
        [0.8, 0.2],   # pred=0!=label=1, max=0.8 > 0.5 → 아님 (높은 신뢰도)
        [0.1, 0.9],   # pred=1==label=1 → 아님
        [0.2, 0.8],   # pred=1==label=1 → 아님
    ]
    issues = _fallback_find_label_issues(labels, probs, threshold=0.5)
    assert issues == []


def test_fallback_find_label_issues_threshold():
    """임계값이 높으면 더 적은 샘플만 오류 후보 (max_prob <= threshold 조건)."""
    labels = [1, 1, 1]
    probs = [
        [0.5, 0.5],   # pred=0!=label=1, max=0.5 <= 0.5 → 오류 후보
        [0.6, 0.4],   # pred=0!=label=1, max=0.6 > 0.5 → 아님
        [0.7, 0.3],   # pred=0!=label=1, max=0.7 > 0.5 → 아님
    ]
    issues = _fallback_find_label_issues(labels, probs, threshold=0.5)
    assert issues == [0]

    # threshold를 0.7로 높이면 인덱스 1, 2도 포함
    issues_high = _fallback_find_label_issues(labels, probs, threshold=0.7)
    assert set(issues_high) == {0, 1, 2}


def test_find_label_errors_fallback_method():
    """cleanlab 미사용 시 fallback 메서드 반환."""
    labels = [0, 1, 0]
    probs = [
        [0.9, 0.1],   # pred=0==label=0 → 아님
        [0.5, 0.5],   # pred=0!=label=1, max=0.5 <= 0.5 → 오류 후보 (인덱스 1)
        [0.45, 0.55], # pred=1==label=0 → 아님 (예측이 맞음)
    ]
    result = find_label_errors(labels, probs, threshold=0.5, use_cleanlab=False)
    assert result["method"] == "fallback"
    assert result["total_samples"] == 3
    assert result["label_error_count"] == 1
    assert result["label_error_indices"] == [1]


def test_find_label_errors_cleanlab_method():
    """cleanlab이 설치되어 있으면 cleanlab 메서드 사용."""
    if not _HAS_CLEANLAB:
        pytest.skip("cleanlab이 설치되지 않음")

    labels = [0, 1, 0, 1]
    probs = [
        [0.9, 0.1],
        [0.8, 0.2],
        [0.4, 0.6],
        [0.1, 0.9],
    ]
    result = find_label_errors(labels, probs, threshold=0.5, use_cleanlab=True)
    assert result["method"] == "cleanlab"
    assert result["total_samples"] == 4
    assert isinstance(result["label_error_indices"], list)
    assert isinstance(result["label_error_count"], int)


def test_find_label_errors_empty_input():
    """빈 입력 처리."""
    result = find_label_errors([], [], threshold=0.5, use_cleanlab=False)
    assert result["total_samples"] == 0
    assert result["label_error_count"] == 0
    assert result["label_error_indices"] == []


def test_find_label_errors_single_sample():
    """단일 샘플 처리."""
    labels = [0]
    probs = [[0.9, 0.1]]
    result = find_label_errors(labels, probs, threshold=0.5, use_cleanlab=False)
    assert result["total_samples"] == 1
    assert result["label_error_count"] == 0


def test_find_label_errors_all_errors():
    """모든 샘플이 라벨 오류 후보인 경우 (label=1, pred=0, max_prob=0.5)."""
    labels = [1, 1, 1]
    probs = [
        [0.5, 0.5],   # pred=0!=label=1, max=0.5 <= 0.5 → 오류 후보
        [0.5, 0.5],   # pred=0!=label=1, max=0.5 <= 0.5 → 오류 후보
        [0.5, 0.5],   # pred=0!=label=1, max=0.5 <= 0.5 → 오류 후보
    ]
    result = find_label_errors(labels, probs, threshold=0.5, use_cleanlab=False)
    assert result["label_error_count"] == 3
    assert result["label_error_indices"] == [0, 1, 2]


def test_cli_writes_report():
    """CLI가 보고서 JSON 파일을 생성한다."""
    labels = [0, 1, 0, 1]
    probs = [
        [0.9, 0.1],
        [0.5, 0.5],
        [0.4, 0.6],
        [0.3, 0.7],
    ]

    with tempfile.TemporaryDirectory() as td:
        td = Path(td)
        labels_path = td / "labels.json"
        probs_path = td / "probs.json"
        output_path = td / "report.json"

        labels_path.write_text(json.dumps(labels), encoding="utf-8")
        probs_path.write_text(json.dumps(probs), encoding="utf-8")

        from scripts.label_error_detection import main

        exit_code = main(
            [
                "--labels",
                str(labels_path),
                "--probs",
                str(probs_path),
                "--output",
                str(output_path),
                "--no-cleanlab",
            ]
        )

        assert exit_code == 0
        assert output_path.exists()

        report = json.loads(output_path.read_text(encoding="utf-8"))
        assert report["method"] == "fallback"
        assert report["total_samples"] == 4
        assert "label_error_indices" in report
        assert "label_error_count" in report


def test_has_cleanlab_flag():
    """_HAS_CLEANLAB 플래그가 설치 상태를 반영한다."""
    assert isinstance(_HAS_CLEANLAB, bool)
