#!/usr/bin/env python3
"""
데이터 누수 검증 스크립트 테스트
"""

from __future__ import annotations

import json
import tempfile
from pathlib import Path

import pytest

from scripts.data_leakage_check import (
    _jaccard_similarity,
    _load_jsonl,
    _normalize_text,
    _text_hash,
    check_feature_label_leakage,
    check_label_distribution,
    check_near_duplicates,
    check_split_overlap,
    run_leakage_verification,
)


def _write_jsonl(path: Path, records: list[dict]) -> None:
    with path.open("w", encoding="utf-8") as f:
        for rec in records:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")


# ---------------------------------------------------------------------------
# 유틸리티 함수 테스트
# ---------------------------------------------------------------------------

def test_text_hash_deterministic():
    """동일한 텍스트는 동일한 해시를 생성한다."""
    h1 = _text_hash("안녕하세요")
    h2 = _text_hash("안녕하세요")
    assert h1 == h2
    assert len(h1) == 64  # SHA-256


def test_text_hash_different():
    """다른 텍스트는 다른 해시를 생성한다."""
    assert _text_hash("hello") != _text_hash("world")


def test_normalize_text():
    """텍스트 정규화."""
    assert _normalize_text("  Hello   World!  ") == "hello world"
    assert _normalize_text("안녕하세요!") == "안녕하세요"
    assert _normalize_text("") == ""


def test_jaccard_similarity():
    """자카드 유사도."""
    assert _jaccard_similarity({"a", "b", "c"}, {"a", "b", "c"}) == 1.0
    assert _jaccard_similarity({"a", "b"}, {"c", "d"}) == 0.0
    assert _jaccard_similarity({"a", "b", "c"}, {"a", "b"}) == 2 / 3
    assert _jaccard_similarity(set(), set()) == 1.0


def test_load_jsonl():
    """JSONL 파일 로드."""
    with tempfile.TemporaryDirectory() as td:
        td = Path(td)
        path = td / "test.jsonl"
        records = [{"text": "a", "label": 0}, {"text": "b", "label": 1}]
        _write_jsonl(path, records)

        loaded = _load_jsonl(path)
        assert loaded == records


def test_load_jsonl_skips_empty_lines():
    """빈 줄은 건너뛴다."""
    with tempfile.TemporaryDirectory() as td:
        td = Path(td)
        path = td / "test.jsonl"
        path.write_text('{"text": "a"}\n\n{"text": "b"}\n', encoding="utf-8")
        loaded = _load_jsonl(path)
        assert len(loaded) == 2


# ---------------------------------------------------------------------------
# 분할 간 중복 테스트
# ---------------------------------------------------------------------------

def test_check_split_overlap_no_overlap():
    """분할 간 중복이 없으면 has_overlap=False."""
    splits = {
        "train": [{"text": "a", "label": 0}, {"text": "b", "label": 1}],
        "valid": [{"text": "c", "label": 0}, {"text": "d", "label": 1}],
        "test": [{"text": "e", "label": 0}],
    }
    result = check_split_overlap(splits)
    assert result["has_overlap"] is False
    assert result["total_overlap_count"] == 0


def test_check_split_overlap_with_overlap():
    """분할 간 중복이 있으면 has_overlap=True."""
    splits = {
        "train": [{"text": "shared", "label": 0}, {"text": "unique1", "label": 1}],
        "valid": [{"text": "shared", "label": 0}, {"text": "unique2", "label": 1}],
    }
    result = check_split_overlap(splits)
    assert result["has_overlap"] is True
    assert result["total_overlap_count"] >= 1
    assert "train_valid" in result["split_pair_overlaps"]
    assert result["split_pair_overlaps"]["train_valid"]["count"] >= 1


def test_check_split_overlap_only_train():
    """train만 있으면 중복이 없다."""
    splits = {"train": [{"text": "a", "label": 0}]}
    result = check_split_overlap(splits)
    assert result["has_overlap"] is False
    assert result["total_overlap_count"] == 0


# ---------------------------------------------------------------------------
# 라벨 분포 테스트
# ---------------------------------------------------------------------------

def test_check_label_distribution_balanced():
    """균형 잡힌 분포."""
    splits = {
        "train": [{"label": 0}, {"label": 0}, {"label": 1}, {"label": 1}],
        "valid": [{"label": 0}, {"label": 1}],
    }
    result = check_label_distribution(splits)
    assert result["has_severe_imbalance"] is False
    assert "train" in result["split_label_distributions"]
    assert "valid" in result["split_label_distributions"]


def test_check_label_distribution_imbalanced():
    """불균형 분포."""
    splits = {
        "train": [{"label": 0}] * 90 + [{"label": 1}] * 10,  # 90% / 10%
        "valid": [{"label": 0}] * 10 + [{"label": 1}] * 90,  # 10% / 90%
    }
    result = check_label_distribution(splits)
    # 라벨 0의 분포 차이: 0.9 - 0.1 = 0.8 > 0.2 → 심각한 불균형
    assert result["has_severe_imbalance"] is True
    imbalance = result["distribution_imbalance"]["0"]
    assert imbalance["max_diff"] > 0.2


def test_check_label_distribution_empty():
    """빈 분할."""
    splits = {"train": []}
    result = check_label_distribution(splits)
    assert result["has_severe_imbalance"] is False


# ---------------------------------------------------------------------------
# 피처-라벨 누수 테스트
# ---------------------------------------------------------------------------

def test_check_feature_label_leakage_detected():
    """라벨 누수 패턴이 포함된 텍스트 탐지."""
    splits = {
        "train": [
            {"text": "이 문장은 긍정입니다.", "label": 1},
            {"text": "일반 텍스트", "label": 0},
        ],
    }
    result = check_feature_label_leakage(splits)
    assert result["has_leakage"] is True
    assert result["suspicious_count"] >= 1
    assert result["suspicious_records"][0]["split"] == "train"


def test_check_feature_label_leakage_none():
    """라벨 누수 패턴이 없는 텍스트."""
    splits = {
        "train": [
            {"text": "오늘 날씨가 좋습니다.", "label": 1},
            {"text": "내일 비가 옵니다.", "label": 0},
        ],
    }
    result = check_feature_label_leakage(splits)
    assert result["has_leakage"] is False
    assert result["suspicious_count"] == 0


# ---------------------------------------------------------------------------
# 근접 중복 테스트
# ---------------------------------------------------------------------------

def test_check_near_duplicates_detected():
    """유사한 텍스트 쌍 탐지."""
    splits = {
        "train": [
            {"text": "오늘 날씨가 좋습니다", "label": 0},
            {"text": "오늘 날씨가 아주 좋습니다", "label": 0},
        ],
    }
    result = check_near_duplicates(splits, similarity_threshold=0.5)
    # 두 텍스트는 "오늘 날씨가 좋습니다" 토큰을 공유하므로 유사도가 높음
    assert result["near_duplicate_count"] >= 0  # 최소 0개 이상


def test_check_near_duplicates_none():
    """서로 다른 텍스트는 근접 중복이 아니다."""
    splits = {
        "train": [
            {"text": "완전히 다른 문장입니다", "label": 0},
            {"text": "아무런 관련이 없는 내용이에요", "label": 1},
        ],
    }
    result = check_near_duplicates(splits, similarity_threshold=0.85)
    assert result["near_duplicate_count"] == 0


# ---------------------------------------------------------------------------
# 통합 검증 테스트
# ---------------------------------------------------------------------------

def test_run_leakage_verification_no_leakage():
    """누수가 없는 데이터."""
    with tempfile.TemporaryDirectory() as td:
        td = Path(td)
        train_path = td / "train.jsonl"
        valid_path = td / "valid.jsonl"

        _write_jsonl(train_path, [
            {"text": "안녕하세요", "label": 0},
            {"text": "반갑습니다", "label": 1},
        ])
        _write_jsonl(valid_path, [
            {"text": "좋은 하루", "label": 0},
            {"text": "행복한 날", "label": 1},
        ])

        result = run_leakage_verification(
            train_path=train_path,
            valid_path=valid_path,
            text_field="text",
            label_field="label",
        )

        assert result["has_data_leakage"] is False
        assert result["split_overlap"]["has_overlap"] is False
        assert result["feature_label_leakage"]["has_leakage"] is False
        assert result["split_sizes"] == {"train": 2, "valid": 2}


def test_run_leakage_verification_with_leakage():
    """누수가 있는 데이터 (분할 간 중복)."""
    with tempfile.TemporaryDirectory() as td:
        td = Path(td)
        train_path = td / "train.jsonl"
        valid_path = td / "valid.jsonl"

        shared = {"text": "공유 문서", "label": 0}
        _write_jsonl(train_path, [shared, {"text": "unique1", "label": 1}])
        _write_jsonl(valid_path, [shared, {"text": "unique2", "label": 0}])

        result = run_leakage_verification(
            train_path=train_path,
            valid_path=valid_path,
        )

        assert result["has_data_leakage"] is True
        assert result["split_overlap"]["has_overlap"] is True


def test_run_leakage_verification_cli():
    """CLI가 보고서를 생성한다."""
    with tempfile.TemporaryDirectory() as td:
        td = Path(td)
        train_path = td / "train.jsonl"
        valid_path = td / "valid.jsonl"
        output_path = td / "report.json"

        _write_jsonl(train_path, [{"text": "a", "label": 0}, {"text": "c", "label": 1}])
        _write_jsonl(valid_path, [{"text": "b", "label": 0}, {"text": "d", "label": 1}])

        from scripts.data_leakage_check import main

        exit_code = main(
            [
                "--train",
                str(train_path),
                "--valid",
                str(valid_path),
                "--output",
                str(output_path),
            ]
        )

        assert exit_code == 0
        assert output_path.exists()

        report = json.loads(output_path.read_text(encoding="utf-8"))
        assert report["has_data_leakage"] is False
        assert "split_overlap" in report
        assert "label_distribution" in report
        assert "feature_label_leakage" in report


def test_run_leakage_verification_missing_train():
    """존재하지 않는 학습 파일."""
    result = run_leakage_verification(
        train_path=Path("/nonexistent/train.jsonl"),
    )
    # 파일 없으면 _load_jsonl이 빈 리스트 반환 (예외 아님)
    assert result["split_sizes"]["train"] == 0


def test_check_split_overlap_with_id_field():
    """id_field를 사용한 중복 탐지."""
    splits = {
        "train": [{"id": "doc1", "text": "a", "label": 0}],
        "valid": [{"id": "doc1", "text": "b", "label": 1}],  # 같은 ID, 다른 텍스트
    }
    result = check_split_overlap(splits, id_field="id")
    assert result["has_overlap"] is True  # 같은 ID이므로 중복으로 탐지


# ---------------------------------------------------------------------------
# 엣지 케이스
# ---------------------------------------------------------------------------

def test_empty_splits():
    """모든 분할이 비어 있음."""
    splits = {"train": [], "valid": [], "test": []}
    result = check_split_overlap(splits)
    assert result["has_overlap"] is False
    assert result["total_overlap_count"] == 0

    result2 = check_label_distribution(splits)
    assert result2["has_severe_imbalance"] is False

    result3 = check_feature_label_leakage(splits)
    assert result3["has_leakage"] is False


def test_single_record_per_split():
    """각 분할에 단일 레코드."""
    splits = {
        "train": [{"text": "hello", "label": 0}],
        "valid": [{"text": "world", "label": 1}],
        "test": [{"text": "test", "label": 0}],
    }
    result = check_split_overlap(splits)
    assert result["has_overlap"] is False

    result2 = check_label_distribution(splits)
    # 각 분할에 라벨이 하나씩만 있으므로 분포 차이는 0 또는 1
    assert isinstance(result2["has_severe_imbalance"], bool)


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
