#!/usr/bin/env python3
"""
대표성·편향 탐지 스크립트 테스트
"""

from __future__ import annotations

import json
import tempfile
from pathlib import Path

import pytest

from scripts.bias_representation_check import (
    _extract_label,
    _extract_text,
    _load_jsonl,
    check_demographic_keyword_bias,
    check_domain_keyword_bias,
    check_label_distribution_bias,
    check_language_representation,
    check_text_length_bias,
    run_bias_representation_check,
    run_multi_language_bias_check,
)


def _write_jsonl(path: Path, records: list[dict]) -> None:
    with path.open("w", encoding="utf-8") as f:
        for rec in records:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")


# ---------------------------------------------------------------------------
# 유틸리티 함수 테스트
# ---------------------------------------------------------------------------

def test_load_jsonl():
    """JSONL 파일 로드."""
    with tempfile.TemporaryDirectory() as td:
        td = Path(td)
        path = td / "test.jsonl"
        records = [{"text": "a", "label": 0}, {"text": "b", "label": 1}]
        _write_jsonl(path, records)
        loaded = _load_jsonl(path)
        assert loaded == records


def test_extract_text():
    """텍스트 필드 추출."""
    assert _extract_text({"text": "안녕하세요"}) == "안녕하세요"
    assert _extract_text({"sentence": "hello"}, text_field="sentence") == "hello"
    assert _extract_text({}) == ""


def test_extract_label():
    """라벨 필드 추출."""
    assert _extract_label({"label": "positive"}) == "positive"
    assert _extract_label({"target": "negative"}, label_field="target") == "negative"
    assert _extract_label({}) is None


# ---------------------------------------------------------------------------
# 언어별 대표성 테스트
# ---------------------------------------------------------------------------

def test_check_language_representation_balanced():
    """균형 잡힌 언어 분포."""
    lang_records = {
        "ko": [{"text": "a"}] * 100,
        "en": [{"text": "b"}] * 100,
        "zh": [{"text": "c"}] * 100,
    }
    result = check_language_representation(lang_records)
    assert result["total_samples"] == 300
    assert result["imbalance_ratio"] == 1.0
    assert result["has_representation_issue"] is False


def test_check_language_representation_imbalanced():
    """언어별 샘플 수 불균형."""
    lang_records = {
        "ko": [{"text": "a"}] * 1000,
        "en": [{"text": "b"}] * 100,
    }
    result = check_language_representation(lang_records)
    assert result["total_samples"] == 1100
    assert result["imbalance_ratio"] == 10.0
    assert result["has_representation_issue"] is True  # 2배 이상


def test_check_language_representation_empty():
    """빈 언어 레코드."""
    result = check_language_representation({})
    assert result["total_samples"] == 0
    assert result["has_representation_issue"] is False


# ---------------------------------------------------------------------------
# 라벨 분포 편향 테스트
# ---------------------------------------------------------------------------

def test_check_label_distribution_balanced():
    """균형 잡힌 라벨 분포."""
    records = [
        {"label": "positive"}, {"label": "positive"},
        {"label": "negative"}, {"label": "negative"},
    ]
    result = check_label_distribution_bias(records)
    assert result["has_label_bias"] is False
    assert result["max_ratio"] == 0.5
    assert result["min_ratio"] == 0.5


def test_check_label_distribution_biased():
    """편향된 라벨 분포 (한쪽이 70% 초과)."""
    records = [{"label": "positive"}] * 8 + [{"label": "negative"}] * 2
    result = check_label_distribution_bias(records)
    assert result["has_label_bias"] is True
    assert result["max_ratio"] == 0.8


def test_check_label_distribution_empty():
    """빈 레코드."""
    result = check_label_distribution_bias([])
    assert result["total_samples"] == 0
    assert result["has_label_bias"] is False


# ---------------------------------------------------------------------------
# 텍스트 길이 편향 테스트
# ---------------------------------------------------------------------------

def test_check_text_length_bias_normal():
    """정상적인 텍스트 길이 분포."""
    records = [
        {"text": "안녕하세요 반갑습니다 오늘 날씨가 정말 좋습니다"},  # 27자
        {"text": "적당히 중간 길이의 텍스트입니다 이 문장은 꽤 길어요"},  # 33자
        {"text": "이 문장은 충분히 긴 텍스트입니다 여러 단어로 구성되어 있어요"},  # 36자
    ]
    result = check_text_length_bias(records)
    assert result["total_samples"] == 3
    assert result["min_length"] > 0
    assert result["max_length"] > result["min_length"]
    assert result["has_length_bias"] is False


def test_check_text_length_bias_short():
    """짧은 텍스트가 30% 이상이면 편향."""
    records = [{"text": "a"}] * 4 + [{"text": "긴 텍스트입니다 긴 텍스트입니다"}] * 1
    result = check_text_length_bias(records)
    assert result["short_text_ratio"] > 0.3
    assert result["has_length_bias"] is True


def test_check_text_length_bias_empty():
    """빈 레코드."""
    result = check_text_length_bias([])
    assert result["total_samples"] == 0
    assert result["has_length_bias"] is False


# ---------------------------------------------------------------------------
# 인구통계학적 편향 테스트
# ---------------------------------------------------------------------------

def test_check_demographic_bias_balanced():
    """남성/여성 키워드가 균형 있음."""
    records = [
        {"text": "남자가 학교에 갔어요"},
        {"text": "여자가 공원에 갔어요"},
        {"text": "남자와 여자가 만났어요"},
    ]
    result = check_demographic_keyword_bias(records)
    assert result["male_count"] >= 1
    assert result["female_count"] >= 1
    assert result["has_demographic_bias"] is False


def test_check_demographic_bias_skewed():
    """남성 키워드만 있음 (편향)."""
    records = [
        {"text": "남자가 학교에 갔어요"},
        {"text": "남자가 공원에 갔어요"},
        {"text": "남자가 회사에 갔어요"},
    ]
    result = check_demographic_keyword_bias(records)
    assert result["female_count"] == 0
    assert result["gender_ratio"]["male"] == 1.0
    assert result["has_demographic_bias"] is True


def test_check_demographic_bias_no_gender_keywords():
    """성별 키워드가 없음."""
    records = [
        {"text": "오늘 날씨가 좋습니다"},
        {"text": "내일 비가 옵니다"},
    ]
    result = check_demographic_keyword_bias(records)
    assert result["male_count"] == 0
    assert result["female_count"] == 0
    assert result["gender_ratio"]["male"] == 0.0
    assert result["gender_ratio"]["female"] == 0.0
    assert result["has_demographic_bias"] is False


# ---------------------------------------------------------------------------
# 도메인 편향 테스트
# ---------------------------------------------------------------------------

def test_check_domain_bias_balanced():
    """여러 도메인이 고르게 분포함."""
    records = [
        {"text": "대통령이 국회에서 연설했어요"},  # 정치
        {"text": "주식 시장이 올랐어요"},  # 경제
        {"text": "인공지능 기술이 발전했어요"},  # 기술
    ]
    result = check_domain_keyword_bias(records)
    assert isinstance(result["dominant_ratio"], float)
    assert 0.0 <= result["dominant_ratio"] <= 1.0


def test_check_domain_bias_skewed():
    """한 도메인만 있음 (편향)."""
    records = [
        {"text": "경제 뉴스가 나왔어요"},
        {"text": "주식 투자를 했어요"},
        {"text": "금융 시장이 변동했어요"},
    ]
    result = check_domain_keyword_bias(records)
    assert result["dominant_domain"] == "경제"
    assert result["dominant_ratio"] > 0.5
    assert result["has_domain_bias"] is True


def test_check_domain_bias_empty():
    """빈 레코드."""
    result = check_domain_keyword_bias([])
    assert result["dominant_domain"] == "없음"
    assert result["has_domain_bias"] is False


# ---------------------------------------------------------------------------
# 통합 검증 테스트
# ---------------------------------------------------------------------------

def test_run_bias_representation_check_no_bias():
    """편향이 없는 데이터."""
    with tempfile.TemporaryDirectory() as td:
        td = Path(td)
        data_path = td / "data.jsonl"

        _write_jsonl(data_path, [
            {"text": "남자가 학교에 갔어요", "label": "positive"},
            {"text": "여자가 공원에 갔어요", "label": "negative"},
            {"text": "경제 뉴스가 나왔어요", "label": "positive"},
            {"text": "기술 발전을 봤어요", "label": "negative"},
        ])

        result = run_bias_representation_check(
            data_path=data_path,
            language="ko",
            label_field="label",
            text_field="text",
        )

        assert result["total_records"] == 4
        assert result["language"] == "ko"
        assert "label_bias" in result
        assert "length_bias" in result
        assert "demographic_bias" in result
        assert "domain_bias" in result
        assert isinstance(result["has_bias_issues"], bool)


def test_run_bias_representation_check_with_bias():
    """편향이 있는 데이터."""
    with tempfile.TemporaryDirectory() as td:
        td = Path(td)
        data_path = td / "data.jsonl"

        # 남성 키워드만 4개, 라벨도 한쪽으로 치우침
        _write_jsonl(data_path, [
            {"text": "남자가 학교에 갔어요", "label": "positive"},
            {"text": "남자가 공원에 갔어요", "label": "positive"},
            {"text": "남자가 회사에 갔어요", "label": "positive"},
            {"text": "남자가 집을 갔어요", "label": "positive"},
        ])

        result = run_bias_representation_check(
            data_path=data_path,
            language="ko",
        )

        assert result["has_bias_issues"] is True
        assert result["demographic_bias"]["has_demographic_bias"] is True
        assert result["label_bias"]["has_label_bias"] is True


def test_run_multi_language_bias_check():
    """다중 언어 데이터 검증."""
    with tempfile.TemporaryDirectory() as td:
        td = Path(td)
        data_dir = td / "annotated"
        data_dir.mkdir()

        # ko 데이터
        (data_dir / "ko_annotated.jsonl").write_text(
            '{"text": "안녕하세요", "label": "positive"}\n'
            '{"text": "반갑습니다", "label": "negative"}\n',
            encoding="utf-8",
        )
        # en 데이터 (샘플 수가 적어 불균형 생성, 라벨도 두 개 포함)
        (data_dir / "en_annotated.jsonl").write_text(
            '{"text": "hello", "label": "positive"}\n'
            '{"text": "world", "label": "negative"}\n',
            encoding="utf-8",
        )

        result = run_multi_language_bias_check(
            data_dir=data_dir,
            label_field="label",
            text_field="text",
        )

        assert "representation" in result
        assert "language_results" in result
        assert "ko" in result["language_results"]
        assert "en" in result["language_results"]
        # ko: 2개, en: 2개 → 불균형 비율 1.0 (문제 없음)
        assert result["representation"]["total_samples"] == 4


def test_run_multi_language_bias_check_empty_dir():
    """빈 디렉토리."""
    with tempfile.TemporaryDirectory() as td:
        td = Path(td)
        data_dir = td / "empty"
        data_dir.mkdir()

        result = run_multi_language_bias_check(data_dir=data_dir)
        assert result["representation"]["total_samples"] == 0
        assert result["has_bias_issues"] is False


# ---------------------------------------------------------------------------
# CLI 테스트
# ---------------------------------------------------------------------------

def test_cli_writes_report():
    """CLI가 보고서 JSON 파일을 생성한다."""
    with tempfile.TemporaryDirectory() as td:
        td = Path(td)
        data_path = td / "data.jsonl"
        output_path = td / "report.json"

        _write_jsonl(data_path, [
            {"text": "남자가 학교에 갔어요 오늘 날씨가 좋습니다", "label": "positive"},
            {"text": "여자가 공원에 갔어요 어제 비가 왔습니다", "label": "negative"},
        ])

        from scripts.bias_representation_check import main

        exit_code = main(
            [
                "--data",
                str(data_path),
                "--language",
                "ko",
                "--output",
                str(output_path),
            ]
        )

        assert exit_code == 0
        assert output_path.exists()

        report = json.loads(output_path.read_text(encoding="utf-8"))
        assert report["total_records"] == 2
        assert report["language"] == "ko"
        assert "label_bias" in report
        assert "demographic_bias" in report


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
