#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
입력값 검증 유틸리티 테스트

SQL 인젝션, XSS, 경로 traversal, 입력 길이 제한 등
보안 관련 입력 검증 기능을 검증한다.
"""

from __future__ import annotations

import pytest

from brain_engine.input_validation import (
    MAX_TEXT_LENGTH,
    detect_path_traversal,
    detect_sql_injection,
    detect_xss,
    sanitize_html,
    strip_html_tags,
    validate_text_input,
)


# ---------------------------------------------------------------------------
# 길이 검증
# ---------------------------------------------------------------------------


def test_validate_text_input_min_length():
    """최소 길이 미만 입력은 거부되어야 한다."""
    with pytest.raises(ValueError, match="최소"):
        validate_text_input("", field_name="테스트", min_length=1)


def test_validate_text_input_max_length():
    """최대 길이 초과 입력은 거부되어야 한다."""
    long_text = "a" * (MAX_TEXT_LENGTH + 1)
    with pytest.raises(ValueError, match="최대"):
        validate_text_input(long_text, field_name="테스트")


def test_validate_text_input_valid():
    """유효한 입력은 정제되어 반환되어야 한다."""
    result = validate_text_input("안녕하세요", field_name="테스트")
    assert result == "안녕하세요"


# ---------------------------------------------------------------------------
# SQL 인젝션 탐지
# ---------------------------------------------------------------------------


def test_detect_sql_injection_select():
    """SELECT 키워드 기반 SQL 인젝션이 탐지되어야 한다."""
    result = detect_sql_injection("SELECT * FROM users")
    assert result is not None
    assert "SQL 인젝션" in result


def test_detect_sql_injection_drop():
    """DROP 키워드 기반 SQL 인젝션이 탐지되어야 한다."""
    result = detect_sql_injection("DROP TABLE users")
    assert result is not None
    assert "SQL 인젝션" in result


def test_detect_sql_injection_union():
    """UNION 기반 SQL 인젝션이 탐지되어야 한다."""
    result = detect_sql_injection("1 UNION SELECT 1,2,3")
    assert result is not None
    assert "SQL 인젝션" in result


def test_detect_sql_injection_comment():
    """SQL 주석 문자(--)가 탐지되어야 한다."""
    result = detect_sql_injection("1; --")
    assert result is not None
    assert "SQL 인젝션" in result


def test_detect_sql_injection_clean():
    """일반 텍스트는 SQL 인젝션으로 탐지되지 않아야 한다."""
    assert detect_sql_injection("안녕하세요 오늘 날씨가 좋습니다") is None


# ---------------------------------------------------------------------------
# XSS 탐지
# ---------------------------------------------------------------------------


def test_detect_xss_script_tag():
    """<script> 태그가 XSS로 탐지되어야 한다."""
    result = detect_xss("<script>alert('xss')</script>")
    assert result is not None
    assert "XSS" in result


def test_detect_xss_javascript_url():
    """javascript: URL이 XSS로 탐지되어야 한다."""
    result = detect_xss("javascript:alert(1)")
    assert result is not None
    assert "XSS" in result


def test_detect_xss_event_handler():
    """onclick 등 이벤트 핸들러가 XSS로 탐지되어야 한다."""
    result = detect_xss('<img onerror="alert(1)" src="x">')
    assert result is not None
    assert "XSS" in result


def test_detect_xss_clean():
    """일반 텍스트는 XSS로 탐지되지 않아야 한다."""
    assert detect_xss("안녕하세요 오늘 날씨가 좋습니다") is None


# ---------------------------------------------------------------------------
# 경로 traversal 탐지
# ---------------------------------------------------------------------------


def test_detect_path_traversal():
    """../ 패턴이 경로 traversal로 탐지되어야 한다."""
    result = detect_path_traversal("../../../etc/passwd")
    assert result is not None
    assert "경로 traversal" in result


def test_detect_path_traversal_clean():
    """일반 경로는 경로 traversal로 탐지되지 않아야 한다."""
    assert detect_path_traversal("/home/user/document.txt") is None


# ---------------------------------------------------------------------------
# HTML 정제
# ---------------------------------------------------------------------------


def test_sanitize_html():
    """HTML 특수 문자가 이스케이프되어야 한다."""
    result = sanitize_html('<script>alert("xss")</script>')
    assert "&lt;script&gt;" in result
    assert "&quot;xss&quot;" in result


def test_strip_html_tags():
    """HTML 태그가 제거되어야 한다."""
    result = strip_html_tags("<p>안녕하세요</p>")
    assert result == "안녕하세요"


# ---------------------------------------------------------------------------
# 통합 검증: SQL 인젝션
# ---------------------------------------------------------------------------


def test_validate_text_input_rejects_sql_injection():
    """SQL 인젝션 입력은 validate_text_input에서 거부되어야 한다."""
    with pytest.raises(ValueError, match="SQL 인젝션"):
        validate_text_input("SELECT * FROM users; --", field_name="입력")


def test_validate_text_input_rejects_xss():
    """XSS 입력은 validate_text_input에서 거부되어야 한다."""
    with pytest.raises(ValueError, match="XSS"):
        validate_text_input("<script>alert(1)</script>", field_name="입력")


def test_validate_text_input_rejects_path_traversal():
    """경로 traversal 입력은 validate_text_input에서 거부되어야 한다."""
    with pytest.raises(ValueError, match="경로 traversal"):
        validate_text_input("../../../etc/passwd", field_name="입력")


# ---------------------------------------------------------------------------
# 통합 검증: 정상 입력
# ---------------------------------------------------------------------------


def test_validate_text_input_korean():
    """한글 입력은 정상 처리되어야 한다."""
    result = validate_text_input("오늘 회의는 성공했다", field_name="입력")
    assert result == "오늘 회의는 성공했다"


def test_validate_text_input_html_escaped():
    """HTML 허용 안 함 시 특수 문자가 이스케이프되어야 한다."""
    result = validate_text_input("a < b & c", field_name="입력", allow_html=False)
    assert "&lt;" in result
    assert "&amp;" in result


def test_validate_text_input_html_allowed():
    """HTML 허용 시 특수 문자가 그대로 유지되어야 한다."""
    result = validate_text_input("a < b & c", field_name="입력", allow_html=True)
    assert "<" in result
    assert "&" in result


# ---------------------------------------------------------------------------
# 필드 이름 오류 메시지
# ---------------------------------------------------------------------------


def test_validate_text_input_field_name_in_error():
    """오류 메시지에 필드 이름이 포함되어야 한다."""
    with pytest.raises(ValueError, match="테스트 필드"):
        validate_text_input("", field_name="테스트 필드", min_length=1)
