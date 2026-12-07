#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
입력값 검증 및 정제 유틸리티 (Input Validation & Sanitization)

SQL 인젝션, XSS, 경로 traversal, 과도한 입력 길이 등
공격 벡터로부터 API 엔드포인트를 보호한다.

순수 Python 표준 라이브러리만 사용한다.
"""

from __future__ import annotations

import html
import re
from typing import Optional


# ---------------------------------------------------------------------------
# 상수
# ---------------------------------------------------------------------------

MAX_TEXT_LENGTH = 2000  # 단일 텍스트 필드 최대 길이
MAX_PROBLEM_TEXT_LENGTH = 5000  # 문제 텍스트 최대 길이
MIN_TEXT_LENGTH = 1  # 최소 텍스트 길이

# SQL 인젝션 위험 패턴 (기본 키워드 기반)
_SQL_INJECTION_PATTERNS = [
    re.compile(r"(\b(SELECT|INSERT|UPDATE|DELETE|DROP|ALTER|CREATE|EXEC|EXECUTE)\b)", re.IGNORECASE),
    re.compile(r"(\b(UNION|OR|AND)\b\s+\d+\s*=\s*\d+)", re.IGNORECASE),
    re.compile(r"(--|#|/\*|\*/)", re.IGNORECASE),
    re.compile(r"(\b(CHAR|NVARCHAR|VARCHAR|CAST|CONVERT)\s*\()", re.IGNORECASE),
    re.compile(r"(@@|char\s*\()", re.IGNORECASE),
]

# XSS 위험 패턴 (스크립트 태그, 이벤트 핸들러, javascript: 등)
_XSS_PATTERNS = [
    re.compile(r"<script\b[^<]*>.*?</script>", re.IGNORECASE | re.DOTALL),
    re.compile(r"<iframe\b[^<]*>.*?</iframe>", re.IGNORECASE | re.DOTALL),
    re.compile(r"javascript\s*:", re.IGNORECASE),
    re.compile(r"vbscript\s*:", re.IGNORECASE),
    re.compile(r"on\w+\s*=", re.IGNORECASE),  # onclick=, onerror= 등
    re.compile(r"<[^>]+on\w+\s*=", re.IGNORECASE),
    re.compile(r"expression\s*\(", re.IGNORECASE),
]

# 경로 traversal 패턴
_PATH_TRAVERSAL_PATTERNS = [
    re.compile(r"\.\.[/\\]"),
    re.compile(r"(%2e%2e|%2e%2f|%5c%5c)", re.IGNORECASE),
]


class InputValidationError(ValueError):
    """입력 검증 실패 예외."""


# ---------------------------------------------------------------------------
# 정제 함수
# ---------------------------------------------------------------------------


def sanitize_html(text: str) -> str:
    """HTML 특수 문자를 이스케이프하여 XSS를 방지한다.

    Args:
        text: 정제할 텍스트

    Returns:
        이스케이프된 텍스트
    """
    return html.escape(text, quote=True)


def strip_html_tags(text: str) -> str:
    """HTML 태그를 제거한다.

    Args:
        text: 태그를 제거할 텍스트

    Returns:
        태그가 제거된 텍스트
    """
    return re.sub(r"<[^>]+>", "", text)


# ---------------------------------------------------------------------------
# 탐지 함수
# ---------------------------------------------------------------------------


def detect_sql_injection(text: str) -> Optional[str]:
    """SQL 인젝션 패턴을 탐지한다.

    Args:
        text: 검사할 텍스트

    Returns:
        탐지된 패턴 설명 (탐지되지 않으면 None)
    """
    for pattern in _SQL_INJECTION_PATTERNS:
        if pattern.search(text):
            match = pattern.search(text)
            return f"SQL 인젝션 의심 패턴 탐지: {match.group(0)[:50]}"
    return None


def detect_xss(text: str) -> Optional[str]:
    """XSS 패턴을 탐지한다.

    Args:
        text: 검사할 텍스트

    Returns:
        탐지된 패턴 설명 (탐지되지 않으면 None)
    """
    for pattern in _XSS_PATTERNS:
        if pattern.search(text):
            match = pattern.search(text)
            return f"XSS 의심 패턴 탐지: {match.group(0)[:50]}"
    return None


def detect_path_traversal(text: str) -> Optional[str]:
    """경로 traversal 패턴을 탐지한다.

    Args:
        text: 검사할 텍스트

    Returns:
        탐지된 패턴 설명 (탐지되지 않으면 None)
    """
    for pattern in _PATH_TRAVERSAL_PATTERNS:
        if pattern.search(text):
            match = pattern.search(text)
            return f"경로 traversal 의심 패턴 탐지: {match.group(0)[:50]}"
    return None


# ---------------------------------------------------------------------------
# 통합 검증
# ---------------------------------------------------------------------------


def validate_text_input(
    text: str,
    field_name: str = "text",
    max_length: int = MAX_TEXT_LENGTH,
    min_length: int = MIN_TEXT_LENGTH,
    allow_html: bool = False,
) -> str:
    """사용자 입력 텍스트를 검증하고 정제한다.

    검증 순서:
      1. 길이 검증 (최소/최대)
      2. SQL 인젝션 패턴 탐지
      3. XSS 패턴 탐지
      4. 경로 traversal 패턴 탐지
      5. HTML 이스케이프 (allow_html=False인 경우)

    Args:
        text: 검증할 텍스트
        field_name: 필드 이름 (오류 메시지용)
        max_length: 최대 길이
        min_length: 최소 길이
        allow_html: HTML 태그 허용 여부 (False면 이스케이프)

    Returns:
        정제된 텍스트

    Raises:
        InputValidationError: 검증 실패 시
    """
    if not isinstance(text, str):
        raise InputValidationError(f"{field_name}은(는) 문자열이어야 합니다.")

    # 길이 검증
    if len(text) < min_length:
        raise InputValidationError(
            f"{field_name}은(는) 최소 {min_length}자 이상이어야 합니다."
        )
    if len(text) > max_length:
        raise InputValidationError(
            f"{field_name}은(는) 최대 {max_length}자를 초과할 수 없습니다. "
            f"(현재 {len(text)}자)"
        )

    # SQL 인젝션 탐지
    sql_risk = detect_sql_injection(text)
    if sql_risk is not None:
        raise InputValidationError(f"{field_name}: {sql_risk}")

    # XSS 탐지
    xss_risk = detect_xss(text)
    if xss_risk is not None:
        raise InputValidationError(f"{field_name}: {xss_risk}")

    # 경로 traversal 탐지
    path_risk = detect_path_traversal(text)
    if path_risk is not None:
        raise InputValidationError(f"{field_name}: {path_risk}")

    # HTML 이스케이프 (허용하지 않는 경우)
    if not allow_html:
        text = sanitize_html(text)

    return text


# ---------------------------------------------------------------------------
# Pydantic 필드 검증기 팩토리
# ---------------------------------------------------------------------------


def create_text_validator(
    field_name: str,
    max_length: int = MAX_TEXT_LENGTH,
    allow_html: bool = False,
):
    """Pydantic 모델에서 사용할 텍스트 필드 검증기를 생성한다.

    Returns:
        Pydantic field_validator 함수
    """
    from pydantic import field_validator

    @field_validator(field_name)
    @classmethod
    def _validate(cls, v: str) -> str:
        if v is None:
            return v
        return validate_text_input(
            v, field_name=field_name, max_length=max_length, allow_html=allow_html
        )

    return _validate


__all__ = [
    "InputValidationError",
    "validate_text_input",
    "sanitize_html",
    "strip_html_tags",
    "detect_sql_injection",
    "detect_xss",
    "detect_path_traversal",
    "create_text_validator",
    "MAX_TEXT_LENGTH",
    "MAX_PROBLEM_TEXT_LENGTH",
]
