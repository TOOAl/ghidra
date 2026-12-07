#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
의존성 취약점 스캔 테스트

ai-brain 프로젝트의 requirements.txt에 명시된 패키지들의
알려진 취약점이 없는지 검증한다.
"""

from __future__ import annotations

import json
import subprocess
from pathlib import Path

import pytest

REQUIREMENTS_PATH = Path(__file__).resolve().parent.parent / "requirements.txt"


def _run_pip_audit(requirements_path: Path) -> dict:
    """pip-audit를 실행하여 결과를 반환한다."""
    result = subprocess.run(
        ["pip-audit", "-r", str(requirements_path), "--format", "json"],
        capture_output=True,
        text=True,
        timeout=120,
    )
    try:
        return json.loads(result.stdout) if result.stdout.strip() else {}
    except json.JSONDecodeError:
        return {}


# ---------------------------------------------------------------------------
# 의존성 파일 존재 검증
# ---------------------------------------------------------------------------


def test_requirements_file_exists():
    """requirements.txt 파일이 존재해야 한다."""
    assert REQUIREMENTS_PATH.exists(), (
        f"requirements.txt 파일이 없습니다: {REQUIREMENTS_PATH}"
    )


def test_requirements_file_not_empty():
    """requirements.txt 파일이 비어있지 않아야 한다."""
    content = REQUIREMENTS_PATH.read_text(encoding="utf-8").strip()
    assert len(content) > 0, "requirements.txt 파일이 비어있습니다."
    assert "\n" in content or len(content.splitlines()) >= 1


# ---------------------------------------------------------------------------
# 취약점 스캔
# ---------------------------------------------------------------------------


def test_no_known_vulnerabilities_in_requirements():
    """requirements.txt의 패키지들에 알려진 취약점이 없어야 한다."""
    if not REQUIREMENTS_PATH.exists():
        pytest.skip("requirements.txt 파일이 없습니다.")

    audit_data = _run_pip_audit(REQUIREMENTS_PATH)

    vulnerabilities = audit_data.get("vulnerabilities", [])
    assert len(vulnerabilities) == 0, (
        f"{len(vulnerabilities)}개의 알려진 취약점이 발견되었습니다: "
        f"{[v.get('id', 'unknown') for v in vulnerabilities]}"
    )


def test_pip_audit_exit_code_zero():
    """pip-audit가 종료 코드 0으로 정상 종료해야 한다 (취약점 없음)."""
    if not REQUIREMENTS_PATH.exists():
        pytest.skip("requirements.txt 파일이 없습니다.")

    result = subprocess.run(
        ["pip-audit", "-r", str(REQUIREMENTS_PATH)],
        capture_output=True,
        text=True,
        timeout=120,
    )
    assert result.returncode == 0, (
        f"pip-audit가 비정상 종료했습니다 (종료 코드: {result.returncode}). "
        f"stderr: {result.stderr}"
    )


# ---------------------------------------------------------------------------
# 의존성 버전 고정 검증
# ---------------------------------------------------------------------------


def test_dependencies_have_pinned_versions():
    """모든 의존성이 버전 고정(==)되어 있어야 한다."""
    if not REQUIREMENTS_PATH.exists():
        pytest.skip("requirements.txt 파일이 없습니다.")

    lines = REQUIREMENTS_PATH.read_text(encoding="utf-8").splitlines()
    for line in lines:
        line = line.strip()
        # 주석과 빈 줄 무시
        if not line or line.startswith("#"):
            continue
        # 버전 고정 확인 (== 또는 ===)
        assert "==" in line or "===" in line, (
            f"의존성이 버전 고정되지 않았습니다: {line}"
        )


# ---------------------------------------------------------------------------
# 핵심 패키지 포함 검증
# ---------------------------------------------------------------------------


def test_core_dependencies_included():
    """핵심 패키지들이 requirements.txt에 포함되어야 한다."""
    if not REQUIREMENTS_PATH.exists():
        pytest.skip("requirements.txt 파일이 없습니다.")

    content = REQUIREMENTS_PATH.read_text(encoding="utf-8").lower()
    core_packages = ["torch", "fastapi", "uvicorn", "pydantic", "pytest"]
    for pkg in core_packages:
        assert pkg in content, (
            f"핵심 패키지가 requirements.txt에 포함되지 않았습니다: {pkg}"
        )
