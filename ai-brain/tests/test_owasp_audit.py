#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
OWASP Top 10 감사 스크립트 테스트
"""

from __future__ import annotations

import json
import tempfile
from pathlib import Path

import pytest

from scripts.owasp_audit import (
    check_a01_access_control,
    check_a02_cryptographic_failures,
    check_a03_injection,
    check_a04_insecure_design,
    check_a05_security_misconfiguration,
    check_a06_vulnerable_components,
    check_a07_auth_failures,
    check_a08_integrity_failures,
    check_a09_logging_monitoring,
    check_a10_ssrf,
    run_owasp_audit,
    write_report,
)


def _write(root: Path, rel: str, content: str) -> None:
    p = root / rel
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(content, encoding="utf-8")


def test_check_a01_access_control_no_auth():
    """인가 메커니즘이 없으면 '취약' 상태."""
    with tempfile.TemporaryDirectory() as td:
        root = Path(td)
        _write(root, "api_server.py", "from fastapi import FastAPI\napp = FastAPI()\n")
        result = check_a01_access_control(root)
        assert result["id"] == "A01:2021"
        assert result["status"] in ("취약", "부분 구현")
        assert len(result["evidence"]) > 0


def test_check_a01_access_control_with_auth():
    """인가 관련 코드가 있으면 '부분 구현' 이상."""
    with tempfile.TemporaryDirectory() as td:
        root = Path(td)
        _write(root, "api_server.py", "from fastapi import Depends, HTTPBearer\napp = FastAPI()\n")
        result = check_a01_access_control(root)
        assert result["status"] != "취약"


def test_check_a02_crypto_no_crypto():
    """암호화 모듈 사용이 없으면 '취약'."""
    with tempfile.TemporaryDirectory() as td:
        root = Path(td)
        _write(root, "main.py", "print('hello')\n")
        result = check_a02_cryptographic_failures(root)
        assert result["id"] == "A02:2021"
        assert result["status"] == "취약"


def test_check_a02_crypto_with_crypto():
    """암호화 모듈을 사용하면 '양호'."""
    with tempfile.TemporaryDirectory() as td:
        root = Path(td)
        _write(root, "crypto.py", "import hashlib, hmac, secrets\n")
        result = check_a02_cryptographic_failures(root)
        assert result["status"] == "양호"


def test_check_a03_injection_with_validation():
    """입력 검증 모듈이 있으면 '양호' 또는 '부분 구현'."""
    with tempfile.TemporaryDirectory() as td:
        root = Path(td)
        _write(
            root,
            "brain_engine/input_validation.py",
            "def sanitize_html(t): return t\n# SQL 인젝션, XSS 방어\n",
        )
        _write(root, "api_server.py", "@field_validator\ndef v(x): return x\n")
        result = check_a03_injection(root)
        assert result["id"] == "A03:2021"
        assert result["status"] in ("양호", "부분 구현")


def test_check_a03_injection_no_validation():
    """입력 검증 모듈이 없으면 '취약'."""
    with tempfile.TemporaryDirectory() as td:
        root = Path(td)
        _write(root, "api_server.py", "app = FastAPI()\n")
        result = check_a03_injection(root)
        assert result["status"] == "취약"


def test_check_a04_insecure_design_no_docs():
    """보안 설계 문서가 없으면 '취약'."""
    with tempfile.TemporaryDirectory() as td:
        root = Path(td)
        _write(root, "main.py", "print('x')\n")
        result = check_a04_insecure_design(root)
        assert result["id"] == "A04:2021"
        assert result["status"] == "취약"


def test_check_a05_misconfiguration_no_cors():
    """CORS 설정이 없으면 '취약'."""
    with tempfile.TemporaryDirectory() as td:
        root = Path(td)
        _write(root, "api_server.py", "app = FastAPI()\n")
        result = check_a05_security_misconfiguration(root)
        assert result["id"] == "A05:2021"
        assert result["status"] in ("취약", "부분 구현")


def test_check_a06_components_no_requirements():
    """requirements.txt가 없으면 '취약'."""
    with tempfile.TemporaryDirectory() as td:
        root = Path(td)
        _write(root, "main.py", "print('x')\n")
        result = check_a06_vulnerable_components(root)
        assert result["id"] == "A06:2021"
        assert result["status"] == "취약"


def test_check_a06_components_with_pinned():
    """버전 고정된 requirements.txt가 있으면 '양호'."""
    with tempfile.TemporaryDirectory() as td:
        root = Path(td)
        _write(root, "requirements.txt", "fastapi==0.100.0\nuvicorn==0.23.0\n")
        _write(root, "scripts/dependency_audit.py", "def main(): pass\n")
        result = check_a06_vulnerable_components(root)
        assert result["status"] == "양호"


def test_check_a07_auth_no_auth():
    """인증 코드가 없으면 '취약'."""
    with tempfile.TemporaryDirectory() as td:
        root = Path(td)
        _write(root, "api_server.py", "app = FastAPI()\n")
        result = check_a07_auth_failures(root)
        assert result["id"] == "A07:2021"
        assert result["status"] == "취약"


def test_check_a07_auth_with_auth():
    """인증 코드가 있으면 '부분 구현' 이상."""
    with tempfile.TemporaryDirectory() as td:
        root = Path(td)
        _write(root, "api_server.py", "from fastapi import HTTPBearer\n")
        result = check_a07_auth_failures(root)
        assert result["status"] != "취약"


def test_check_a08_integrity_torch_load():
    """torch.load 사용 시 '부분 구현' 또는 '취약'."""
    with tempfile.TemporaryDirectory() as td:
        root = Path(td)
        _write(root, "model.py", "torch.load('model.pt')\n")
        result = check_a08_integrity_failures(root)
        assert result["id"] == "A08:2021"
        assert result["status"] in ("부분 구현", "취약")


def test_check_a09_logging_no_logging():
    """로깅이 없으면 '취약'."""
    with tempfile.TemporaryDirectory() as td:
        root = Path(td)
        _write(root, "main.py", "print('x')\n")
        result = check_a09_logging_monitoring(root)
        assert result["id"] == "A09:2021"
        assert result["status"] == "취약"


def test_check_a09_logging_with_logging():
    """로깅이 있으면 '부분 구현' 이상."""
    with tempfile.TemporaryDirectory() as td:
        root = Path(td)
        _write(root, "main.py", "import logging\nlogger = logging.getLogger(__name__)\n")
        result = check_a09_logging_monitoring(root)
        assert result["status"] != "취약"


def test_check_a10_ssrf_no_requests():
    """외부 요청 코드가 없으면 '양호'."""
    with tempfile.TemporaryDirectory() as td:
        root = Path(td)
        _write(root, "main.py", "print('x')\n")
        result = check_a10_ssrf(root)
        assert result["id"] == "A10:2021"
        assert result["status"] == "양호"


def test_check_a10_ssrf_with_requests():
    """외부 요청 코드가 있으면 '취약' 또는 '부분 구현'."""
    with tempfile.TemporaryDirectory() as td:
        root = Path(td)
        _write(root, "client.py", "import requests\nrequests.get('http://example.com')\n")
        result = check_a10_ssrf(root)
        assert result["status"] in ("취약", "부분 구현")


def test_run_owasp_audit_all_items():
    """모든 OWASP Top 10 항목이 감사되어야 함."""
    with tempfile.TemporaryDirectory() as td:
        root = Path(td)
        _write(root, "main.py", "print('x')\n")
        audit = run_owasp_audit(root)
        assert audit["total_items"] == 10
        assert len(audit["results"]) == 10
        ids = {r["id"] for r in audit["results"]}
        expected = {
            "A01:2021", "A02:2021", "A03:2021", "A04:2021", "A05:2021",
            "A06:2021", "A07:2021", "A08:2021", "A09:2021", "A10:2021",
        }
        assert ids == expected


def test_write_report_creates_json():
    """보고서 JSON 파일이 생성되어야 함."""
    with tempfile.TemporaryDirectory() as td:
        root = Path(td)
        _write(root, "main.py", "print('x')\n")
        audit = run_owasp_audit(root)
        out = root / "owasp_report.json"
        write_report(audit, out)
        assert out.exists()
        data = json.loads(out.read_text(encoding="utf-8"))
        assert data["total_items"] == 10
        assert "standard" in data
        assert "audit_date" in data


def test_status_summary_counts():
    """상태 요약 합계가 총 항목 수와 같아야 함."""
    with tempfile.TemporaryDirectory() as td:
        root = Path(td)
        _write(root, "main.py", "print('x')\n")
        audit = run_owasp_audit(root)
        summary = audit["status_summary"]
        total = sum(summary.values())
        assert total == audit["total_items"]
