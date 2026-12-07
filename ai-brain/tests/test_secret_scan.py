#!/usr/bin/env python3
"""
시크릿 스캐너 테스트

API 키, 비밀번호, 토큰, 개인 키 등 자격 정보가 올바르게 탐지되는지 검증한다.
"""

from __future__ import annotations

import sys
import tempfile
from pathlib import Path

# ai-brain 루트를 sys.path에 추가하여 scripts 모듈 import 가능하게 함
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from scripts.secret_scan import _SECRET_PATTERNS, scan_directory, scan_file

# ---------------------------------------------------------------------------
# 개별 패턴 탐지 테스트
# ---------------------------------------------------------------------------


def _create_temp_file(content: str, suffix: str = ".py") -> Path:
    """임시 파일을 생성하고 경로를 반환한다."""
    tmp = tempfile.NamedTemporaryFile(mode="w", suffix=suffix, delete=False, encoding="utf-8")
    tmp.write(content)
    tmp.close()
    return Path(tmp.name)


def test_detect_aws_access_key():
    """AWS Access Key ID가 탐지되어야 한다."""
    content = 'AWS_ACCESS_KEY_ID = "AKIAIOSFODNN7EXAMPLE"'
    f = _create_temp_file(content)
    findings = scan_file(f)
    f.unlink()

    aws_findings = [x for x in findings if "AWS Access Key" in x["rule_id"]]
    assert len(aws_findings) >= 1


def test_detect_openai_api_key():
    """OpenAI API 키가 탐지되어야 한다."""
    content = 'OPENAI_API_KEY = "sk-proj-abcdefghijklmnopqrstuvwxyz123456"'
    f = _create_temp_file(content)
    findings = scan_file(f)
    f.unlink()

    openai_findings = [x for x in findings if "OpenAI" in x["rule_id"]]
    assert len(openai_findings) >= 1


def test_detect_github_token():
    """GitHub Personal Access Token이 탐지되어야 한다."""
    content = 'GITHUB_TOKEN = "ghp_abcdefghijklmnopqrstuvwxyz1234567890"'
    f = _create_temp_file(content)
    findings = scan_file(f)
    f.unlink()

    github_findings = [x for x in findings if "GitHub" in x["rule_id"]]
    assert len(github_findings) >= 1


def test_detect_private_key():
    """개인 키(PEM)가 탐지되어야 한다."""
    content = """-----BEGIN RSA PRIVATE KEY-----
MIIEpAIBAAKCAQEA
-----END RSA PRIVATE KEY-----"""
    f = _create_temp_file(content)
    findings = scan_file(f)
    f.unlink()

    key_findings = [x for x in findings if "Private Key" in x["rule_id"]]
    assert len(key_findings) >= 1


def test_detect_password():
    """비밀번호 패턴이 탐지되어야 한다."""
    content = 'DB_PASSWORD = "mySecretPassword123"'
    f = _create_temp_file(content)
    findings = scan_file(f)
    f.unlink()

    pwd_findings = [x for x in findings if "Password" in x["rule_id"]]
    assert len(pwd_findings) >= 1


def test_detect_generic_api_key():
    """일반 API 키 패턴이 탐지되어야 한다."""
    content = 'STRIPE_API_KEY = "sk_test_obviously_fake_do_not_use_12345"'
    f = _create_temp_file(content)
    findings = scan_file(f)
    f.unlink()

    api_findings = [x for x in findings if "Generic API Key" in x["rule_id"]]
    assert len(api_findings) >= 1


# ---------------------------------------------------------------------------
# 정상 텍스트 (거짓 양성 아님)
# ---------------------------------------------------------------------------


def test_clean_code_no_findings():
    """일반 코드에서는 시크릿이 탐지되지 않아야 한다."""
    content = """
def hello_world():
    print("안녕하세요")
    x = 42
    y = "일반 문자열"
    return x + y
"""
    f = _create_temp_file(content)
    findings = scan_file(f)
    f.unlink()

    assert len(findings) == 0, f"거짓 양성 탐지: {findings}"


def test_comments_with_secret_keywords_but_no_values():
    """주석에 비밀번호 관련 키워드가 있어도 실제 값이 없으면 탐지되지 않아야 한다."""
    content = """
# TODO: 비밀번호를 설정하세요
# API 키를 환경 변수에서 읽어옵니다
def get_config():
    return {}
"""
    f = _create_temp_file(content)
    findings = scan_file(f)
    f.unlink()

    # 키워드만 있고 실제 값이 없으므로 탐지되지 않음
    assert len(findings) == 0, f"거짓 양성 탐지: {findings}"


# ---------------------------------------------------------------------------
# 제외 대상 파일
# ---------------------------------------------------------------------------


def test_exclude_pycache():
    """__pycache__ 디렉토리 파일은 스캔에서 제외되어야 한다."""
    # __pycache__ 경로를 포함한 파일은 _should_exclude로 제외됨
    from scripts.secret_scan import _should_exclude

    fake_path = Path("/project/__pycache__/module.pyc")
    assert _should_exclude(fake_path) is True


def test_exclude_git_directory():
    """.git 디렉토리는 스캔에서 제외되어야 한다."""
    from scripts.secret_scan import _should_exclude

    fake_path = Path("/project/.git/config")
    assert _should_exclude(fake_path) is True


# ---------------------------------------------------------------------------
# 디렉토리 스캔
# ---------------------------------------------------------------------------


def test_scan_directory_with_secret():
    """디렉토리 스캔 시 시크릿이 포함된 파일을 찾아야 한다."""
    with tempfile.TemporaryDirectory() as tmpdir:
        root = Path(tmpdir)
        (root / "safe.py").write_text('print("hello")')
        (root / "secrets.py").write_text('API_KEY = "sk-1234567890abcdef123456"')

        findings = scan_directory(root)

        assert len(findings) >= 1
        assert any("OpenAI" in f["rule_id"] for f in findings)


def test_scan_directory_clean():
    """시크릿이 없는 디렉토리는 탐지 결과가 없어야 한다."""
    with tempfile.TemporaryDirectory() as tmpdir:
        root = Path(tmpdir)
        (root / "safe.py").write_text('print("hello world")')
        (root / "utils.py").write_text('def add(a, b): return a + b')

        findings = scan_directory(root)

        assert len(findings) == 0


# ---------------------------------------------------------------------------
# 심각도 수준
# ---------------------------------------------------------------------------


def test_severity_levels():
    """각 패턴에 적절한 심각도가 할당되어야 한다."""
    severity_map = {name: sev for name, _, sev in _SECRET_PATTERNS}

    assert severity_map["AWS Access Key ID"] == "high"
    assert severity_map["Private Key (PEM)"] == "high"
    assert severity_map["Password"] == "medium"
    assert severity_map["Generic API Key"] == "medium"


# ---------------------------------------------------------------------------
# 마스킹
# ---------------------------------------------------------------------------


def test_secret_masking():
    """탐지된 시크릿 값이 마스킹되어야 한다."""
    content = 'API_KEY = "sk-1234567890abcdef1234567890abcdef"'
    f = _create_temp_file(content)
    findings = scan_file(f)
    f.unlink()

    if findings:
        secret = findings[0]["secret"]
        assert "*" in secret  # 마스킹 처리됨
        assert secret != content.split('"')[1]  # 원본과 다름
