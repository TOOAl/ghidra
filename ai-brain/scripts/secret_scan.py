#!/usr/bin/env python3
"""
시크릿 스캐너 (Secret Scanner)

git 저장소 및 작업 디렉토리에서 API 키, 비밀번호, 토큰, 개인 키 등
자격 정보가 노출되지 않았는지 스캔한다.

gitleaks 설치가 어려운 환경에서 사용할 수 있는 Python 기반 대체 도구이다.

실행 방법:
    python scripts/secret_scan.py [스캔할 디렉토리 경로]
"""

from __future__ import annotations

import re
import sys
from pathlib import Path

# ---------------------------------------------------------------------------
# 시크릿 패턴 정의
# ---------------------------------------------------------------------------

# 각 패턴: (이름, 정규 표현식, 심각도)
_SECRET_PATTERNS = [
    # AWS 자격 증명
    (
        "AWS Access Key ID",
        r"AKIA[0-9A-Z]{16}",
        "high",
    ),
    (
        "AWS Secret Access Key",
        r"[a-zA-Z0-9+/]{40}",
        "high",
    ),
    # GitHub 토큰
    (
        "GitHub Personal Access Token",
        r"ghp_[0-9a-zA-Z]{36,}",
        "high",
    ),
    (
        "GitHub OAuth App Token",
        r"gho_[0-9a-zA-Z]{36,}",
        "high",
    ),
    # OpenAI API 키 (sk-로 시작, 하이픈과 언더스코어 포함, 20자 이상)
    (
        "OpenAI API Key",
        r"sk-[0-9a-zA-Z\-_]{20,}",
        "high",
    ),
    # 일반 API 키 패턴
    (
        "Generic API Key",
        r"(?i)(api[_-]?key|apikey)\s*[:=]\s*['\"]?[0-9a-zA-Z\-_]{16,}['\"]?",
        "medium",
    ),
    # 비밀번호 패턴
    (
        "Password",
        r"(?i)(password|passwd|pwd)\s*[:=]\s*['\"]?[^\s'\"]{6,}['\"]?",
        "medium",
    ),
    # 보안 토큰/시크릿
    (
        "Secret Token",
        r"(?i)(secret|token|signing[_-]?key)\s*[:=]\s*['\"]?[0-9a-zA-Z\-_]{16,}['\"]?",
        "medium",
    ),
    # 개인 키 (PEM)
    (
        "Private Key (PEM)",
        r"-----BEGIN (RSA |DSA |EC |ENCRYPTED |OPENSSH )?PRIVATE KEY-----",
        "high",
    ),
    # 데이터베이스 연결 문자열
    (
        "Database Connection String",
        r"(?i)(mongodb|postgres|mysql|redis)://[^\s:]+:[^\s@]+@",
        "medium",
    ),
    # JWT 토큰 (헤더.payload.서명 형식)
    (
        "JWT Token",
        r"eyJ[a-zA-Z0-9_-]+\.eyJ[a-zA-Z0-9_-]+\.[a-zA-Z0-9_-]+",
        "medium",
    ),
    # Slack 웹훅/토큰
    (
        "Slack Webhook",
        r"https://hooks\.slack\.com/services/T[A-Za-z0-9_]{8,}/B[A-Za-z0-9_]{8,}/[A-Za-z0-9_]{24,}",
        "high",
    ),
    # Google API 키
    (
        "Google API Key",
        r"AIza[0-9A-Za-z\\-_]{35,}",
        "high",
    ),
    # Azure 연결 문자열
    (
        "Azure Connection String",
        r"DefaultEndpointsProtocol=https;AccountName=[^;]+;AccountKey=[^;]+",
        "high",
    ),
]

# 제외할 파일 패턴 (빌드 아티팩트, 의존성 등)
_EXCLUDE_PATTERNS = [
    "__pycache__",
    ".git/",
    ".venv/",
    "venv/",
    "env/",
    ".env",
    "node_modules/",
    ".pytest_cache/",
    ".mypy_cache/",
    ".ruff_cache/",
    ".tox/",
    "dist/",
    "build/",
    "*.egg-info/",
    ".next/",
    ".nuxt/",
    "*.pyc",
    ".DS_Store",
]


# ---------------------------------------------------------------------------
# 스캐너
# ---------------------------------------------------------------------------


def _should_exclude(file_path: Path) -> bool:
    """파일이 스캔 제외 대상인지 확인한다."""
    path_str = str(file_path)
    for pattern in _EXCLUDE_PATTERNS:
        if pattern in path_str:
            return True
    return False


def _is_text_file(file_path: Path) -> bool:
    """파일이 텍스트 파일인지 확인한다."""
    text_extensions = {
        ".py", ".js", ".ts", ".tsx", ".jsx", ".json", ".yaml", ".yml",
        ".toml", ".cfg", ".ini", ".env", ".txt", ".md", ".rst", ".html",
        ".css", ".xml", ".sh", ".bash", ".zsh", ".fish", ".dockerfile",
        ".gitignore", ".gitattributes", ".conf",
    }
    return file_path.suffix.lower() in text_extensions or file_path.name.startswith(".")


def scan_file(file_path: Path) -> list[dict]:
    """단일 파일을 스캔하여 시크릿을 탐지한다.

    Args:
        file_path: 스캔할 파일 경로

    Returns:
        탐지된 시크릿 목록 (각 항목: rule_id, secret, severity, line, file)
    """
    findings: list[dict] = []

    if _should_exclude(file_path):
        return findings

    if not _is_text_file(file_path):
        return findings

    try:
        content = file_path.read_text(encoding="utf-8", errors="ignore")
    except Exception:
        return findings

    lines = content.splitlines()

    for line_no, line in enumerate(lines, start=1):
        for rule_name, pattern, severity in _SECRET_PATTERNS:
            matches = re.finditer(pattern, line)
            for match in matches:
                # 실제 값 마스킹 (부분만 노출)
                secret_value = match.group(0)
                masked = secret_value[:4] + "*" * max(0, len(secret_value) - 8) + secret_value[-4:] if len(secret_value) > 8 else "****"

                findings.append(
                    {
                        "rule_id": rule_name,
                        "secret": masked,
                        "severity": severity,
                        "line": line_no,
                        "file": str(file_path),
                        "match_start": match.start(),
                        "match_end": match.end(),
                    }
                )

    return findings


def scan_directory(root_dir: Path) -> list[dict]:
    """디렉토리를 재귀적으로 스캔한다.

    Args:
        root_dir: 스캔할 루트 디렉토리

    Returns:
        모든 탐지된 시크릿 목록
    """
    all_findings: list[dict] = []

    for file_path in root_dir.rglob("*"):
        if file_path.is_file():
            findings = scan_file(file_path)
            all_findings.extend(findings)

    return all_findings


# ---------------------------------------------------------------------------
# 메인
# ---------------------------------------------------------------------------


def main() -> None:
    root_dir = Path(sys.argv[1]) if len(sys.argv) > 1 else Path.cwd()

    print("=" * 60)
    print("시크릿 스캔 (Secret Scan)")
    print("=" * 60)
    print(f"대상 디렉토리: {root_dir}")

    findings = scan_directory(root_dir)

    if findings:
        print(f"\n⚠️  {len(findings)}개의 잠재적 시크릿이 발견되었습니다.")
        print("\n탐지된 시크릿:")
        for f in findings:
            print(
                f"  [{f['severity'].upper()}] {f['rule_id']} "
                f"at {f['file']}:{f['line']} (마스킹된 값: {f['secret']})"
            )
        print("\n권장 조치: 해당 자격 정보를 즉시 교체하고, .env 파일을 .gitignore에 추가하세요.")
        sys.exit(1)
    else:
        print("\n✅ 시크릿이 발견되지 않았습니다.")
        sys.exit(0)


if __name__ == "__main__":
    main()
