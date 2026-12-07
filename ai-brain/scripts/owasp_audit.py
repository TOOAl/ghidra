#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
OWASP Top 10 (2021) 보안 감사 스크립트

프로젝트의 소스 코드와 설정을 OWASP Top 10(2021) 관점에서 감사하고,
각 항목의 구현 상태(양호/취약/미구현)를 보고서로 생성한다.

순수 Python 표준 라이브러리만 사용한다.

사용 예:
    python scripts/owasp_audit.py [루트 경로] [출력 보고서 경로]
"""

from __future__ import annotations

import json
import re
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Optional

# ---------------------------------------------------------------------------
# OWASP Top 10 (2021) 항목 정의
# ---------------------------------------------------------------------------

OWASP_TOP_10_2021 = [
    {
        "id": "A01:2021",
        "name": "Broken Access Control",
        "ko_name": "취약한 접근 제어",
        "description": "인증된 사용자가 권한이 없는 기능/데이터에 접근할 수 있는 취약점.",
    },
    {
        "id": "A02:2021",
        "name": "Cryptographic Failures",
        "ko_name": "암호화 실패",
        "description": "민감 데이터의 암호화 미적용, 약한 알고리즘 사용, 키 관리 부실 등.",
    },
    {
        "id": "A03:2021",
        "name": "Injection",
        "ko_name": "인젝션",
        "description": "SQL, NoSQL, LDAP, OS 명령 인젝션 등 비신뢰 데이터가 명령으로 해석되는 취약점.",
    },
    {
        "id": "A04:2021",
        "name": "Insecure Design",
        "ko_name": "안전하지 않은 설계",
        "description": "보안 요구사항이 반영되지 않은 설계 결함, 위협 모델 부재 등.",
    },
    {
        "id": "A05:2021",
        "name": "Security Misconfiguration",
        "ko_name": "보안 잘못 구성",
        "description": "기본 계정, 불필요한 기능, 오류 메시지 노출, 보안 헤더 누락 등.",
    },
    {
        "id": "A06:2021",
        "name": "Vulnerable and Outdated Components",
        "ko_name": "취약하고 오래된 컴포넌트",
        "description": "취약점이 알려진 라이브러리, 프레임워크, 런타임 사용.",
    },
    {
        "id": "A07:2021",
        "name": "Identification and Authentication Failures",
        "ko_name": "식별 및 인증 실패",
        "description": "약한 비밀번호, 세션 관리 부실, 다중 인증 부재 등.",
    },
    {
        "id": "A08:2021",
        "name": "Software and Data Integrity Failures",
        "ko_name": "소프트웨어 및 데이터 무결성 실패",
        "description": "서명되지 않은 업데이트, 무결성 검증 없는 데이터 역직렬화 등.",
    },
    {
        "id": "A09:2021",
        "name": "Security Logging and Monitoring Failures",
        "ko_name": "보안 로깅 및 모니터링 실패",
        "description": "보안 이벤트 로깅 부족, 실시간 모니터링 부재, 로그 위조 방지 미흡 등.",
    },
    {
        "id": "A10:2021",
        "name": "Server-Side Request Forgery",
        "ko_name": "서버사이드 요청 위조",
        "description": "공격자가 서버로부터 내부 자원에 요청을 위조하게 하는 취약점.",
    },
]


def _load_owasp_items() -> list[dict]:
    return list(OWASP_TOP_10_2021)


# ---------------------------------------------------------------------------
# 감사 검사 함수들
# ---------------------------------------------------------------------------

def _scan_text_for_patterns(text: str, patterns: list[str]) -> list[str]:
    found = []
    for pat in patterns:
        if re.search(pat, text, re.IGNORECASE):
            found.append(pat)
    return found


def check_a01_access_control(root: Path) -> dict:
    """A01: Broken Access Control — 인가 메커니즘 부재 여부 확인."""
    evidence: list[str] = []
    status = "취약"  # 기본값: 인가 체크가 없으면 취약

    api_files = list(root.glob("**/api_server.py"))
    if api_files:
        text = api_files[0].read_text(encoding="utf-8", errors="ignore")
        # 의존성 주입(Depends)이나 인가 데코레이터 사용 여부
        if re.search(r"Depends|security|oauth|jwt|api_key|authenticate|authorize", text, re.IGNORECASE):
            evidence.append("인가/인증 관련 코드가 api_server.py에 존재함")
            status = "부분 구현"
        else:
            evidence.append("api_server.py에 인가(authorization) 메커니즘이 없음 — 모든 엔드포인트가 공개됨")

    # 인증/인가 관련 모듈 존재 여부
    auth_modules = list(root.glob("**/*auth*.py")) + list(root.glob("**/*security*.py"))
    if auth_modules:
        evidence.append(f"인증/인가 모듈 존재: {[p.name for p in auth_modules]}")
        if status == "취약":
            status = "부분 구현"

    return {
        "id": "A01:2021",
        "name": "Broken Access Control",
        "ko_name": "취약한 접근 제어",
        "status": status,
        "severity": "높음",
        "evidence": evidence,
        "remediation": "FastAPI Depends(security.HTTPBearer 등)를 사용한 인증 의존성 추가, 역할 기반 접근 제어(RBAC) 도입",
    }


def check_a02_cryptographic_failures(root: Path) -> dict:
    """A02: Cryptographic Failures — 암호화 미사용/약한 알고리즘 사용 여부."""
    evidence: list[str] = []
    status = "양호"

    # hmac, hashlib, secrets 등 암호 모듈 사용 확인
    crypto_files = []
    for p in root.rglob("*.py"):
        text = p.read_text(encoding="utf-8", errors="ignore")
        if re.search(r"hmac|hashlib|secrets|cryptography|bcrypt|passlib", text):
            crypto_files.append(p.name)

    if crypto_files:
        evidence.append(f"암호화 관련 모듈 사용 파일: {crypto_files[:5]}")
    else:
        evidence.append("암호화(hmac, hashlib, secrets 등) 사용 흔적 없음")
        status = "취약"

    # 평문 비밀번호/토큰 하드코딩 확인
    for p in root.rglob("*.py"):
        text = p.read_text(encoding="utf-8", errors="ignore")
        if re.search(r"(password|secret|token|api_key)\s*=\s*['\"][^'\"]{8,}['\"]", text, re.IGNORECASE):
            evidence.append(f"평문 시크릿 하드코딩 의심: {p.name}")
            status = "취약"

    return {
        "id": "A02:2021",
        "name": "Cryptographic Failures",
        "ko_name": "암호화 실패",
        "status": status,
        "severity": "높음",
        "evidence": evidence,
        "remediation": "비밀번호 해싱(bcrypt/argon2), JWT 서명, 민감 데이터 암호화 저장 적용",
    }


def check_a03_injection(root: Path) -> dict:
    """A03: Injection — 입력 검증 구현 여부."""
    evidence: list[str] = []
    status = "양호"

    val_files = list(root.glob("**/input_validation.py"))
    if val_files:
        text = val_files[0].read_text(encoding="utf-8", errors="ignore")
        if re.search(r"SQL 인젝션|XSS|경로 traversal|sanitize|escape", text):
            evidence.append("입력 검증 모듈(input_validation.py)에 SQL/XSS/경로 traversal 방어 로직 구현됨")
        else:
            evidence.append("입력 검증 모듈이 존재하나 보안 패턴 탐지 로직 부족")
            status = "부분 구현"
    else:
        evidence.append("입력 검증 모듈(input_validation.py) 없음")
        status = "취약"

    # API 요청 모델에 field_validator 적용 여부
    api_files = list(root.glob("**/api_server.py"))
    if api_files:
        text = api_files[0].read_text(encoding="utf-8", errors="ignore")
        validator_count = len(re.findall(r"@field_validator", text))
        evidence.append(f"api_server.py field_validator 적용 수: {validator_count}")
        if validator_count == 0:
            status = "취약"

    return {
        "id": "A03:2021",
        "name": "Injection",
        "ko_name": "인젝션",
        "status": status,
        "severity": "높음",
        "evidence": evidence,
        "remediation": "모든 사용자 입력에 대해 SQL/XSS/명령 인젝션 패턴 사전 차단, 매개변수화된 쿼리 사용",
    }


def check_a04_insecure_design(root: Path) -> dict:
    """A04: Insecure Design — 위협 모델/보안 설계 문서 부재 확인."""
    evidence: list[str] = []
    status = "취약"

    # 보안 설계/위협 모델 문서 검색
    sec_docs = list(root.rglob("*threat*")) + list(root.rglob("*security*design*")) + list(root.rglob("*보안*설계*"))
    if sec_docs:
        evidence.append(f"보안 설계 문서 발견: {[p.name for p in sec_docs[:3]]}")
        status = "부분 구현"

    # 모델 카드/문서에서 보안 고려사항 언급 여부
    model_cards = list(root.glob("**/*model_card*.md")) + list(root.glob("**/*SECURITY*.md"))
    if model_cards:
        evidence.append(f"보안 관련 문서: {[p.name for p in model_cards[:3]]}")
        if status == "취약":
            status = "부분 구현"

    return {
        "id": "A04:2021",
        "name": "Insecure Design",
        "ko_name": "안전하지 않은 설계",
        "status": status,
        "severity": "중간",
        "evidence": evidence,
        "remediation": "위협 모델링(STRIDE 등) 수행, 보안 요구사항 정의 문서화, 보안 설계 검토 프로세스 도입",
    }


def check_a05_security_misconfiguration(root: Path) -> dict:
    """A05: Security Misconfiguration — CORS, 보안 헤더, 디버그 모드 등."""
    evidence: list[str] = []
    status = "취약"

    api_files = list(root.glob("**/api_server.py"))
    if api_files:
        text = api_files[0].read_text(encoding="utf-8", errors="ignore")

        # CORS 미들웨어
        if re.search(r"CORSMiddleware|CORS", text):
            evidence.append("CORS 미들웨어 구성 존재")
            if status == "취약":
                status = "부분 구현"
        else:
            evidence.append("CORS 미설정 — 크로스 오리진 요청 제어 없음")

        # 보안 헤더 (X-Content-Type-Options, X-Frame-Options 등)
        if re.search(r"X-Content-Type-Options|X-Frame-Options|Strict-Transport-Security|Content-Security-Policy", text):
            evidence.append("보안 응답 헤더 설정 존재")
        else:
            evidence.append("보안 응답 헤더(X-Content-Type-Options 등) 미설정")

        # 디버그 모드
        if re.search(r"debug\s*=\s*True|reload\s*=\s*True", text):
            evidence.append("디버그/리로드 모드 활성화 위험 (운영 환경에서 비활성화 필요)")
            status = "취약"

    return {
        "id": "A05:2021",
        "name": "Security Misconfiguration",
        "ko_name": "보안 잘못 구성",
        "status": status,
        "severity": "중간",
        "evidence": evidence,
        "remediation": "CORS 허용 오리진 제한, 보안 헤더 추가, 운영 환경에서 debug=False, 불필요한 엔드포인트 비활성화",
    }


def check_a06_vulnerable_components(root: Path) -> dict:
    """A06: Vulnerable and Outdated Components — requirements.txt 및 pip-audit 결과."""
    evidence: list[str] = []
    status = "양호"

    req_files = list(root.glob("**/requirements.txt"))
    if req_files:
        text = req_files[0].read_text(encoding="utf-8", errors="ignore")
        pinned = re.findall(r"^[A-Za-z0-9_.-]+==[0-9]", text, re.MULTILINE)
        evidence.append(f"requirements.txt 고정 버전 패키지 수: {len(pinned)}")
        if not pinned:
            evidence.append("버전 고정(==) 패키지 없음 — 취약점 관리 어려움")
            status = "취약"
    else:
        evidence.append("requirements.txt 없음 — 의존성 관리 불가")
        status = "취약"

    # pip-audit 스크립트 존재 여부
    audit_scripts = list(root.glob("**/dependency_audit.py"))
    if audit_scripts:
        evidence.append("의존성 취약점 스캔 스크립트(dependency_audit.py) 존재")
    else:
        evidence.append("의존성 취약점 스캔 스크립트 없음")
        if status == "양호":
            status = "부분 구현"

    return {
        "id": "A06:2021",
        "name": "Vulnerable and Outdated Components",
        "ko_name": "취약하고 오래된 컴포넌트",
        "status": status,
        "severity": "높음",
        "evidence": evidence,
        "remediation": "pip-audit 정기 실행, 의존성 버전 고정, 취약점 패치 적용",
    }


def check_a07_auth_failures(root: Path) -> dict:
    """A07: Identification and Authentication Failures — 인증 메커니즘 부재."""
    evidence: list[str] = []
    status = "취약"

    api_files = list(root.glob("**/api_server.py"))
    if api_files:
        text = api_files[0].read_text(encoding="utf-8", errors="ignore")
        if re.search(r"HTTPBearer|OAuth2|APIKey|jwt|session|login|authenticate", text, re.IGNORECASE):
            evidence.append("인증 관련 코드 존재")
            status = "부분 구현"
        else:
            evidence.append("모든 API 엔드포인트가 인증 없이 접근 가능 — 인증 미구현")

    # 평문 비밀번호 필드 확인
    for p in root.rglob("*.py"):
        text = p.read_text(encoding="utf-8", errors="ignore")
        if re.search(r"password\s*=\s*['\"][^'\"]+['\"]", text, re.IGNORECASE):
            evidence.append(f"평문 비밀번호 하드코딩 의심: {p.name}")
            status = "취약"

    return {
        "id": "A07:2021",
        "name": "Identification and Authentication Failures",
        "ko_name": "식별 및 인증 실패",
        "status": status,
        "severity": "높음",
        "evidence": evidence,
        "remediation": "JWT/OAuth2 기반 인증 추가, 비밀번호 해싱, 세션 만료 시간 설정, 다중 인증(MFA) 고려",
    }


def check_a08_integrity_failures(root: Path) -> dict:
    """A08: Software and Data Integrity Failures — 서명 없는 업데이트, 안전하지 않은 역직렬화."""
    evidence: list[str] = []
    status = "부분 구현"

    # torch.load 사용 확인 (모델 가중치 로드)
    for p in root.rglob("*.py"):
        text = p.read_text(encoding="utf-8", errors="ignore")
        if re.search(r"torch\.load|pickle\.load|joblib\.load", text):
            evidence.append(f"역직렬화 사용 파일: {p.name} — 가짜 모델 파일로 코드 실행 위험")
            if status == "양호":
                status = "취약"

    # 서명 검증 부재
    if re.search(r"torch\.load", "".join(p.read_text(encoding="utf-8", errors="ignore") for p in root.rglob("*.py"))):
        evidence.append("모델 가중치 로드(torch.load) 사용 — 파일 무결성 검증(서명/해시) 부재")
        if status != "취약":
            status = "부분 구현"

    return {
        "id": "A08:2021",
        "name": "Software and Data Integrity Failures",
        "ko_name": "소프트웨어 및 데이터 무결성 실패",
        "status": status,
        "severity": "중간",
        "evidence": evidence,
        "remediation": "모델 파일 해시 검증, 디지털 서명 검증, 안전한 역직렬화(allow_pickle=False 등) 적용",
    }


def check_a09_logging_monitoring(root: Path) -> dict:
    """A09: Security Logging and Monitoring Failures — 보안 이벤트 로깅 부재."""
    evidence: list[str] = []
    status = "취약"

    log_files = list(root.rglob("*log*.py")) + list(root.rglob("*monitor*.py"))
    if log_files:
        evidence.append(f"로깅/모니터링 모듈: {[p.name for p in log_files[:3]]}")
        status = "부분 구현"

    # 로깅 사용 여부
    for p in root.rglob("*.py"):
        text = p.read_text(encoding="utf-8", errors="ignore")
        if re.search(r"import logging|logger\.|logging\.", text):
            evidence.append(f"로깅 사용 파일: {p.name}")
            if status == "취약":
                status = "부분 구현"
            break

    # 보안 이벤트(로그인 실패, 인증 오류 등) 특별 로깅 확인
    all_text = "".join(p.read_text(encoding="utf-8", errors="ignore") for p in root.rglob("*.py"))
    if re.search(r"security|auth_fail|login_fail|intrusion|breach", all_text, re.IGNORECASE):
        evidence.append("보안 이벤트 전용 로깅 존재")
    else:
        evidence.append("보안 이벤트(인증 실패, 접근 시도 등) 전용 로깅 없음")

    return {
        "id": "A09:2021",
        "name": "Security Logging and Monitoring Failures",
        "ko_name": "보안 로깅 및 모니터링 실패",
        "status": status,
        "severity": "중간",
        "evidence": evidence,
        "remediation": "인증 실패/권한 오류 등 보안 이벤트 구조화 로깅, 실시간 알림, 로그 위조 방지(서명/전송) 적용",
    }


def check_a10_ssrf(root: Path) -> dict:
    """A10: Server-Side Request Forgery — 외부 요청 URL 검증 부재."""
    evidence: list[str] = []
    status = "취약"

    for p in root.rglob("*.py"):
        text = p.read_text(encoding="utf-8", errors="ignore")
        if re.search(r"requests\.(get|post|put|delete)|urllib\.request|httpx\.|aiohttp", text):
            evidence.append(f"외부 HTTP 요청 사용 파일: {p.name} — SSRF 위험 (URL 검증 필요)")
            if re.search(r"allow_redirects|validate_url|whitelist|allowlist", text):
                evidence.append(f"URL 검증/리다이렉트 제어 존재: {p.name}")
                if status == "취약":
                    status = "부분 구현"

    if not evidence:
        evidence.append("외부 HTTP 요청 코드 없음 — SSRF 위험 낮음")
        status = "양호"

    return {
        "id": "A10:2021",
        "name": "Server-Side Request Forgery",
        "ko_name": "서버사이드 요청 위조",
        "status": status,
        "severity": "중간",
        "evidence": evidence,
        "remediation": "허용 도메인 화이트리스트, 내부 IP(127.0.0.1, 169.254.x.x 등) 차단, URL 스키마 제한(http/https only)",
    }


# ---------------------------------------------------------------------------
# 감사 실행 및 보고서 생성
# ---------------------------------------------------------------------------

CHECK_FUNCTIONS = {
    "A01:2021": check_a01_access_control,
    "A02:2021": check_a02_cryptographic_failures,
    "A03:2021": check_a03_injection,
    "A04:2021": check_a04_insecure_design,
    "A05:2021": check_a05_security_misconfiguration,
    "A06:2021": check_a06_vulnerable_components,
    "A07:2021": check_a07_auth_failures,
    "A08:2021": check_a08_integrity_failures,
    "A09:2021": check_a09_logging_monitoring,
    "A10:2021": check_a10_ssrf,
}

SEVERITY_ORDER = {"높음": 3, "중간": 2, "낮음": 1}


def run_owasp_audit(root: Path) -> dict:
    """모든 OWASP Top 10 항목을 감사하고 결과를 반환한다."""
    results = []
    for item in _load_owasp_items():
        oid = item["id"]
        check_fn = CHECK_FUNCTIONS.get(oid)
        if check_fn:
            result = check_fn(root)
            # 메타 정보 병합
            result["ko_name"] = item["ko_name"]
            result["description"] = item["description"]
            results.append(result)

    # 요약 통계
    status_counts = {"양호": 0, "부분 구현": 0, "취약": 0}
    for r in results:
        status_counts[r["status"]] = status_counts.get(r["status"], 0) + 1

    high_severity_vulns = [
        r for r in results
        if r["status"] == "취약" and SEVERITY_ORDER.get(r["severity"], 0) >= 3
    ]

    return {
        "audit_date": datetime.now(timezone.utc).isoformat(),
        "standard": "OWASP Top 10 (2021)",
        "total_items": len(results),
        "status_summary": status_counts,
        "high_severity_vulnerabilities": len(high_severity_vulns),
        "results": results,
    }


def write_report(audit: dict, output_path: Path) -> None:
    """감사 결과를 JSON 보고서로 저장한다."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8") as f:
        json.dump(audit, f, ensure_ascii=False, indent=2)
    print(f"OWASP Top 10 감사 보고서 저장: {output_path}")


def print_summary(audit: dict) -> None:
    """감사 요약을 콘솔에 출력한다."""
    print("\n" + "=" * 70)
    print("OWASP Top 10 (2021) 보안 감사 결과")
    print("=" * 70)
    print(f"감사 일시: {audit['audit_date']}")
    print(f"표준: {audit['standard']}")
    print(f"총 항목: {audit['total_items']}")
    print(f"상태 요약: {audit['status_summary']}")
    print(f"높은 심각도 취약점: {audit['high_severity_vulnerabilities']}개")
    print("-" * 70)

    for r in audit["results"]:
        status_icon = {"양호": "✓", "부분 구현": "△", "취약": "✗"}.get(r["status"], "?")
        print(f"  {status_icon} {r['id']} {r['name']} ({r['ko_name']}) — {r['status']} [심각도: {r['severity']}]")
        for ev in r["evidence"][:2]:
            print(f"      - {ev}")
    print("=" * 70 + "\n")


def main(argv: Optional[list[str]] = None) -> int:
    argv = sys.argv[1:] if argv is None else argv
    root = Path(argv[0]) if len(argv) >= 1 else Path.cwd()
    output_path = Path(argv[1]) if len(argv) >= 2 else root / "owasp_audit_report.json"

    if not root.exists():
        print(f"오류: 루트 경로가 존재하지 않습니다: {root}", file=sys.stderr)
        return 1

    audit = run_owasp_audit(root)
    write_report(audit, output_path)
    print_summary(audit)

    # 취약점이 있으면 종료 코드 1 (CI에서 실패 처리 가능)
    if audit["status_summary"].get("취약", 0) > 0:
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
