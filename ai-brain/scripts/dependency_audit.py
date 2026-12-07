#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
의존성 취약점 스캔 스크립트 (Dependency Audit Script)

ai-brain 프로젝트의 requirements.txt에 명시된 패키지들의
알려진 취약점을 pip-audit로 스캔한다.

실행 방법:
    python scripts/dependency_audit.py
"""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path


REQUIREMENTS_PATH = Path(__file__).resolve().parent.parent / "requirements.txt"


def run_pip_audit(requirements_path: Path) -> dict:
    """pip-audit를 실행하여 의존성 취약점을 스캔한다.

    Args:
        requirements_path: requirements.txt 파일 경로

    Returns:
        스캔 결과 딕셔너리 (취약점 목록, 종료 코드 등)
    """
    if not requirements_path.exists():
        return {
            "success": False,
            "error": f"requirements.txt 파일을 찾을 수 없습니다: {requirements_path}",
            "vulnerabilities": [],
        }

    try:
        result = subprocess.run(
            ["pip-audit", "-r", str(requirements_path), "--format", "json"],
            capture_output=True,
            text=True,
            timeout=120,
        )

        if result.returncode == 0:
            # 취약점 없음 또는 스캔 성공
            try:
                audit_data = json.loads(result.stdout) if result.stdout.strip() else {}
            except json.JSONDecodeError:
                audit_data = {}

            return {
                "success": True,
                "vulnerabilities": audit_data.get("vulnerabilities", []),
                "dependency_count": len(audit_data.get("dependencies", [])),
                "stdout": result.stdout,
            }
        else:
            # pip-audit가 비정상 종료 (예: 취약점 발견 시 종료 코드 1)
            try:
                audit_data = json.loads(result.stdout) if result.stdout.strip() else {}
            except json.JSONDecodeError:
                audit_data = {}

            return {
                "success": False,
                "vulnerabilities": audit_data.get("vulnerabilities", []),
                "error": result.stderr,
                "stdout": result.stdout,
            }

    except subprocess.TimeoutExpired:
        return {
            "success": False,
            "error": "pip-audit 실행 시간이 초과되었습니다 (120초)",
            "vulnerabilities": [],
        }
    except FileNotFoundError:
        return {
            "success": False,
            "error": "pip-audit가 설치되어 있지 않습니다. 'pip install pip-audit'로 설치하세요.",
            "vulnerabilities": [],
        }


def main() -> None:
    print("=" * 60)
    print("의존성 취약점 스캔 (Dependency Audit)")
    print("=" * 60)
    print(f"대상 파일: {REQUIREMENTS_PATH}")

    result = run_pip_audit(REQUIREMENTS_PATH)

    if not result["success"]:
        print(f"오류: {result.get('error', '알 수 없는 오류')}")
        if result.get("stdout"):
            print(f"stdout: {result['stdout']}")
        sys.exit(1)

    vulnerabilities = result.get("vulnerabilities", [])

    if vulnerabilities:
        print(f"\n경고: {len(vulnerabilities)}개의 알려진 취약점이 발견되었습니다.")
        for vuln in vulnerabilities:
            print(f"  - {vuln.get('package', 'unknown')} "
                  f"{vuln.get('version', 'unknown')}: "
                  f"{vuln.get('id', 'unknown ID')}")
        sys.exit(1)
    else:
        print("\n✅ 알려진 취약점이 발견되지 않았습니다.")
        print(f"  검사된 의존성 수: {result.get('dependency_count', 'N/A')}")
        sys.exit(0)


if __name__ == "__main__":
    main()
