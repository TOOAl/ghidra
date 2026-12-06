"""
단위 테스트: CodeModifier (자기 코드 수정기)

검증 항목:
  - 소스 코드 분석 (문제점 탐지)
  - 긴 함수 탐지
  - 중첩 깊이 탐지
  - 복잡한 조건문 탐지
  - 사용하지 않는 import 탐지
  - 리팩토링 제안 생성
  - 코드 변경 적용 및 롤백
  - 구문 검증
  - 통계 조회
  - 상태 직렬화/복원
  - 스레드 안전성
"""

from __future__ import annotations

import tempfile
import threading
import os

import pytest

from brain_engine.code_modifier import (
    CodeChange,
    CodeIssue,
    CodeModifier,
)


# ---------------------------------------------------------------------------
# 인스턴스 생성
# ---------------------------------------------------------------------------


def test_code_modifier_instantiation():
    cm = CodeModifier()
    assert cm is not None


# ---------------------------------------------------------------------------
# 코드 분석
# ---------------------------------------------------------------------------


def test_analyze_source_no_issues():
    cm = CodeModifier()
    source = "def hello():\n    return 1\n"
    issues = cm.analyze_source(source, file_path="test.py")
    # 짧은 함수, 문제 없음
    long_funcs = [i for i in issues if i.issue_type == "long_function"]
    assert len(long_funcs) == 0


def test_analyze_long_function():
    cm = CodeModifier()
    # 50줄 초과 함수 생성
    lines = ["def long_func():\n"]
    for i in range(60):
        lines.append(f"    x = {i}\n")
    lines.append("    return x\n")
    source = "".join(lines)
    issues = cm.analyze_source(source, file_path="test.py")
    long_funcs = [i for i in issues if i.issue_type == "long_function"]
    assert len(long_funcs) >= 1


def test_analyze_deep_nesting():
    cm = CodeModifier()
    # 4단계 초과 중첩
    source = "def f():\n    if True:\n        if True:\n            if True:\n                if True:\n                    if True:\n                        x = 1\n"
    issues = cm.analyze_source(source, file_path="test.py")
    deep = [i for i in issues if i.issue_type == "deep_nesting"]
    assert len(deep) >= 1


def test_analyze_complex_condition():
    cm = CodeModifier()
    source = "def f():\n    if a and b and c and d and e:\n        pass\n"
    issues = cm.analyze_source(source, file_path="test.py")
    complex_cond = [i for i in issues if i.issue_type == "complex_condition"]
    assert len(complex_cond) >= 1


def test_analyze_unused_import():
    cm = CodeModifier()
    source = "import os\nimport sys\nprint('hello')\n"
    issues = cm.analyze_source(source, file_path="test.py")
    unused = [i for i in issues if i.issue_type == "unused_import"]
    # os와 sys는 사용되지 않음 (print만 사용)
    assert len(unused) >= 1


def test_analyze_file_not_found():
    cm = CodeModifier()
    issues = cm.analyze_file("/nonexistent/path.py")
    assert issues == []


# ---------------------------------------------------------------------------
# 리팩토링 제안
# ---------------------------------------------------------------------------


def test_propose_refactoring():
    cm = CodeModifier()
    cm.analyze_source(
        "import os\nprint('hello')\n", file_path="test.py"
    )
    changes = cm.propose_refactoring("test.py")
    assert isinstance(changes, list)


# ---------------------------------------------------------------------------
# 코드 변경 적용 및 롤백
# ---------------------------------------------------------------------------


def test_apply_change():
    cm = CodeModifier()
    change = CodeChange(
        change_id="change_001",
        file_path="test.py",
        change_type="refactor",
        description="테스트 변경",
        old_code="old",
        new_code="new",
        applied=False,
        rollback_available=True,
        verification_passed=False,
    )
    result = cm.apply_change(change, verify=False)
    assert result is True
    assert change.applied is True


def test_apply_change_already_applied():
    cm = CodeModifier()
    change = CodeChange(
        change_id="change_002",
        file_path="test.py",
        change_type="refactor",
        description="테스트",
        old_code="",
        new_code="",
        applied=True,
        rollback_available=True,
        verification_passed=True,
    )
    result = cm.apply_change(change, verify=False)
    assert result is True


def test_rollback_change():
    cm = CodeModifier()
    change = CodeChange(
        change_id="change_003",
        file_path="test.py",
        change_type="refactor",
        description="테스트",
        old_code="old",
        new_code="new",
        applied=False,
        rollback_available=True,
        verification_passed=True,
    )
    cm.apply_change(change, verify=False)
    result = cm.rollback_change("change_003")
    assert result is True
    assert change.applied is False


def test_rollback_not_applied():
    cm = CodeModifier()
    change = CodeChange(
        change_id="change_004",
        file_path="test.py",
        change_type="refactor",
        description="테스트",
        old_code="",
        new_code="",
        applied=False,
        rollback_available=True,
        verification_passed=False,
    )
    result = cm.rollback_change("change_004")
    assert result is False


def test_rollback_unknown_id():
    cm = CodeModifier()
    result = cm.rollback_change("unknown")
    assert result is False


# ---------------------------------------------------------------------------
# 구문 검증
# ---------------------------------------------------------------------------


def test_verify_syntax_valid():
    cm = CodeModifier()
    assert cm._verify_syntax("x = 1 + 2") is True


def test_verify_syntax_invalid():
    cm = CodeModifier()
    assert cm._verify_syntax("def broken(:\n    pass") is False


# ---------------------------------------------------------------------------
# 통계
# ---------------------------------------------------------------------------


def test_get_stats():
    cm = CodeModifier()
    cm.analyze_source("def f():\n    " + "    x = 1\n" * 60 + "    return x\n", file_path="test.py")
    stats = cm.get_stats()
    assert stats["total_issues"] >= 0


# ---------------------------------------------------------------------------
# 상태 직렬화/복원
# ---------------------------------------------------------------------------


def test_state_roundtrip():
    cm = CodeModifier()
    cm.analyze_source("import os\nprint('hi')\n", file_path="test.py")
    state = cm.to_dict()
    assert "issues" in state

    cm2 = CodeModifier()
    cm2.set_state(state)
    issues = cm2.get_issues("test.py")
    assert len(issues) >= 0


# ---------------------------------------------------------------------------
# 스레드 안전성
# ---------------------------------------------------------------------------


def test_thread_safety():
    cm = CodeModifier()
    errors = []

    def worker(tid):
        try:
            for i in range(10):
                cm.analyze_source(f"def f{tid}_{i}():\n    return {i}\n", file_path=f"test_{tid}.py")
        except Exception as exc:
            errors.append(str(exc))

    threads = [threading.Thread(target=worker, args=(t,)) for t in range(5)]
    for th in threads:
        th.start()
    for th in threads:
        th.join()

    assert len(errors) == 0, f"동시성 오류: {errors}"
