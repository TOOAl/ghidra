"""
단위 테스트: SafeCodeExecutor (안전 코드 실행기)

검증 항목:
  - 안전한 코드 실행 성공
  - 위험한 import 문 차단
  - 위험한 함수 호출 차단 (open, exec, eval, subprocess 등)
  - 구문 오류 탐지
  - 빈 코드 처리
  - 타임아웃 동작
  - 출력 캡처
  - CodeGenerator.execute_safely 연동
"""

from __future__ import annotations

import pytest

from brain_engine.code_generator import CodeGenerator
from brain_engine.safe_code_executor import (
    SafeCodeExecutor,
    SafeExecutionResult,
    execute_safely,
)


# ---------------------------------------------------------------------------
# 안전한 코드 실행
# ---------------------------------------------------------------------------


def test_execute_safe_code_success():
    """안전한 코드는 정상 실행된다."""
    executor = SafeCodeExecutor()
    result = executor.execute("x = 1 + 2\nprint(x)")
    assert result.success is True
    assert result.executed is True
    assert "3" in result.output


def test_execute_safe_code_with_print():
    """print 출력이 캡처된다."""
    executor = SafeCodeExecutor()
    result = executor.execute('print("안녕하세요")')
    assert result.success is True
    assert "안녕하세요" in result.output


def test_execute_safe_code_with_variables():
    """변수 연산이 정상 실행된다."""
    executor = SafeCodeExecutor()
    result = executor.execute(
        "a = 10\nb = 20\nprint(a + b)"
    )
    assert result.success is True
    assert "30" in result.output


# ---------------------------------------------------------------------------
# 위험한 연산 차단
# ---------------------------------------------------------------------------


def test_block_import():
    """import 문은 차단된다."""
    executor = SafeCodeExecutor()
    result = executor.execute("import os")
    assert result.success is False
    assert result.executed is False
    assert "import" in result.error or "차단" in result.error


def test_block_from_import():
    """from import 문은 차단된다."""
    executor = SafeCodeExecutor()
    result = executor.execute("from os import path")
    assert result.success is False
    assert result.executed is False


def test_block_open():
    """open() 함수는 차단된다."""
    executor = SafeCodeExecutor()
    result = executor.execute("open('/etc/passwd')")
    assert result.success is False
    assert result.executed is False


def test_block_exec():
    """exec() 함수는 차단된다."""
    executor = SafeCodeExecutor()
    result = executor.execute("exec('print(1)')")
    assert result.success is False
    assert result.executed is False


def test_block_eval():
    """eval() 함수는 차단된다."""
    executor = SafeCodeExecutor()
    result = executor.execute("eval('1+1')")
    assert result.success is False
    assert result.executed is False


def test_block_subprocess():
    """subprocess는 차단된다."""
    executor = SafeCodeExecutor()
    result = executor.execute("import subprocess")
    assert result.success is False
    assert result.executed is False


# ---------------------------------------------------------------------------
# 구문 오류
# ---------------------------------------------------------------------------


def test_syntax_error():
    """구문 오류는 탐지된다."""
    executor = SafeCodeExecutor()
    result = executor.execute("def broken(:\n    pass")
    assert result.success is False
    assert result.executed is False


def test_empty_code():
    """빈 코드는 실패한다."""
    executor = SafeCodeExecutor()
    result = executor.execute("")
    assert result.success is False
    assert result.executed is False


# ---------------------------------------------------------------------------
# 전역 편의 함수
# ---------------------------------------------------------------------------


def test_execute_safely_convenience_function():
    """전역 execute_safely 함수가 작동한다."""
    result = execute_safely("print(42)")
    assert result.success is True
    assert "42" in result.output


# ---------------------------------------------------------------------------
# CodeGenerator 연동
# ---------------------------------------------------------------------------


def test_code_generator_execute_safely():
    """CodeGenerator.execute_safely가 작동한다."""
    gen = CodeGenerator()
    result = gen.execute_safely("print('hello from generator')")
    assert isinstance(result, SafeExecutionResult)
    assert result.success is True
    assert "hello from generator" in result.output


def test_code_generator_execute_safely_blocks_dangerous():
    """CodeGenerator.execute_safely는 위험한 코드를 차단한다."""
    gen = CodeGenerator()
    result = gen.execute_safely("import os")
    assert result.success is False
    assert result.executed is False


# ---------------------------------------------------------------------------
# 타임아웃
# ---------------------------------------------------------------------------


def test_timeout():
    """무한 루프는 타임아웃으로 중단된다."""
    executor = SafeCodeExecutor(timeout_seconds=0.5)
    result = executor.execute("while True:\n    pass")
    assert result.success is False
    assert "타임아웃" in result.error
