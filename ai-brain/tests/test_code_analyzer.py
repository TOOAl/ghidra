"""
단위 테스트: CodeAnalyzer (코드 정적 분석기)

검증 항목:
  - Python 소스 코드 파싱 (ast 기반)
  - 함수, 클래스, import 추출
  - 순환 복잡도 계산
  - 코드 메트릭 계산
  - 버그 패턴 탐지 (베어 except, 미사용 import)
  - 미사용/정의되지 않은 변수 탐지
  - 파일 분석
"""

from __future__ import annotations

import tempfile
import os

import pytest

from brain_engine.code_analyzer import (
    CodeAnalyzer,
    AnalysisResult,
    FunctionInfo,
    ClassInfo,
    ImportInfo,
    CodeMetrics,
    BugPattern,
)


# ---------------------------------------------------------------------------
# 테스트 데이터
# ---------------------------------------------------------------------------

SAMPLE_CODE_VALID = '''
"""테스트 모듈 docstring."""

import os
import sys
from typing import List, Optional


def hello(name: str) -> str:
    """인사를 반환한다."""
    return f"Hello, {name}"


def complex_function(x: int) -> int:
    """복잡도가 높은 함수."""
    if x > 0:
        if x > 10:
            return x * 2
        else:
            return x + 1
    elif x == 0:
        return 0
    else:
        return -x


class Calculator:
    """간단한 계산기 클래스."""

    def add(self, a: int, b: int) -> int:
        return a + b

    def multiply(self, a: int, b: int) -> int:
        return a * b


UNUSED_VAR = "이 변수는 사용되지 않음"
'''

SAMPLE_CODE_WITH_BUGS = '''
import unused_module
import os


def buggy_function():
    try:
        x = 1 / 0
    except:
        pass

    y = undefined_var + 1
    return y
'''

SAMPLE_CODE_SYNTAX_ERROR = '''
def broken_function(
    x: int
    # 닫는 괄호 없음
'''


# ---------------------------------------------------------------------------
# 테스트: 인스턴스화
# ---------------------------------------------------------------------------


def test_analyzer_instantiation():
    """CodeAnalyzer 정상 인스턴스화."""
    analyzer = CodeAnalyzer()
    assert analyzer is not None
    assert analyzer.max_complexity_threshold == 10


def test_analyzer_with_config_loader():
    """설정 로더와 함께 인스턴스화."""
    from brain_engine.config_loader import ConfigLoader
    import json
    import tempfile
    import os

    config = {
        "version": "1.0.0",
        "code_analyzer": {
            "max_complexity_threshold": 5,
        },
    }
    with tempfile.NamedTemporaryFile(
        mode="w", suffix=".json", delete=False, encoding="utf-8"
    ) as f:
        json.dump(config, f, ensure_ascii=False)
        path = f.name
    try:
        loader = ConfigLoader(config_path=path, auto_reload=False)
        analyzer = CodeAnalyzer(config_loader=loader)
        assert analyzer.max_complexity_threshold == 5
    finally:
        os.unlink(path)


# ---------------------------------------------------------------------------
# 테스트: 소스 코드 분석
# ---------------------------------------------------------------------------


def test_analyze_valid_code():
    """유효한 Python 코드 분석."""
    analyzer = CodeAnalyzer()
    result = analyzer.analyze(SAMPLE_CODE_VALID, "test_module.py")

    assert result.file_path == "test_module.py"
    # hello, complex_function, add, multiply = 4개 함수
    assert len(result.functions) == 4
    assert len(result.classes) == 1  # Calculator
    assert len(result.imports) >= 3  # os, sys, typing


def test_analyze_function_extraction():
    """함수 정보 추출 검증."""
    analyzer = CodeAnalyzer()
    result = analyzer.analyze(SAMPLE_CODE_VALID, "test_module.py")

    hello_func = next(f for f in result.functions if f.name == "hello")
    assert hello_func.name == "hello"
    assert hello_func.args == ["name"]
    assert hello_func.is_async is False
    assert hello_func.docstring == "인사를 반환한다."
    assert hello_func.complexity == 1  # 단순 함수

    complex_func = next(f for f in result.functions if f.name == "complex_function")
    assert complex_func.complexity > 1  # if/elif 분기 있음


def test_analyze_class_extraction():
    """클래스 정보 추출 검증."""
    analyzer = CodeAnalyzer()
    result = analyzer.analyze(SAMPLE_CODE_VALID, "test_module.py")

    calc_class = next(c for c in result.classes if c.name == "Calculator")
    assert calc_class.name == "Calculator"
    assert "add" in calc_class.methods
    assert "multiply" in calc_class.methods


def test_analyze_import_extraction():
    """import 문 추출 검증."""
    analyzer = CodeAnalyzer()
    result = analyzer.analyze(SAMPLE_CODE_VALID, "test_module.py")

    import_modules = {imp.module for imp in result.imports}
    assert "os" in import_modules
    assert "sys" in import_modules
    assert "typing" in import_modules


# ---------------------------------------------------------------------------
# 테스트: 순환 복잡도
# ---------------------------------------------------------------------------


def test_cyclomatic_complexity():
    """순환 복잡도 계산 검증."""
    analyzer = CodeAnalyzer()
    result = analyzer.analyze(SAMPLE_CODE_VALID, "test_module.py")

    # hello 함수는 복잡도가 1 (단순)
    hello_func = next(f for f in result.functions if f.name == "hello")
    assert hello_func.complexity == 1

    # complex_function은 if/elif로 복잡도가 높음
    complex_func = next(f for f in result.functions if f.name == "complex_function")
    assert complex_func.complexity >= 3

    # max_complexity가 complex_function의 복잡도와 일치
    assert result.metrics.max_complexity == complex_func.complexity


# ---------------------------------------------------------------------------
# 테스트: 코드 메트릭
# ---------------------------------------------------------------------------


def test_code_metrics():
    """코드 메트릭 계산 검증."""
    analyzer = CodeAnalyzer()
    result = analyzer.analyze(SAMPLE_CODE_VALID, "test_module.py")

    assert result.metrics.total_lines > 0
    assert result.metrics.function_count == 4
    assert result.metrics.class_count == 1
    assert result.metrics.import_count >= 3
    assert result.metrics.avg_complexity > 0


# ---------------------------------------------------------------------------
# 테스트: 버그 패턴 탐지
# ---------------------------------------------------------------------------


def test_bare_except_detection():
    """베어 except 블록 탐지."""
    analyzer = CodeAnalyzer()
    result = analyzer.analyze(SAMPLE_CODE_WITH_BUGS, "buggy.py")

    bare_excepts = [b for b in result.bug_patterns if b.type == "bare_except"]
    assert len(bare_excepts) >= 1
    assert bare_excepts[0].severity == "medium"


def test_unused_import_detection():
    """미사용 import 탐지."""
    analyzer = CodeAnalyzer()
    result = analyzer.analyze(SAMPLE_CODE_WITH_BUGS, "buggy.py")

    unused = [b for b in result.bug_patterns if b.type == "unused_import"]
    assert len(unused) >= 1
    assert "unused_module" in str(unused[0].message)


def test_undefined_variable_detection():
    """정의되지 않은 변수 탐지."""
    analyzer = CodeAnalyzer()
    result = analyzer.analyze(SAMPLE_CODE_WITH_BUGS, "buggy.py")

    assert "undefined_var" in result.undefined_variables


# ---------------------------------------------------------------------------
# 테스트: 구문 오류
# ---------------------------------------------------------------------------


def test_syntax_error_detection():
    """구문 오류 탐지."""
    analyzer = CodeAnalyzer()
    result = analyzer.analyze(SAMPLE_CODE_SYNTAX_ERROR, "broken.py")

    syntax_errors = [b for b in result.bug_patterns if b.type == "syntax_error"]
    assert len(syntax_errors) >= 1
    assert syntax_errors[0].severity == "high"


# ---------------------------------------------------------------------------
# 테스트: 파일 분석
# ---------------------------------------------------------------------------


def test_analyze_file():
    """파일 분석."""
    analyzer = CodeAnalyzer()

    with tempfile.NamedTemporaryFile(
        mode="w", suffix=".py", delete=False, encoding="utf-8"
    ) as f:
        f.write(SAMPLE_CODE_VALID)
        path = f.name

    try:
        result = analyzer.analyze_file(path)
        assert result.file_path == path
        assert len(result.functions) == 4
        assert len(result.classes) == 1
    finally:
        os.unlink(path)


def test_analyze_nonexistent_file():
    """존재하지 않는 파일 분석."""
    analyzer = CodeAnalyzer()
    result = analyzer.analyze_file("/nonexistent/path/to/file.py")

    file_errors = [b for b in result.bug_patterns if b.type == "file_error"]
    assert len(file_errors) >= 1


# ---------------------------------------------------------------------------
# 테스트: 데이터 클래스
# ---------------------------------------------------------------------------


def test_function_info_creation():
    """FunctionInfo 데이터 클래스 생성."""
    func = FunctionInfo(
        name="test_func",
        line_start=1,
        line_end=10,
        args=["a", "b"],
        decorators=["staticmethod"],
        is_async=False,
        complexity=3,
        docstring="테스트 함수",
    )
    assert func.name == "test_func"
    assert func.args == ["a", "b"]
    assert func.complexity == 3


def test_class_info_creation():
    """ClassInfo 데이터 클래스 생성."""
    cls = ClassInfo(
        name="TestClass",
        line_start=1,
        line_end=20,
        methods=["method1", "method2"],
        bases=["BaseClass"],
        decorators=["dataclass"],
        docstring="테스트 클래스",
    )
    assert cls.name == "TestClass"
    assert cls.methods == ["method1", "method2"]


def test_import_info_creation():
    """ImportInfo 데이터 클래스 생성."""
    imp = ImportInfo(
        module="os",
        names=["path"],
        line=5,
        is_from_import=True,
    )
    assert imp.module == "os"
    assert imp.names == ["path"]
    assert imp.is_from_import is True


def test_code_metrics_default():
    """CodeMetrics 기본값."""
    metrics = CodeMetrics()
    assert metrics.total_lines == 0
    assert metrics.function_count == 0
    assert metrics.class_count == 0
    assert metrics.avg_complexity == 0.0


def test_bug_pattern_creation():
    """BugPattern 데이터 클래스 생성."""
    bug = BugPattern(
        type="unused_import",
        line=10,
        message="미사용 import: 'foo'",
        severity="low",
    )
    assert bug.type == "unused_import"
    assert bug.line == 10
    assert bug.severity == "low"


# ---------------------------------------------------------------------------
# 테스트: 비동기 함수
# ---------------------------------------------------------------------------


def test_async_function_detection():
    """비동기 함수 탐지."""
    code = '''
async def async_hello():
    return "hello"
'''
    analyzer = CodeAnalyzer()
    result = analyzer.analyze(code, "async_test.py")

    assert len(result.functions) == 1
    assert result.functions[0].name == "async_hello"
    assert result.functions[0].is_async is True