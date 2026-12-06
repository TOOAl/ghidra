"""
단위 테스트: CodeGenerator (코드 생성 지원 엔진)

검증 항목:
  - 인스턴스 생성 및 설정 로더 연동
  - 함수 스켈레톤 생성 (매개변수, 반환 타입, 본문)
  - 클래스 스켈레톤 생성 (메서드, 상속)
  - 모듈 스켈레톤 생성 (import, 함수, 클래스 포함)
  - 의도 기반 코드 생성 (한국어/영어 키워드)
  - 인식 불가 의도 처리
  - 생성 코드 구문 검증 (유효/무효/빈 코드)
  - CodeSnippet / GenerationResult 구조
  - 생성 이력 및 템플릿 조회
  - 스레드 안전성
"""

from __future__ import annotations

import threading

import pytest

from brain_engine.code_generator import (
    CodeGenerator,
    CodeSnippet,
    GenerationRequest,
    GenerationResult,
)


class FixedConfigLoader:
    """테스트용 설정 로더."""

    def get_str(self, section: str, key: str, default: str) -> str:
        return default


# ---------------------------------------------------------------------------
# 인스턴스 생성
# ---------------------------------------------------------------------------


def test_code_generator_instantiation():
    """코드 생성기 인스턴스 생성."""
    gen = CodeGenerator()
    assert gen is not None
    assert gen.default_indent == "    "


def test_code_generator_with_config_loader():
    """설정 로더 연동."""
    gen = CodeGenerator(config_loader=FixedConfigLoader())
    assert gen.default_indent == "    "


# ---------------------------------------------------------------------------
# 함수 생성
# ---------------------------------------------------------------------------


def test_generate_function_basic():
    """기본 함수 생성."""
    gen = CodeGenerator()
    snippet = gen.generate_function("hello")
    assert isinstance(snippet, CodeSnippet)
    assert "def hello()" in snippet.code
    assert snippet.language == "python"
    assert snippet.is_valid is True


def test_generate_function_with_params_and_return():
    """매개변수와 반환 타입이 있는 함수 생성."""
    gen = CodeGenerator()
    snippet = gen.generate_function(
        "add", params=["a: int", "b: int"], returns="int",
        description="두 수를 더한다.", body="return a + b",
    )
    assert "def add(a: int, b: int) -> int:" in snippet.code
    assert "return a + b" in snippet.code
    assert snippet.is_valid is True


def test_generate_function_compiles():
    """생성된 함수가 실제 구문 검사를 통과한다."""
    gen = CodeGenerator()
    snippet = gen.generate_function(
        "greet", params=["name: str"], returns="str",
        body='return f"Hello, {name}"',
    )
    compiled = compile(snippet.code, "<gen>", "exec")
    assert compiled is not None


def test_generate_function_description_in_docstring():
    """설명이 docstring에 포함된다."""
    gen = CodeGenerator()
    snippet = gen.generate_function("foo", description="foo 수행 함수.")
    assert "foo 수행 함수." in snippet.code


# ---------------------------------------------------------------------------
# 클래스 생성
# ---------------------------------------------------------------------------


def test_generate_class_basic():
    """기본 클래스 생성."""
    gen = CodeGenerator()
    snippet = gen.generate_class("Calculator")
    assert "class Calculator:" in snippet.code
    assert snippet.is_valid is True


def test_generate_class_with_methods_and_bases():
    """메서드와 상속이 있는 클래스 생성."""
    gen = CodeGenerator()
    snippet = gen.generate_class(
        "Worker",
        methods=["def work(self):\n        print('working')"],
        bases=["Base"],
        description="작업자 클래스.",
    )
    assert "class Worker(Base):" in snippet.code
    assert "def work(self):" in snippet.code
    assert snippet.is_valid is True


# ---------------------------------------------------------------------------
# 모듈 생성
# ---------------------------------------------------------------------------


def test_generate_module():
    """모듈 스켈레톤 생성."""
    gen = CodeGenerator()
    fn = gen.generate_function("main", body="print('hi')")
    snippet = gen.generate_module(
        functions=[fn],
        imports=["import os", "import sys"],
        description="테스트 모듈.",
    )
    assert '"""' in snippet.code
    assert "테스트 모듈." in snippet.code
    assert "import os" in snippet.code
    assert "def main():" in snippet.code
    assert snippet.is_valid is True


# ---------------------------------------------------------------------------
# 의도 기반 생성
# ---------------------------------------------------------------------------


def test_generate_from_intent_greet_korean():
    """한국어 인사 의도 생성."""
    gen = CodeGenerator()
    snippet = gen.generate_from_intent("사용자에게 인사를 건넨다.", name="greet_user")
    assert "def greet_user(name: str) -> str:" in snippet.code
    assert snippet.is_valid is True


def test_generate_from_intent_add_english():
    """영어 add 의도 생성."""
    gen = CodeGenerator()
    snippet = gen.generate_from_intent("add two numbers", name="add")
    assert "def add(a: int, b: int) -> int:" in snippet.code
    assert "return a + b" in snippet.code
    assert snippet.is_valid is True


def test_generate_from_intent_calculate():
    """계산 의도 생성."""
    gen = CodeGenerator()
    snippet = gen.generate_from_intent("두 수를 계산한다.", name="calc")
    assert "def calc(a: float, b: float) -> float:" in snippet.code
    assert snippet.is_valid is True


def test_generate_from_intent_read_file():
    """파일 읽기 의도 생성."""
    gen = CodeGenerator()
    snippet = gen.generate_from_intent("파일 읽기", name="read_text")
    assert "def read_text(path: str) -> str:" in snippet.code
    assert "open(" in snippet.code
    assert snippet.is_valid is True


def test_generate_from_intent_write_file():
    """파일 쓰기 의도 생성."""
    gen = CodeGenerator()
    snippet = gen.generate_from_intent("파일 쓰기", name="write_text")
    assert "def write_text(path: str, content: str) -> None:" in snippet.code
    assert snippet.is_valid is True


def test_generate_from_intent_check():
    """확인 의도 생성."""
    gen = CodeGenerator()
    snippet = gen.generate_from_intent("값을 확인한다.", name="is_valid_value")
    assert "def is_valid_value(value) -> bool:" in snippet.code
    assert snippet.is_valid is True


# ---------------------------------------------------------------------------
# 다국어 코드 생성
# ---------------------------------------------------------------------------


def test_generate_from_intent_javascript():
    """JavaScript 코드 생성."""
    gen = CodeGenerator()
    snippet = gen.generate_from_intent(
        "add two numbers", name="add", language="javascript"
    )
    assert "function add(a, b)" in snippet.code
    assert "return a + b;" in snippet.code
    assert snippet.language == "javascript"
    assert snippet.is_valid is True


def test_generate_from_intent_cpp():
    """C++ 코드 생성."""
    gen = CodeGenerator()
    snippet = gen.generate_from_intent(
        "add two numbers", name="add", language="cpp"
    )
    assert "int add(int a, int b)" in snippet.code
    assert "return a + b;" in snippet.code
    assert snippet.language == "cpp"
    assert snippet.is_valid is True


def test_generate_from_intent_java():
    """Java 코드 생성."""
    gen = CodeGenerator()
    snippet = gen.generate_from_intent(
        "add two numbers", name="add", language="java"
    )
    assert "public static int add(int a, int b)" in snippet.code
    assert "return a + b;" in snippet.code
    assert snippet.language == "java"
    assert snippet.is_valid is True


def test_generate_from_intent_greet_javascript():
    """JavaScript 인사 코드 생성."""
    gen = CodeGenerator()
    snippet = gen.generate_from_intent(
        "사용자에게 인사를 건넨다.", name="greet_user", language="javascript"
    )
    assert "function greet_user(name)" in snippet.code
    assert "안녕하세요" in snippet.code
    assert snippet.language == "javascript"
    assert snippet.is_valid is True


def test_generate_from_intent_unsupported_language():
    """지원하지 않는 언어는 기본 스켈레톤과 오류."""
    gen = CodeGenerator()
    snippet = gen.generate_from_intent(
        "add two numbers", name="add", language="rust"
    )
    assert snippet.language == "rust"
    assert snippet.is_valid is False
    assert len(snippet.errors) >= 1


def test_get_supported_languages():
    """지원 언어 목록 조회."""
    gen = CodeGenerator()
    languages = gen.get_supported_languages()
    assert "python" in languages
    assert "javascript" in languages
    assert "cpp" in languages
    assert "java" in languages


def test_get_language_extension():
    """언어별 파일 확장자 조회."""
    gen = CodeGenerator()
    assert gen.get_language_extension("python") == ".py"
    assert gen.get_language_extension("javascript") == ".js"
    assert gen.get_language_extension("cpp") == ".cpp"
    assert gen.get_language_extension("java") == ".java"
    assert gen.get_language_extension("rust") is None


def test_get_multilang_templates():
    """다국어 템플릿 조회."""
    gen = CodeGenerator()
    templates = gen.get_multilang_templates()
    assert "greet" in templates
    assert "python" in templates["greet"]
    assert "javascript" in templates["greet"]


def test_validate_javascript_code():
    """JavaScript 코드 검증."""
    gen = CodeGenerator()
    snippet = gen.validate_code(
        "function add(a, b) { return a + b; }", language="javascript"
    )
    assert snippet.language == "javascript"
    assert snippet.is_valid is True


def test_validate_javascript_braces_mismatch():
    """JavaScript 중괄호 불균형 탐지."""
    gen = CodeGenerator()
    snippet = gen.validate_code("function add(a, b) { return a + b;", language="javascript")
    assert snippet.is_valid is False
    assert len(snippet.errors) >= 1


def test_validate_java_class_required():
    """Java 클래스 정의 필요 검증."""
    gen = CodeGenerator()
    snippet = gen.validate_code("public static void main() {}", language="java")
    assert snippet.is_valid is False
    assert any("클래스" in e for e in snippet.errors)


def test_generate_function_with_language():
    """언어 지정 함수 생성."""
    gen = CodeGenerator()
    snippet = gen.generate_function(
        "add", params=["a", "b"], language="javascript"
    )
    assert "function add" in snippet.code or "def add" in snippet.code
    assert snippet.language == "javascript"


def test_generate_class_with_language():
    """언어 지정 클래스 생성."""
    gen = CodeGenerator()
    snippet = gen.generate_class("Calculator", language="java")
    assert "public class Calculator" in snippet.code or "class Calculator" in snippet.code
    assert snippet.language == "java"


def test_generate_module_with_language():
    """언어 지정 모듈 생성."""
    gen = CodeGenerator()
    snippet = gen.generate_module(
        description="테스트 모듈", language="cpp"
    )
    assert snippet.language == "cpp"
    assert snippet.is_valid is True


def test_generate_from_intent_unknown():
    """인식 불가 의도는 기본 스켈레톤과 오류 표시."""
    gen = CodeGenerator()
    snippet = gen.generate_from_intent("불가능한 초월 현상을 구현한다.")
    assert snippet.is_valid is False
    assert len(snippet.errors) >= 1
    assert snippet.code.strip() != ""


# ---------------------------------------------------------------------------
# 코드 검증
# ---------------------------------------------------------------------------


def test_validate_code_valid():
    """유효한 코드 검증 통과."""
    gen = CodeGenerator()
    snippet = gen.validate_code("x = 1 + 2\nprint(x)")
    assert snippet.is_valid is True
    assert snippet.errors == []


def test_validate_code_invalid():
    """무효한 코드 검증 실패."""
    gen = CodeGenerator()
    snippet = gen.validate_code("def broken(:\n    pass")
    assert snippet.is_valid is False
    assert len(snippet.errors) >= 1


def test_validate_code_empty():
    """빈 코드는 검증 실패."""
    gen = CodeGenerator()
    snippet = gen.validate_code("")
    assert snippet.is_valid is False
    assert any("빈" in e for e in snippet.errors)


# ---------------------------------------------------------------------------
# 구조 및 이력
# ---------------------------------------------------------------------------


def test_code_snippet_structure():
    """CodeSnippet 필드 구조."""
    snip = CodeSnippet(
        language="python", code="x = 1", description="d", is_valid=True, errors=[]
    )
    assert snip.language == "python"
    assert snip.code == "x = 1"
    assert snip.is_valid is True


def test_generation_request_structure():
    """GenerationRequest 필드 구조."""
    req = GenerationRequest(
        intent="function", name="f", description="d",
        params=["x"], returns="int",
    )
    assert req.intent == "function"
    assert req.name == "f"


def test_generation_result_structure():
    """GenerationResult 필드 구조."""
    req = GenerationRequest(intent="function", name="f", description="d")
    snip = CodeSnippet("python", "pass", "d", True, [])
    result = GenerationResult(request=req, snippet=snip, timestamp=123.0)
    assert result.timestamp == 123.0


def test_get_templates_non_empty():
    """템플릿 목록이 비어 있지 않다."""
    gen = CodeGenerator()
    templates = gen.get_templates()
    assert len(templates) >= 1
    assert "greet" in templates


def test_history_tracking():
    """생성 이력이 추적된다."""
    gen = CodeGenerator()
    gen.generate_function("a")
    gen.generate_class("B")
    assert len(gen.get_history()) == 2


def test_clear_history():
    """이력 초기화."""
    gen = CodeGenerator()
    gen.generate_function("a")
    gen.clear_history()
    assert len(gen.get_history()) == 0


# ---------------------------------------------------------------------------
# 스레드 안전성
# ---------------------------------------------------------------------------


def test_thread_safety_concurrent_generate():
    """동시 생성 호출 안전성."""
    gen = CodeGenerator()
    errors = []

    def worker(thread_id: int):
        try:
            for i in range(10):
                gen.generate_function(f"fn_{thread_id}_{i}")
                gen.generate_from_intent("add two numbers", name=f"add_{thread_id}_{i}")
        except Exception as exc:  # pragma: no cover - 방어 코드
            errors.append(str(exc))

    threads = [threading.Thread(target=worker, args=(t,)) for t in range(5)]
    for th in threads:
        th.start()
    for th in threads:
        th.join()

    assert len(errors) == 0, f"동시성 오류: {errors}"
    assert len(gen.get_history()) == 100
