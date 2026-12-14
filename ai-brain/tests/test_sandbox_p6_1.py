"""Phase 6-1: Sandbox tests."""

from brain_engine.self_learning.sandbox import (
    ALLOWED_BUILTINS,
    DEFAULT_BLOCKED_IMPORTS,
    DEFAULT_TIMEOUT_SEC,
    PatchValidator,
    SandboxConfig,
    SandboxExecutor,
    SandboxResult,
    create_patch_validator,
    create_sandbox_executor,
    detect_import_violations,
)


def test_detect_import_violations_safe() -> None:
    """안전한 임포트는 위반이 아니다."""
    code = "import json\nimport math\nx = 1 + 1"
    violations = detect_import_violations(code)
    assert violations == []


def test_detect_import_violations_blocked() -> None:
    """차단된 임포트는 위반이다."""
    code = "import os\nimport socket\nx = 1"
    violations = detect_import_violations(code)
    assert len(violations) >= 2
    assert any("import os" in v for v in violations)
    assert any("import socket" in v for v in violations)


def test_detect_import_violations_from_import() -> None:
    """from-import 차단 모듈도 탐지한다."""
    code = "from os import path\nx = 1"
    violations = detect_import_violations(code)
    assert len(violations) >= 1


def test_sandbox_execute_safe_code() -> None:
    """안전한 코드는 성공적으로 실행된다."""
    executor = create_sandbox_executor()
    result = executor.execute("x = 1 + 1\nprint(x)")
    assert result.success is True
    assert result.exit_code == 0
    assert "2" in result.stdout


def test_sandbox_execute_blocked_import() -> None:
    """차단된 임포트 코드는 실행 실패."""
    executor = create_sandbox_executor()
    result = executor.execute("import os\nprint(os.listdir('/'))")
    assert result.success is False
    assert len(result.import_violations) > 0


def test_sandbox_execute_timeout() -> None:
    """타임아웃 코드는 실패."""
    executor = create_sandbox_executor(timeout_sec=1.0)
    result = executor.execute("import time\ntime.sleep(10)")
    assert result.success is False
    assert result.timed_out is True


def test_sandbox_result_to_dict() -> None:
    """SandboxResult가 딕셔너리로 변환된다."""
    r = SandboxResult(
        success=True, exit_code=0, stdout="hello", stderr="",
        execution_time_sec=0.5, timed_out=False,
        import_violations=[],
    )
    d = r.to_dict()
    assert d["success"] is True
    assert d["exit_code"] == 0
    assert d["stdout"] == "hello"


def test_sandbox_config_defaults() -> None:
    """SandboxConfig 기본값이 설정된다."""
    config = SandboxConfig()
    assert config.timeout_sec == DEFAULT_TIMEOUT_SEC
    assert config.blocked_imports == DEFAULT_BLOCKED_IMPORTS
    assert config.allowed_builtins == ALLOWED_BUILTINS


def test_patch_validator_before_apply_safe() -> None:
    """안전한 패치는 before_apply 검증을 통과한다."""
    validator = create_patch_validator()
    original = "x = 1\n"
    new = "x = 2\nprint(x)"
    result = validator.validate_patch_before_apply(original, new)
    assert result.success is True


def test_patch_validator_before_apply_unsafe() -> None:
    """위험한 패치는 before_apply 검증에 실패한다."""
    validator = create_patch_validator()
    original = "x = 1\n"
    new = "import os\nos.remove('/tmp/test')\n"
    result = validator.validate_patch_before_apply(original, new)
    assert result.success is False
    assert len(result.import_violations) > 0


def test_patch_validator_stats() -> None:
    """검증기 통계가 동작한다."""
    validator = create_patch_validator()
    validator.validate_patch_before_apply("x = 1\n", "x = 2\n")
    validator.validate_patch_before_apply("x = 1\n", "import os\n")
    stats = validator.get_stats()
    assert stats["total"] == 2
    assert stats["success_count"] == 1
    assert stats["failure_count"] == 1
    assert stats["success_rate"] == 0.5


def test_patch_validator_history() -> None:
    """검증 이력이 기록된다."""
    validator = create_patch_validator()
    validator.validate_patch_before_apply("x = 1\n", "x = 2\n")
    history = validator.get_validation_history()
    assert len(history) == 1
    assert history[0]["stage"] == "before_apply"
    assert history[0]["success"] is True


def test_create_sandbox_executor() -> None:
    """팩토리 함수가 동작한다."""
    executor = create_sandbox_executor(timeout_sec=3.0)
    assert isinstance(executor, SandboxExecutor)
    assert executor.config.timeout_sec == 3.0


def test_create_patch_validator() -> None:
    """팩토리 함수가 동작한다."""
    validator = create_patch_validator()
    assert isinstance(validator, PatchValidator)


def test_allowed_builtins_constant() -> None:
    """허용된 내장 함수 상수가 정의된다."""
    assert isinstance(ALLOWED_BUILTINS, frozenset)
    assert "print" in ALLOWED_BUILTINS
    assert "len" in ALLOWED_BUILTINS


def test_blocked_imports_constant() -> None:
    """차단된 임포트 상수가 정의된다."""
    assert isinstance(DEFAULT_BLOCKED_IMPORTS, frozenset)
    assert "os" in DEFAULT_BLOCKED_IMPORTS
    assert "socket" in DEFAULT_BLOCKED_IMPORTS


def test_sandbox_execute_with_context() -> None:
    """컨텍스트 변수가 주입되어 실행된다."""
    executor = create_sandbox_executor()
    result = executor.execute("print(y)", context={"y": 42})
    assert result.success is True
    assert "42" in result.stdout


def test_sandbox_execute_syntax_error() -> None:
    """구문 오류 코드는 실패."""
    executor = create_sandbox_executor()
    result = executor.execute("this is not valid python!!!")
    assert result.success is False
