"""
안전 코드 실행기 (Safe Code Executor)

코드 생성기에서 생성된 코드를 샌드박스 환경에서 안전하게 실행한다.
위험한 연산(import, 파일 접근, 네트워크, 서브프로세스 등)을 차단하고,
제한된 내장 함수와 타임아웃 내에서만 실행한다.

순수 Python 표준 라이브러리만 사용한다.
"""

from __future__ import annotations

import ast
import threading
import types
from dataclasses import dataclass, field
from typing import Optional


@dataclass
class SafeExecutionResult:
    """안전 실행 결과."""

    success: bool
    output: Optional[str] = None
    error: Optional[str] = None
    executed: bool = False
    reason: str = ""


class SafeCodeExecutor:
    """
    생성된 코드를 안전하게 실행하는 샌드박스.

    위험한 내장 함수와 문장을 차단하고,
    타임아웃 내에서만 코드를 실행한다.
    """

    # 허용하지 않는 내장 함수 목록
    _BLOCKED_BUILTINS = {
        "__import__",
        "open",
        "exec",
        "eval",
        "compile",
        "breakpoint",
        "help",
        "exit",
        "quit",
        "copyright",
        "credits",
        "license",
    }

    # 허용하지 않는 ast 노드 타입
    _BLOCKED_NODE_TYPES = {
        ast.Import,
        ast.ImportFrom,
    }

    # 위험한 함수 호출 패턴 (이름 기반)
    _BLOCKED_CALL_NAMES = {
        "__import__",
        "open",
        "exec",
        "eval",
        "compile",
        "subprocess",
        "os.system",
        "os.popen",
        "socket",
        "urllib",
        "requests",
        "httpx",
    }

    # 기본 허용 내장 함수 (안전한 subset)
    _SAFE_BUILTINS = {
        "print",
        "len",
        "str",
        "int",
        "float",
        "bool",
        "list",
        "dict",
        "tuple",
        "set",
        "sum",
        "max",
        "min",
        "abs",
        "round",
        "range",
        "enumerate",
        "zip",
        "map",
        "filter",
        "sorted",
        "reversed",
        "any",
        "all",
        "isinstance",
        "issubclass",
        "hasattr",
        "getattr",
        "setattr",
        "type",
        "id",
        "hash",
        "repr",
        "ascii",
        "bin",
        "hex",
        "oct",
        "chr",
        "ord",
        "slice",
        "property",
        "staticmethod",
        "classmethod",
        "super",
        "dir",
        "vars",
    }

    def __init__(
        self,
        timeout_seconds: float = 5.0,
        max_output_length: int = 10000,
    ) -> None:
        """
        SafeCodeExecutor 초기화.

        Args:
            timeout_seconds: 실행 타임아웃 (초)
            max_output_length: 출력 최대 길이 (문자)
        """
        self.timeout_seconds = max(0.1, timeout_seconds)
        self.max_output_length = max(100, max_output_length)
        self._lock = threading.Lock()

    # ------------------------------------------------------------------
    # 정적 위험 분석
    # ------------------------------------------------------------------

    def _has_dangerous_nodes(self, tree: ast.AST) -> Optional[str]:
        """AST에서 위험한 노드를 탐지한다."""
        for node in ast.walk(tree):
            if type(node) in self._BLOCKED_NODE_TYPES:
                if isinstance(node, ast.Import):
                    names = ", ".join(alias.name for alias in node.names)
                    return f"import 문 차단: {names}"
                if isinstance(node, ast.ImportFrom):
                    return f"from import 차단: {node.module or ''}"
        return None

    def _has_dangerous_calls(self, source: str) -> Optional[str]:
        """소스 코드에서 위험한 함수 호출을 탐지한다."""
        source_lower = source.lower()
        for blocked in self._BLOCKED_CALL_NAMES:
            if blocked in source_lower:
                return f"위험한 함수 호출 차단: {blocked}"
        return None

    def _create_safe_builtins(self) -> dict:
        """제한된 내장 함수 딕셔너리를 생성한다."""
        import builtins

        safe: dict = {}
        for name in self._SAFE_BUILTINS:
            obj = getattr(builtins, name, None)
            if obj is not None:
                safe[name] = obj
        return safe

    # ------------------------------------------------------------------
    # 실행
    # ------------------------------------------------------------------

    def _run_with_timeout(
        self,
        code_obj: types.CodeType,
        safe_builtins: dict,
    ) -> tuple[Optional[str], Optional[str]]:
        """
        타임아웃 제약 하에 코드를 실행한다.

        Returns:
            (output, error) 튜플
        """
        output_capture: list[str] = []
        error_capture: list[str] = []

        # print 출력을 캡처하기 위한 대체 함수
        def safe_print(*args, **kwargs):
            parts = [str(a) for a in args]
            sep = kwargs.get("sep", " ")
            end = kwargs.get("end", "\n")
            output_capture.append(sep.join(parts) + end)

        safe_builtins["print"] = safe_print

        # 전역/지역 네임스페이스
        globals_dict = {"__builtins__": safe_builtins}
        locals_dict: dict = {}

        # 타임아웃 핸들러
        timeout_occurred = threading.Event()

        def target():
            try:
                exec(code_obj, globals_dict, locals_dict)
            except Exception as exc:  # noqa: BLE001 - 실행 오류 캡처
                error_capture.append(str(exc))

        thread = threading.Thread(target=target, daemon=True)
        thread.start()
        thread.join(timeout=self.timeout_seconds)

        if thread.is_alive():
            timeout_occurred.set()
            return None, f"실행 타임아웃 ({self.timeout_seconds}초 초과)"

        output = "".join(output_capture)
        if len(output) > self.max_output_length:
            output = output[: self.max_output_length] + "... (잘림)"

        error = error_capture[0] if error_capture else None
        return output, error

    def execute(
        self,
        code: str,
        timeout_seconds: Optional[float] = None,
    ) -> SafeExecutionResult:
        """
        코드를 안전하게 실행한다.

        Args:
            code: 실행할 Python 코드
            timeout_seconds: 타임아웃 초 (생략 시 생성자 값 사용)

        Returns:
            SafeExecutionResult: 실행 결과
        """
        timeout = (
            self.timeout_seconds
            if timeout_seconds is None
            else max(0.1, timeout_seconds)
        )

        with self._lock:
            # 1단계: 빈 코드 검사
            if not code or not code.strip():
                return SafeExecutionResult(
                    success=False,
                    error="빈 코드입니다.",
                    executed=False,
                    reason="empty_code",
                )

            # 2단계: 구문 검사
            try:
                tree = ast.parse(code)
            except SyntaxError as exc:
                return SafeExecutionResult(
                    success=False,
                    error=f"구문 오류: {exc.msg} (줄 {exc.lineno})",
                    executed=False,
                    reason="syntax_error",
                )

            # 3단계: 위험한 AST 노드 탐지
            danger = self._has_dangerous_nodes(tree)
            if danger is not None:
                return SafeExecutionResult(
                    success=False,
                    error=danger,
                    executed=False,
                    reason="dangerous_ast",
                )

            # 4단계: 위험한 함수 호출 탐지
            danger = self._has_dangerous_calls(code)
            if danger is not None:
                return SafeExecutionResult(
                    success=False,
                    error=danger,
                    executed=False,
                    reason="dangerous_call",
                )

            # 5단계: 컴파일 및 실행
            try:
                code_obj = compile(code, "<safe_exec>", "exec")
            except Exception as exc:
                return SafeExecutionResult(
                    success=False,
                    error=f"컴파일 오류: {exc}",
                    executed=False,
                    reason="compile_error",
                )

            # 6단계: 안전한 내장 함수 환경에서 실행
            safe_builtins = self._create_safe_builtins()
            output, error = self._run_with_timeout(code_obj, safe_builtins)

            if error is not None:
                return SafeExecutionResult(
                    success=False,
                    error=error,
                    executed=True,
                    reason="runtime_error",
                )

            return SafeExecutionResult(
                success=True,
                output=output,
                executed=True,
                reason="ok",
            )


# 편의 함수: 단일 실행
_executor = SafeCodeExecutor()


def execute_safely(
    code: str,
    timeout_seconds: Optional[float] = None,
) -> SafeExecutionResult:
    """
    코드를 안전하게 실행한다 (전역 인스턴스 사용).

    Args:
        code: 실행할 Python 코드
        timeout_seconds: 타임아웃 초

    Returns:
        SafeExecutionResult: 실행 결과
    """
    return _executor.execute(code, timeout_seconds)
