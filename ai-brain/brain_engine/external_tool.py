"""
외부 도구 연동 모듈 (External Tool Integration)

두뇌가 안전하게 외부 시스템(웹 검색, 계산기, 파일 시스템, API 등)과
상호작용할 수 있도록 권한 기반 샌드박스를 제공한다.
외부 라이브러리 없이 순수 Python 표준 라이브러리만 사용한다.

주요 기능:
  - 도구 등록 및 권한 관리 (화이트리스트 기반)
  - 안전한 외부 명령 실행 (타임아웃, 화이트리스트 필터링)
  - 웹 검색 연동 인터페이스
  - 파일 시스템 안전한 접근 (지정 디렉토리 내만)
  - 도구 사용 이력 및 감사 로그
  - 스레드 안전성 (RLock 사용)

순수 Python 구현, 외부 의존 없음.
"""

from __future__ import annotations

import os
import subprocess
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional


@dataclass
class ToolPermission:
    """도구 사용 권한."""

    tool_name: str
    allowed: bool = True
    max_calls_per_minute: int = 60
    allowed_paths: list[str] = field(default_factory=list)
    allowed_domains: list[str] = field(default_factory=list)
    timeout_seconds: float = 10.0


@dataclass
class ToolCallResult:
    """도구 호출 결과."""

    tool_name: str
    success: bool
    output: Optional[str] = None
    error: Optional[str] = None
    execution_time_ms: float = 0.0
    timestamp: float = field(default_factory=time.time)


@dataclass
class ToolCallLog:
    """도구 호출 로그."""

    tool_name: str
    arguments: dict
    result: ToolCallResult
    user_id: Optional[str] = None


class ExternalToolManager:
    """
    외부 도구 관리자.

    등록된 도구만 사용할 수 있으며, 각 도구별로 권한과 호출 제한을
    두어 안전한 외부 연동을 보장한다. 스레드 안전성을 위해 RLock을 사용한다.
    """

    def __init__(
        self,
        config_loader: Optional[object] = None,
        safe_workspace: Optional[str] = None,
    ) -> None:
        """
        ExternalToolManager 초기화.

        Args:
            config_loader: 설정 로더 인스턴스 (선택)
            safe_workspace: 안전한 작업 디렉토리 (파일 접근 제한용)
        """
        self.config_loader = config_loader
        self.safe_workspace = (
            Path(safe_workspace).resolve() if safe_workspace else None
        )
        self._lock = threading.RLock()

        # 도구 등록소 (이름 -> 권한)
        self._tools: dict[str, ToolPermission] = {}

        # 호출 제한 추적 (이름 -> [(타임스탬프, ...)])
        self._call_history: dict[str, list[float]] = {}

        # 감사 로그
        self._audit_log: list[ToolCallLog] = []
        self._max_audit_log = 10000

        # 기본 도구 등록
        self._register_builtin_tools()

    def _register_builtin_tools(self) -> None:
        """기본 내장 도구를 등록한다."""
        # 수학 계산기 (읽기 전용, 안전)
        self.register_tool(
            "calculator",
            ToolPermission(
                tool_name="calculator",
                allowed=True,
                max_calls_per_minute=120,
                timeout_seconds=5.0,
            ),
        )

        # 웹 검색 (읽기 전용, 도메인 제한)
        self.register_tool(
            "web_search",
            ToolPermission(
                tool_name="web_search",
                allowed=True,
                max_calls_per_minute=30,
                allowed_domains=[
                    "duckduckgo.com",
                    "bing.com",
                    "google.com",
                ],
                timeout_seconds=10.0,
            ),
        )

        # 안전한 파일 읽기 (안전 작업 디렉토리 내만)
        self.register_tool(
            "file_read",
            ToolPermission(
                tool_name="file_read",
                allowed=True,
                max_calls_per_minute=60,
                allowed_paths=[str(self.safe_workspace)] if self.safe_workspace else [],
                timeout_seconds=5.0,
            ),
        )

        # 안전한 파일 쓰기 (안전 작업 디렉토리 내만)
        self.register_tool(
            "file_write",
            ToolPermission(
                tool_name="file_write",
                allowed=True,
                max_calls_per_minute=30,
                allowed_paths=[str(self.safe_workspace)] if self.safe_workspace else [],
                timeout_seconds=5.0,
            ),
        )

    # ------------------------------------------------------------------
    # 도구 등록 및 권한
    # ------------------------------------------------------------------

    def register_tool(self, name: str, permission: ToolPermission) -> None:
        """도구를 등록한다."""
        with self._lock:
            self._tools[name] = permission
            self._call_history[name] = []

    def unregister_tool(self, name: str) -> bool:
        """도구 등록을 해제한다."""
        with self._lock:
            if name in self._tools:
                del self._tools[name]
                del self._call_history[name]
                return True
            return False

    def is_tool_allowed(self, name: str) -> bool:
        """도구 사용이 허용되는지 확인한다."""
        with self._lock:
            perm = self._tools.get(name)
            return perm is not None and perm.allowed

    def list_tools(self) -> list[str]:
        """등록된 도구 목록을 반환한다."""
        with self._lock:
            return list(self._tools.keys())

    def get_tool_permission(self, name: str) -> Optional[ToolPermission]:
        """도구 권한 정보를 반환한다."""
        with self._lock:
            return self._tools.get(name)

    # ------------------------------------------------------------------
    # 호출 제한 확인
    # ------------------------------------------------------------------

    def _check_rate_limit(self, name: str) -> Optional[str]:
        """호출 제한을 확인한다. 위반 시 오류 메시지를 반환한다."""
        perm = self._tools.get(name)
        if perm is None:
            return f"도구가 등록되지 않았습니다: {name}"

        now = time.time()
        window_start = now - 60.0  # 1분 윈도우

        # 윈도우 밖의 기록 제거
        self._call_history[name] = [
            ts for ts in self._call_history[name] if ts > window_start
        ]

        if len(self._call_history[name]) >= perm.max_calls_per_minute:
            return f"호출 제한 초과: {name} (분당 {perm.max_calls_per_minute}회)"

        return None

    # ------------------------------------------------------------------
    # 경로 안전성 확인
    # ------------------------------------------------------------------

    def _is_path_safe(self, file_path: str) -> Optional[str]:
        """파일 경로가 안전한지 확인한다."""
        if not self.safe_workspace:
            return "안전 작업 디렉토리가 설정되지 않았습니다."

        try:
            resolved = Path(file_path).resolve()
            # 안전 작업 디렉토리 내에 있는지 확인
            resolved.relative_to(self.safe_workspace)
            return None
        except ValueError:
            return f"접근 허용되지 않은 경로: {file_path}"

    # ------------------------------------------------------------------
    # 도구 실행
    # ------------------------------------------------------------------

    def call_tool(
        self,
        tool_name: str,
        arguments: dict,
        user_id: Optional[str] = None,
    ) -> ToolCallResult:
        """
        도구를 호출한다.

        Args:
            tool_name: 도구 이름
            arguments: 도구 인자
            user_id: 사용자 ID (선택, 감사 로그용)

        Returns:
            ToolCallResult: 호출 결과
        """
        with self._lock:
            start_time = time.time()

            # 1. 도구 존재 및 허용 확인
            if not self.is_tool_allowed(tool_name):
                result = ToolCallResult(
                    tool_name=tool_name,
                    success=False,
                    error=f"도구 사용 불가: {tool_name}",
                    execution_time_ms=0.0,
                )
                self._log_call(tool_name, arguments, result, user_id)
                return result

            # 2. 호출 제한 확인
            rate_error = self._check_rate_limit(tool_name)
            if rate_error:
                result = ToolCallResult(
                    tool_name=tool_name,
                    success=False,
                    error=rate_error,
                    execution_time_ms=0.0,
                )
                self._log_call(tool_name, arguments, result, user_id)
                return result

            # 3. 도구별 실행
            try:
                if tool_name == "calculator":
                    output = self._exec_calculator(arguments)
                elif tool_name == "web_search":
                    output = self._exec_web_search(arguments)
                elif tool_name == "file_read":
                    output = self._exec_file_read(arguments)
                elif tool_name == "file_write":
                    output = self._exec_file_write(arguments)
                else:
                    output = None
                    raise ValueError(f"알 수 없는 도구: {tool_name}")

                result = ToolCallResult(
                    tool_name=tool_name,
                    success=True,
                    output=output,
                    execution_time_ms=(time.time() - start_time) * 1000,
                )
            except Exception as exc:
                result = ToolCallResult(
                    tool_name=tool_name,
                    success=False,
                    error=str(exc),
                    execution_time_ms=(time.time() - start_time) * 1000,
                )

            # 4. 호출 기록 및 감사 로그
            self._call_history[tool_name].append(time.time())
            self._log_call(tool_name, arguments, result, user_id)

            return result

    def _exec_calculator(self, arguments: dict) -> str:
        """수학 계산을 실행한다."""
        expression = arguments.get("expression", "")
        if not expression:
            raise ValueError("expression 인자가 필요합니다.")

        # 안전한 문자만 허용 (숫자, 연산자, 공백, 괄호, 소수점)
        import re

        if not re.match(r"^[0-9+\-*/().\s]+$", expression):
            raise ValueError("허용되지 않은 문자가 포함된 수식입니다.")

        # eval 대신 안전한 계산 (ast 기반)
        import ast

        try:
            tree = ast.parse(expression, mode="eval")
            result = self._safe_eval_ast(tree.body)
            return str(result)
        except Exception as exc:
            raise ValueError(f"수식 계산 오류: {exc}")

    @staticmethod
    def _safe_eval_ast(node: ast.AST) -> float:
        """AST 노드를 안전하게 평가한다."""
        import ast
        import operator

        operators = {
            ast.Add: operator.add,
            ast.Sub: operator.sub,
            ast.Mult: operator.mul,
            ast.Div: operator.truediv,
            ast.Pow: operator.pow,
            ast.USub: operator.neg,
            ast.UAdd: operator.pos,
        }

        if isinstance(node, ast.Constant):
            if isinstance(node.value, (int, float)):
                return node.value
            raise ValueError("상수만 허용됩니다.")
        if isinstance(node, ast.BinOp):
            left = ExternalToolManager._safe_eval_ast(node.left)
            right = ExternalToolManager._safe_eval_ast(node.right)
            op = operators.get(type(node.op))
            if op is None:
                raise ValueError(f"지원되지 않는 연산자: {type(node.op)}")
            return op(left, right)
        if isinstance(node, ast.UnaryOp):
            operand = ExternalToolManager._safe_eval_ast(node.operand)
            op = operators.get(type(node.op))
            if op is None:
                raise ValueError(f"지원되지 않는 단항 연산자: {type(node.op)}")
            return op(operand)
        raise ValueError(f"지원되지 않는 노드 타입: {type(node.node if hasattr(node, 'node') else node)}")

    def _exec_web_search(self, arguments: dict) -> str:
        """웹 검색을 실행한다 (실제 네트워크는 차단, 인터페이스만 제공)."""
        query = arguments.get("query", "")
        if not query:
            raise ValueError("query 인자가 필요합니다.")

        # 실제 구현에서는 네트워크 요청을 보낼 수 있음
        # 현재는 인터페이스 정의 수준 (보안상 네트워크 차단)
        domains = arguments.get("domains", [])
        allowed_domains = self._tools["web_search"].allowed_domains

        if domains:
            for d in domains:
                if d not in allowed_domains:
                    raise ValueError(f"허용되지 않은 도메인: {d}")

        return (
            f"웹 검색 인터페이스: '{query}' "
            f"(허용 도메인: {', '.join(allowed_domains)}) "
            f"실제 검색은 네트워크 모듈 연동 필요"
        )

    def _exec_file_read(self, arguments: dict) -> str:
        """파일 읽기를 실행한다 (안전 작업 디렉토리 내만)."""
        file_path = arguments.get("path", "")
        if not file_path:
            raise ValueError("path 인자가 필요합니다.")

        path_error = self._is_path_safe(file_path)
        if path_error:
            raise ValueError(path_error)

        path = Path(file_path)
        if not path.exists():
            raise FileNotFoundError(f"파일이 없습니다: {file_path}")
        if not path.is_file():
            raise ValueError(f"파일이 아닙니다: {file_path}")

        encoding = arguments.get("encoding", "utf-8")
        return path.read_text(encoding=encoding)

    def _exec_file_write(self, arguments: dict) -> str:
        """파일 쓰기를 실행한다 (안전 작업 디렉토리 내만)."""
        file_path = arguments.get("path", "")
        content = arguments.get("content", "")
        if not file_path:
            raise ValueError("path 인자가 필요합니다.")

        path_error = self._is_path_safe(file_path)
        if path_error:
            raise ValueError(path_error)

        path = Path(file_path)
        # 상위 디렉토리 생성
        path.parent.mkdir(parents=True, exist_ok=True)

        encoding = arguments.get("encoding", "utf-8")
        path.write_text(content, encoding=encoding)
        return f"파일 쓰기 완료: {file_path} ({len(content)} 문자)"

    # ------------------------------------------------------------------
    # 감사 로그
    # ------------------------------------------------------------------

    def _log_call(
        self,
        tool_name: str,
        arguments: dict,
        result: ToolCallResult,
        user_id: Optional[str],
    ) -> None:
        """도구 호출을 감사 로그에 기록한다."""
        log = ToolCallLog(
            tool_name=tool_name,
            arguments=arguments,
            result=result,
            user_id=user_id,
        )
        self._audit_log.append(log)
        if len(self._audit_log) > self._max_audit_log:
            self._audit_log = self._audit_log[-self._max_audit_log :]

    def get_audit_log(
        self, tool_name: Optional[str] = None, limit: int = 100
    ) -> list[ToolCallLog]:
        """감사 로그를 반환한다."""
        with self._lock:
            logs = self._audit_log
            if tool_name:
                logs = [l for l in logs if l.tool_name == tool_name]
            return logs[-limit:]

    def get_stats(self) -> dict:
        """도구 사용 통계를 반환한다."""
        with self._lock:
            total_calls = sum(len(v) for v in self._call_history.values())
            success_calls = sum(
                1
                for l in self._audit_log
                if l.result.success
            )
            failed_calls = sum(
                1
                for l in self._audit_log
                if not l.result.success
            )

            return {
                "registered_tools": len(self._tools),
                "total_calls": total_calls,
                "success_calls": success_calls,
                "failed_calls": failed_calls,
                "audit_log_entries": len(self._audit_log),
                "safe_workspace": str(self.safe_workspace) if self.safe_workspace else None,
            }

    def reset(self) -> None:
        """모든 상태를 초기화한다."""
        with self._lock:
            self._call_history.clear()
            self._audit_log.clear()

    # ------------------------------------------------------------------
    # 상태 직렬화
    # ------------------------------------------------------------------

    def to_dict(self) -> dict:
        """도구 관리자 상태를 직렬화 가능한 딕셔너리로 변환한다."""
        with self._lock:
            return {
                "safe_workspace": str(self.safe_workspace) if self.safe_workspace else None,
                "tools": {
                    name: {
                        "tool_name": p.tool_name,
                        "allowed": p.allowed,
                        "max_calls_per_minute": p.max_calls_per_minute,
                        "allowed_paths": p.allowed_paths,
                        "allowed_domains": p.allowed_domains,
                        "timeout_seconds": p.timeout_seconds,
                    }
                    for name, p in self._tools.items()
                },
                "audit_log": [
                    {
                        "tool_name": l.tool_name,
                        "arguments": l.arguments,
                        "result": {
                            "success": l.result.success,
                            "output": l.result.output,
                            "error": l.result.error,
                            "execution_time_ms": l.result.execution_time_ms,
                            "timestamp": l.result.timestamp,
                        },
                        "user_id": l.user_id,
                    }
                    for l in self._audit_log
                ],
            }

    @classmethod
    def from_dict(cls, data: dict) -> "ExternalToolManager":
        """딕셔너리에서 도구 관리자 상태를 복원한다."""
        instance = cls(
            safe_workspace=data.get("safe_workspace"),
        )
        for name, p_d in data.get("tools", {}).items():
            instance.register_tool(
                name,
                ToolPermission(
                    tool_name=p_d["tool_name"],
                    allowed=p_d.get("allowed", True),
                    max_calls_per_minute=p_d.get("max_calls_per_minute", 60),
                    allowed_paths=p_d.get("allowed_paths", []),
                    allowed_domains=p_d.get("allowed_domains", []),
                    timeout_seconds=p_d.get("timeout_seconds", 10.0),
                ),
            )
        return instance

    def get_state(self) -> dict:
        return self.to_dict()

    def set_state(self, state: dict) -> None:
        restored = ExternalToolManager.from_dict(state)
        with self._lock:
            self._tools = restored._tools
            self._call_history = restored._call_history
            self._audit_log = restored._audit_log
            self.safe_workspace = restored.safe_workspace
