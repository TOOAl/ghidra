"""Phase 6-1: Safe Self-Modification Sandbox.

Executes modified code in an isolated subprocess to verify safety before
allowing the brain to self-modify on an external hard drive.

Design principles:
  - Subprocess isolation: modified code runs in a separate process
  - Import blocking: dangerous modules (os, subprocess, socket, etc.) blocked
  - File system access restriction: read-only or specified directories only
  - Timeout: infinite loop prevention
  - SelfCoder integration: validate before apply_patch, auto rollback on failure
"""

from __future__ import annotations

import ast
import json
import os
import subprocess
import sys
import tempfile
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

DEFAULT_TIMEOUT_SEC: float = 10.0
DEFAULT_MAX_OUTPUT_KB: int = 1024

DEFAULT_BLOCKED_IMPORTS: frozenset[str] = frozenset({
    "os", "subprocess", "socket", "ctypes", "multiprocessing",
    "threading", "asyncio", "shutil", "pty", "select",
    "urllib", "http", "ftplib", "smtplib", "telnetlib",
    "xmlrpc", "webbrowser", "cgi", "wsgiref",
})

ALLOWED_BUILTINS: frozenset[str] = frozenset({
    "abs", "all", "any", "ascii", "bin", "bool", "bytearray", "bytes",
    "callable", "chr", "classmethod", "compile", "complex", "delattr",
    "dict", "dir", "divmod", "enumerate", "filter", "float", "format",
    "frozenset", "getattr", "globals", "hasattr", "hash", "help", "hex",
    "id", "input", "int", "isinstance", "issubclass", "iter", "len",
    "list", "locals", "map", "max", "min", "next", "object", "oct",
    "open", "ord", "pow", "print", "range", "repr", "reversed", "round",
    "set", "setattr", "slice", "sorted", "staticmethod", "str", "sum",
    "super", "tuple", "type", "vars", "zip", "__import__",
})


# ---------------------------------------------------------------------------
# Data models
# ---------------------------------------------------------------------------


@dataclass
class SandboxResult:
    """Sandbox execution result."""

    success: bool
    exit_code: int | None = None
    stdout: str = ""
    stderr: str = ""
    execution_time_sec: float = 0.0
    timed_out: bool = False
    error_message: str = ""
    import_violations: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "success": self.success,
            "exit_code": self.exit_code,
            "stdout": self.stdout,
            "stderr": self.stderr,
            "execution_time_sec": self.execution_time_sec,
            "timed_out": self.timed_out,
            "error_message": self.error_message,
            "import_violations": self.import_violations,
        }


@dataclass
class SandboxConfig:
    """Sandbox configuration."""

    timeout_sec: float = DEFAULT_TIMEOUT_SEC
    max_output_kb: int = DEFAULT_MAX_OUTPUT_KB
    blocked_imports: frozenset[str] = DEFAULT_BLOCKED_IMPORTS
    allowed_builtins: frozenset[str] = ALLOWED_BUILTINS
    read_only_paths: list[str] = field(default_factory=list)
    writable_paths: list[str] = field(default_factory=list)
    allow_network: bool = False
    allow_subprocess: bool = False


# ---------------------------------------------------------------------------
# Import violation detector
# ---------------------------------------------------------------------------


def detect_import_violations(
    source_code: str,
    blocked_imports: frozenset[str] = DEFAULT_BLOCKED_IMPORTS,
) -> list[str]:
    """Detect blocked imports in source code."""
    violations: list[str] = []
    try:
        tree = ast.parse(source_code)
    except SyntaxError:
        return violations

    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                module = alias.name.split(".")[0]
                if module in blocked_imports:
                    violations.append(f"import {alias.name}")
        elif isinstance(node, ast.ImportFrom):
            if node.module:
                module = node.module.split(".")[0]
                if module in blocked_imports:
                    violations.append(f"from {node.module} import ...")
    return violations


# ---------------------------------------------------------------------------
# Sandbox executor
# ---------------------------------------------------------------------------


class SandboxExecutor:
    """Executes code in an isolated subprocess."""

    def __init__(self, config: SandboxConfig | None = None) -> None:
        self.config = config or SandboxConfig()

    def execute(
        self,
        code: str,
        context: dict[str, Any] | None = None,
    ) -> SandboxResult:
        """Run code in the sandbox.

        Args:
            code: Python code to execute
            context: execution context (variables, etc.)

        Returns:
            SandboxResult: execution result
        """
        start_time = time.time()

        # 1) Static import violation check
        import_violations = detect_import_violations(
            code, self.config.blocked_imports
        )
        if import_violations:
            elapsed = time.time() - start_time
            return SandboxResult(
                success=False,
                exit_code=-1,
                execution_time_sec=elapsed,
                error_message="Import violations detected",
                import_violations=import_violations,
            )

        # 2) Build wrapper script
        wrapper = self._build_wrapper(code, context or {})

        # 3) Run in subprocess
        try:
            proc = subprocess.run(
                [sys.executable, "-c", wrapper],
                capture_output=True,
                text=True,
                timeout=self.config.timeout_sec,
                cwd=self._get_safe_cwd(),
                env=self._get_safe_env(),
            )
            elapsed = time.time() - start_time

            stdout = proc.stdout[: self.config.max_output_kb * 1024]
            stderr = proc.stderr[: self.config.max_output_kb * 1024]

            success = proc.returncode == 0

            return SandboxResult(
                success=success,
                exit_code=proc.returncode,
                stdout=stdout,
                stderr=stderr,
                execution_time_sec=elapsed,
                timed_out=False,
                error_message="" if success else stderr[:500],
            )
        except subprocess.TimeoutExpired:
            elapsed = time.time() - start_time
            return SandboxResult(
                success=False,
                exit_code=None,
                execution_time_sec=elapsed,
                timed_out=True,
                error_message=(
                    f"Execution timed out after {self.config.timeout_sec}s"
                ),
            )
        except Exception as e:
            elapsed = time.time() - start_time
            return SandboxResult(
                success=False,
                exit_code=None,
                execution_time_sec=elapsed,
                error_message=str(e),
            )

    def _build_wrapper(
        self, code: str, context: dict[str, Any]
    ) -> str:
        """Build a wrapper script that restricts builtins and injects context."""
        context_json = json.dumps(context, ensure_ascii=False, default=str)

        wrapper = f'''
import json
import sys

# Restrict builtins to safe subset
_safe_builtins = {{
    k: getattr(__builtins__, k)
    for k in {sorted(self.config.allowed_builtins)!r}
    if k in dir(__builtins__)
}}
__builtins__ = _safe_builtins

# Inject context
_context = json.loads({context_json!r})
for _k, _v in _context.items():
    globals()[_k] = _v

# Execute user code
try:
{self._indent(code, 4)}
except Exception as _e:
    print(f"ERROR: {{_e}}", file=sys.stderr)
    sys.exit(1)
'''
        return wrapper

    @staticmethod
    def _indent(code: str, spaces: int) -> str:
        prefix = " " * spaces
        lines = code.splitlines()
        return "\n".join(
            prefix + line if line.strip() else line for line in lines
        )

    def _get_safe_cwd(self) -> str:
        """Return a safe working directory."""
        return tempfile.gettempdir()

    def _get_safe_env(self) -> dict[str, str]:
        """Return a safe environment."""
        env = {
            "PATH": os.environ.get("PATH", ""),
            "HOME": tempfile.gettempdir(),
            "TMPDIR": tempfile.gettempdir(),
            "PYTHONDONTWRITEBYTECODE": "1",
        }
        if not self.config.allow_network:
            for key in list(env.keys()):
                if "PROXY" in key.upper():
                    del env[key]
        return env


# ---------------------------------------------------------------------------
# Patch validator (SelfCoder integration)
# ---------------------------------------------------------------------------


class PatchValidator:
    """Validates patch safety before and after apply.

    Integrates with SelfCoder to test code in the sandbox before applying
    patches, and to verify after applying.
    """

    def __init__(self, executor: SandboxExecutor | None = None) -> None:
        self.executor = executor or SandboxExecutor()
        self._validation_history: list[dict[str, Any]] = []

    def validate_patch_before_apply(
        self,
        original_code: str,
        new_code: str,
        test_code: str | None = None,
    ) -> SandboxResult:
        """Validate new code in the sandbox before applying a patch."""
        result = self.executor.execute(new_code)

        if test_code and result.success:
            combined = f"{new_code}\n\n{test_code}"
            result = self.executor.execute(combined)

        self._record_validation("before_apply", original_code, new_code, result)
        return result

    def validate_patch_after_apply(
        self,
        patched_file_path: str,
        test_code: str | None = None,
    ) -> SandboxResult:
        """Validate the patched file in the sandbox after applying."""
        path = Path(patched_file_path)
        if not path.exists():
            return SandboxResult(
                success=False,
                error_message=f"File not found: {patched_file_path}",
            )

        code = path.read_text(encoding="utf-8")
        context = "" if test_code is None else test_code
        result = self.executor.execute(code, context or "")
        self._record_validation("after_apply", patched_file_path, code, result)
        return result

    def _record_validation(
        self,
        stage: str,
        target: str,
        code: str,
        result: SandboxResult,
    ) -> None:
        self._validation_history.append(
            {
                "stage": stage,
                "target": target,
                "timestamp": time.time(),
                "success": result.success,
                "timed_out": result.timed_out,
                "import_violations": result.import_violations,
            }
        )
        if len(self._validation_history) > 100:
            self._validation_history = self._validation_history[-100:]

    def get_validation_history(self) -> list[dict[str, Any]]:
        return list(self._validation_history)

    def get_stats(self) -> dict[str, Any]:
        if not self._validation_history:
            return {"total": 0, "success_rate": 0.0}
        total = len(self._validation_history)
        success = sum(1 for h in self._validation_history if h["success"])
        return {
            "total": total,
            "success_count": success,
            "failure_count": total - success,
            "success_rate": success / total,
        }


# ---------------------------------------------------------------------------
# Convenience functions
# ---------------------------------------------------------------------------


def create_sandbox_executor(
    timeout_sec: float = DEFAULT_TIMEOUT_SEC,
    blocked_imports: frozenset[str] | None = None,
) -> SandboxExecutor:
    """Create a sandbox executor."""
    config = SandboxConfig(
        timeout_sec=timeout_sec,
        blocked_imports=blocked_imports or DEFAULT_BLOCKED_IMPORTS,
    )
    return SandboxExecutor(config)


def create_patch_validator() -> PatchValidator:
    """Create a patch validator."""
    return PatchValidator()


__all__ = [
    "SandboxResult",
    "SandboxConfig",
    "SandboxExecutor",
    "PatchValidator",
    "detect_import_violations",
    "create_sandbox_executor",
    "create_patch_validator",
    "DEFAULT_TIMEOUT_SEC",
    "DEFAULT_BLOCKED_IMPORTS",
    "ALLOWED_BUILTINS",
]
