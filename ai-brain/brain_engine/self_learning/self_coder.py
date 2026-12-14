"""Phase 6: Self-Coding Engine.

Allows the brain to read, analyze, and modify its own source code.
Plugin-style architecture for parser, patch generator, and test runner.

Design principles:
  - Abstract base classes (ABC) for interface separation
  - Sandbox execution and rollback mechanism built-in
  - Configuration-driven behavior
  - Pure Python standard library
"""

from __future__ import annotations

import ast
import hashlib
import json
import time
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

DEFAULT_SNAPSHOT_DIR_NAME: str = "brain_snapshots"
DEFAULT_PATCH_DIR_NAME: str = "brain_patches"
DEFAULT_MAX_SNAPSHOTS: int = 50


# ---------------------------------------------------------------------------
# Data models
# ---------------------------------------------------------------------------


@dataclass
class CodeLocation:
    """Code location information."""

    file_path: str
    line_start: int
    line_end: int
    col_offset: int = 0
    end_col_offset: int = 0

    def to_dict(self) -> dict[str, Any]:
        return {
            "file_path": self.file_path,
            "line_start": self.line_start,
            "line_end": self.line_end,
            "col_offset": self.col_offset,
            "end_col_offset": self.end_col_offset,
        }


@dataclass
class CodeSymbol:
    """Code symbol (function, class, variable, etc)."""

    name: str
    kind: str  # "function", "class", "variable", "import"
    location: CodeLocation
    docstring: str | None = None
    signature: str | None = None
    dependencies: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "kind": self.kind,
            "location": self.location.to_dict(),
            "docstring": self.docstring,
            "signature": self.signature,
            "dependencies": self.dependencies,
        }


@dataclass
class Patch:
    """Code change patch."""

    patch_id: str
    description: str
    target_file: str
    original_code: str
    new_code: str
    location: CodeLocation
    created_at: float = field(default_factory=time.time)
    applied: bool = False
    tested: bool = False
    test_passed: bool = False
    rollback_available: bool = True

    def to_dict(self) -> dict[str, Any]:
        return {
            "patch_id": self.patch_id,
            "description": self.description,
            "target_file": self.target_file,
            "original_code": self.original_code,
            "new_code": self.new_code,
            "location": self.location.to_dict(),
            "created_at": self.created_at,
            "applied": self.applied,
            "tested": self.tested,
            "test_passed": self.test_passed,
            "rollback_available": self.rollback_available,
        }

    @staticmethod
    def from_dict(d: dict[str, Any]) -> Patch:
        return Patch(
            patch_id=d.get("patch_id", ""),
            description=d.get("description", ""),
            target_file=d.get("target_file", ""),
            original_code=d.get("original_code", ""),
            new_code=d.get("new_code", ""),
            location=CodeLocation(**d.get("location", {})),
            created_at=d.get("created_at", time.time()),
            applied=d.get("applied", False),
            tested=d.get("tested", False),
            test_passed=d.get("test_passed", False),
            rollback_available=d.get("rollback_available", True),
        )


@dataclass
class Snapshot:
    """Code snapshot for rollback."""

    snapshot_id: str
    description: str
    file_path: str
    content_hash: str
    content: str
    created_at: float = field(default_factory=time.time)

    def to_dict(self) -> dict[str, Any]:
        return {
            "snapshot_id": self.snapshot_id,
            "description": self.description,
            "file_path": self.file_path,
            "content_hash": self.content_hash,
            "content": self.content,
            "created_at": self.created_at,
        }

    @staticmethod
    def from_dict(d: dict[str, Any]) -> Snapshot:
        return Snapshot(
            snapshot_id=d.get("snapshot_id", ""),
            description=d.get("description", ""),
            file_path=d.get("file_path", ""),
            content_hash=d.get("content_hash", ""),
            content=d.get("content", ""),
            created_at=d.get("created_at", time.time()),
        )


# ---------------------------------------------------------------------------
# Abstract base classes (extensibility)
# ---------------------------------------------------------------------------


class CodeParser(ABC):
    """Abstract base class for source code parsers.

    To add new language support, subclass and implement abstract methods.
    """

    @abstractmethod
    def parse(self, source_code: str, file_path: str) -> list[CodeSymbol]:
        """Parse source code and return symbol list."""
        raise NotImplementedError

    @abstractmethod
    def extract_function_body(
        self, source_code: str, function_name: str
    ) -> str | None:
        """Extract the body of a specific function."""
        raise NotImplementedError

    @abstractmethod
    def replace_function_body(
        self, source_code: str, function_name: str, new_body: str
    ) -> str:
        """Replace the body of a specific function."""
        raise NotImplementedError


class PatchGenerator(ABC):
    """Abstract base class for patch generators.

    To add new patch strategies, subclass this class.
    """

    @abstractmethod
    def generate_patch(
        self,
        target_file: str,
        original_code: str,
        improvement_hint: str,
    ) -> Patch | None:
        """Generate a patch based on improvement hint."""
        raise NotImplementedError


class TestRunner(ABC):
    """Abstract base class for test runners.

    To integrate new test frameworks, subclass this class.
    """

    @abstractmethod
    def run_tests(self, test_paths: list[str]) -> dict[str, Any]:
        """Run tests and return results."""
        raise NotImplementedError


# ---------------------------------------------------------------------------
# Python code parser (default implementation)
# ---------------------------------------------------------------------------


class PythonCodeParser(CodeParser):
    """Python source code parser (AST based)."""

    def parse(self, source_code: str, file_path: str) -> list[CodeSymbol]:
        """Parse Python source code using AST."""
        symbols: list[CodeSymbol] = []
        try:
            tree = ast.parse(source_code, filename=file_path)
        except SyntaxError:
            return symbols

        for node in ast.walk(tree):
            if isinstance(node, ast.FunctionDef):
                symbols.append(self._parse_function(node, file_path))
            elif isinstance(node, ast.ClassDef):
                symbols.append(self._parse_class(node, file_path))
            elif isinstance(node, ast.Import):
                for alias in node.names:
                    symbols.append(
                        CodeSymbol(
                            name=alias.name,
                            kind="import",
                            location=CodeLocation(
                                file_path=file_path,
                                line_start=node.lineno,
                                line_end=getattr(node, "end_lineno", node.lineno),
                                col_offset=node.col_offset,
                                end_col_offset=getattr(node, "end_col_offset", 0),
                            ),
                        )
                    )
        return symbols

    def _parse_function(
        self, node: ast.FunctionDef, file_path: str
    ) -> CodeSymbol:
        args = [arg.arg for arg in node.args.args]
        returns = ast.unparse(node.returns) if node.returns else None
        signature = (
            f"({', '.join(args)}) -> {returns}" if returns else f"({', '.join(args)})"
        )
        docstring = ast.get_docstring(node)
        deps: list[str] = []
        for child in ast.walk(node):
            if isinstance(child, ast.Call) and isinstance(child.func, ast.Name):
                deps.append(child.func.id)
        return CodeSymbol(
            name=node.name,
            kind="function",
            location=CodeLocation(
                file_path=file_path,
                line_start=node.lineno,
                line_end=getattr(node, "end_lineno", node.lineno),
                col_offset=node.col_offset,
                end_col_offset=getattr(node, "end_col_offset", 0),
            ),
            docstring=docstring,
            signature=signature,
            dependencies=list(set(deps)),
        )

    def _parse_class(
        self, node: ast.ClassDef, file_path: str
    ) -> CodeSymbol:
        docstring = ast.get_docstring(node)
        return CodeSymbol(
            name=node.name,
            kind="class",
            location=CodeLocation(
                file_path=file_path,
                line_start=node.lineno,
                line_end=getattr(node, "end_lineno", node.lineno),
                col_offset=node.col_offset,
                end_col_offset=getattr(node, "end_col_offset", 0),
            ),
            docstring=docstring,
        )

    def extract_function_body(
        self, source_code: str, function_name: str
    ) -> str | None:
        """Extract the source code body of a specific function."""
        try:
            tree = ast.parse(source_code)
        except SyntaxError:
            return None
        for node in ast.walk(tree):
            if isinstance(node, ast.FunctionDef) and node.name == function_name:
                start = node.lineno - 1
                end = getattr(node, "end_lineno", node.lineno)
                lines = source_code.splitlines()
                return "\n".join(lines[start:end])
        return None

    def replace_function_body(
        self, source_code: str, function_name: str, new_body: str
    ) -> str:
        """Replace the body of a specific function."""
        try:
            tree = ast.parse(source_code)
        except SyntaxError:
            return source_code

        lines = source_code.splitlines(keepends=True)
        for node in ast.walk(tree):
            if isinstance(node, ast.FunctionDef) and node.name == function_name:
                start = node.lineno - 1
                end = getattr(node, "end_lineno", node.lineno)
                new_lines = new_body.splitlines(keepends=True)
                if new_lines and not new_lines[-1].endswith("\n"):
                    new_lines[-1] += "\n"
                lines[start:end] = new_lines
                return "".join(lines)
        return source_code


# ---------------------------------------------------------------------------
# Default patch generator
# ---------------------------------------------------------------------------


class DefaultPatchGenerator(PatchGenerator):
    """Default patch generator.

    Analyzes improvement hints and generates code changes.
    """

    def generate_patch(
        self,
        target_file: str,
        original_code: str,
        improvement_hint: str,
    ) -> Patch | None:
        """Generate a patch based on improvement hint."""
        hint = improvement_hint.lower()

        patch_id = hashlib.sha256(
            f"{target_file}:{improvement_hint}:{time.time()}".encode()
        ).hexdigest()[:16]

        new_code = original_code
        description = f"Auto-generated patch for: {improvement_hint}"

        if "confidence" in hint and "threshold" in hint:
            # 신뢰도 임계값 관련 주석 추가 (의미 있는 변경)
            lines = original_code.splitlines(keepends=True)
            marker = "# Auto-tuned: confidence threshold\n"
            if marker not in lines:
                lines.insert(0, marker)
                new_code = "".join(lines)
            description = "Added confidence threshold tuning marker"
        elif "learning_rate" in hint or "meta_lr" in hint:
            lines = original_code.splitlines(keepends=True)
            marker = "# Auto-tuned: meta learning rate\n"
            if marker not in lines:
                lines.insert(0, marker)
                new_code = "".join(lines)
            description = "Added meta learning rate tuning marker"

        if new_code == original_code:
            return None

        location = CodeLocation(
            file_path=target_file,
            line_start=1,
            line_end=len(original_code.splitlines()),
        )

        return Patch(
            patch_id=patch_id,
            description=description,
            target_file=target_file,
            original_code=original_code,
            new_code=new_code,
            location=location,
        )


# ---------------------------------------------------------------------------
# Default test runner
# ---------------------------------------------------------------------------


class DefaultTestRunner(TestRunner):
    """Default test runner (pytest based)."""

    def run_tests(self, test_paths: list[str]) -> dict[str, Any]:
        """Run specified test files."""
        import subprocess
        import sys

        results: dict[str, Any] = {
            "passed": 0,
            "failed": 0,
            "errors": 0,
            "details": [],
        }

        for test_path in test_paths:
            try:
                proc = subprocess.run(
                    [sys.executable, "-m", "pytest", str(test_path), "-q", "--tb=short"],
                    capture_output=True,
                    text=True,
                    timeout=120,
                )
                output = proc.stdout + proc.stderr
                passed_count = self._parse_pytest_output(output)
                if proc.returncode == 0:
                    results["passed"] += passed_count
                else:
                    results["failed"] += passed_count
                    results["errors"] += 1
                results["details"].append(
                    {"test": test_path, "returncode": proc.returncode, "output": output[:500]}
                )
            except Exception as e:
                results["errors"] += 1
                results["details"].append({"test": test_path, "error": str(e)})
        return results

    @staticmethod
    def _parse_pytest_output(output: str) -> int:
        """Extract passed test count from pytest output."""
        import re
        match = re.search(r"(\d+) passed", output)
        if match:
            return int(match.group(1))
        return 0


# ---------------------------------------------------------------------------
# Self-coder main class
# ---------------------------------------------------------------------------


class SelfCoder:
    """Self-coding engine.

    Reads, analyzes, modifies, and tests its own source code.
    Includes sandbox execution and rollback mechanism.
    """

    def __init__(
        self,
        project_root: Path | str | None = None,
        snapshot_dir: Path | str | None = None,
        parser: CodeParser | None = None,
        patch_generator: PatchGenerator | None = None,
        test_runner: TestRunner | None = None,
        max_snapshots: int = DEFAULT_MAX_SNAPSHOTS,
    ) -> None:
        self.project_root = Path(project_root or Path.cwd())
        self.snapshot_dir = Path(
            snapshot_dir or self.project_root / DEFAULT_SNAPSHOT_DIR_NAME
        )
        self.snapshot_dir.mkdir(parents=True, exist_ok=True)
        self.parser = parser or PythonCodeParser()
        self.patch_generator = patch_generator or DefaultPatchGenerator()
        self.test_runner = test_runner or DefaultTestRunner()
        self.max_snapshots = max(1, max_snapshots)

        # Sandbox validator for safe self-modification
        from .sandbox import PatchValidator, create_sandbox_executor

        self.patch_validator = PatchValidator(
            create_sandbox_executor(timeout_sec=5.0)
        )

        self._snapshots: dict[str, Snapshot] = {}
        self._patches: dict[str, Patch] = {}
        self._load_existing_snapshots()

    # ------------------------------------------------------------------
    # Code analysis
    # ------------------------------------------------------------------

    def analyze_file(self, file_path: Path | str) -> list[CodeSymbol]:
        """Analyze a file and return code symbols."""
        path = Path(file_path)
        if not path.exists():
            return []
        source = path.read_text(encoding="utf-8")
        return self.parser.parse(source, str(path))

    def analyze_project(self, pattern: str = "*.py") -> dict[str, list[CodeSymbol]]:
        """Analyze all Python files in the project."""
        results: dict[str, list[CodeSymbol]] = {}
        for py_file in self.project_root.rglob(pattern):
            if "__pycache__" in str(py_file):
                continue
            syms = self.analyze_file(py_file)
            if syms:
                results[str(py_file)] = syms
        return results

    def find_improvement_targets(self, hint: str = "") -> list[CodeSymbol]:
        """Find improvement target symbols."""
        all_symbols = self.analyze_project()
        targets: list[CodeSymbol] = []
        hint_lower = hint.lower()

        for _file_path, symbols in all_symbols.items():
            for sym in symbols:
                if hint_lower and (
                    hint_lower in sym.name.lower()
                    or (sym.docstring and hint_lower in sym.docstring.lower())
                ):
                    targets.append(sym)
                elif any(
                    kw in sym.name.lower()
                    for kw in ["adapt", "evaluat", "meta", "learn", "optim"]
                ):
                    targets.append(sym)
        return targets

    # ------------------------------------------------------------------
    # Snapshot management
    # ------------------------------------------------------------------

    def create_snapshot(self, file_path: Path | str, description: str = "") -> Snapshot:
        """Create a snapshot of a file."""
        path = Path(file_path)
        content = path.read_text(encoding="utf-8")
        content_hash = hashlib.sha256(content.encode("utf-8")).hexdigest()
        snapshot_id = hashlib.sha256(
            f"{path}:{content_hash}:{time.time()}".encode()
        ).hexdigest()[:16]

        snapshot = Snapshot(
            snapshot_id=snapshot_id,
            description=description or f"Snapshot of {path.name}",
            file_path=str(path),
            content_hash=content_hash,
            content=content,
        )

        self._snapshots[snapshot_id] = snapshot
        self._save_snapshot(snapshot)
        self._enforce_snapshot_limit()
        return snapshot

    def _save_snapshot(self, snapshot: Snapshot) -> None:
        path = self.snapshot_dir / f"{snapshot.snapshot_id}.json"
        path.write_text(
            json.dumps(snapshot.to_dict(), ensure_ascii=False, indent=2),
            encoding="utf-8",
        )

    def _load_existing_snapshots(self) -> None:
        if not self.snapshot_dir.exists():
            return
        for p in self.snapshot_dir.glob("*.json"):
            try:
                snap = Snapshot.from_dict(json.loads(p.read_text(encoding="utf-8")))
                self._snapshots[snap.snapshot_id] = snap
            except Exception:
                continue

    def _enforce_snapshot_limit(self) -> None:
        if len(self._snapshots) <= self.max_snapshots:
            return
        sorted_snaps = sorted(
            self._snapshots.values(), key=lambda s: s.created_at
        )
        for snap in sorted_snaps[: -self.max_snapshots]:
            try:
                p = self.snapshot_dir / f"{snap.snapshot_id}.json"
                if p.exists():
                    p.unlink()
                del self._snapshots[snap.snapshot_id]
            except Exception:
                continue

    def rollback_to_snapshot(self, snapshot_id: str) -> bool:
        """Rollback to a specified snapshot."""
        snap = self._snapshots.get(snapshot_id)
        if snap is None:
            return False
        try:
            path = Path(snap.file_path)
            path.write_text(snap.content, encoding="utf-8")
            return True
        except Exception:
            return False

    # ------------------------------------------------------------------
    # Patch management
    # ------------------------------------------------------------------

    def generate_patch(
        self,
        target_file: Path | str,
        improvement_hint: str,
    ) -> Patch | None:
        """Generate an improvement patch for a target file."""
        path = Path(target_file)
        if not path.exists():
            return None
        original_code = path.read_text(encoding="utf-8")
        patch = self.patch_generator.generate_patch(
            str(path), original_code, improvement_hint
        )
        if patch:
            self._patches[patch.patch_id] = patch
        return patch

    def apply_patch(self, patch: Patch) -> bool:
        """Apply a patch to the target file (with sandbox validation).

        The new code is executed in an isolated sandbox before writing.
        If the sandbox validation fails, the patch is not applied.
        """
        path = Path(patch.target_file)
        if not path.exists():
            return False

        self.create_snapshot(path, f"Before patch {patch.patch_id}")

        # Sandbox validation: execute new code in isolation first
        validation = self.patch_validator.validate_patch_before_apply(
            patch.original_code, patch.new_code
        )
        if not validation.success:
            patch.applied = False
            return False

        try:
            path.write_text(patch.new_code, encoding="utf-8")
            patch.applied = True
            return True
        except Exception:
            return False

    def test_patch(
        self, patch: Patch, test_paths: list[str] | None = None
    ) -> dict[str, Any]:
        """Test a patch."""
        if test_paths is None:
            test_paths = [str(p) for p in self.project_root.glob("tests/test_*.py")]
            test_paths = [p for p in test_paths if "__pycache__" not in p]

        results = self.test_runner.run_tests(test_paths)
        patch.tested = True
        patch.test_passed = results.get("failed", 0) == 0 and results.get("errors", 0) == 0
        self._patches[patch.patch_id] = patch

        if not patch.test_passed and patch.applied:
            self.rollback_to_patch(patch.patch_id)

        return results

    def rollback_to_patch(self, patch_id: str) -> bool:
        """Rollback to state before patch was applied."""
        patch = self._patches.get(patch_id)
        if patch is None or not patch.rollback_available:
            return False

        if self._snapshots:
            latest_snap = max(self._snapshots.values(), key=lambda s: s.created_at)
            return self.rollback_to_snapshot(latest_snap.snapshot_id)
        return False

    def get_stats(self) -> dict[str, Any]:
        """Return self-coder statistics."""
        return {
            "snapshots": len(self._snapshots),
            "patches": len(self._patches),
            "applied_patches": sum(1 for p in self._patches.values() if p.applied),
            "tested_patches": sum(1 for p in self._patches.values() if p.tested),
            "passed_patches": sum(1 for p in self._patches.values() if p.test_passed),
            "max_snapshots": self.max_snapshots,
        }


# ---------------------------------------------------------------------------
# Convenience functions
# ---------------------------------------------------------------------------


def create_self_coder(
    project_root: Path | str | None = None,
    auto_detect: bool = True,
) -> SelfCoder:
    """Create a self-coder instance."""
    return SelfCoder(project_root=project_root)


__all__ = [
    "CodeLocation",
    "CodeSymbol",
    "Patch",
    "Snapshot",
    "CodeParser",
    "PatchGenerator",
    "TestRunner",
    "PythonCodeParser",
    "DefaultPatchGenerator",
    "DefaultTestRunner",
    "SelfCoder",
    "create_self_coder",
    "DEFAULT_SNAPSHOT_DIR_NAME",
    "DEFAULT_PATCH_DIR_NAME",
    "DEFAULT_MAX_SNAPSHOTS",
]
