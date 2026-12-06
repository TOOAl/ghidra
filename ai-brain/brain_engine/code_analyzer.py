"""
코드 정적 분석 모듈 (Code Static Analyzer)

Python 소스 코드를 정적 분석하여 구조 정보, 메트릭, 버그 패턴을
추출한다. 외부 라이브러리(예: tree-sitter, pylint) 없이 순수 Python
표준 라이브러리(ast)만 사용한다.

주요 기능:
  - Python 소스 코드 파싱 (ast 모듈)
  - 함수, 클래스, import 문 추출
  - 순환 복잡도 (Cyclomatic Complexity) 계산
  - 미사용 변수/import 탐지
  - 코드 메트릭 (줄 수, 함수 수, 클래스 수 등)
  - 버그 패턴 탐지 (베어 except, 정의되지 않은 변수 등)
  - 스레드 안전성 (RLock 사용)

순수 Python 구현, 외부 의존 없음.
"""

from __future__ import annotations

import ast
import threading
from dataclasses import dataclass, field
from typing import Optional


@dataclass
class FunctionInfo:
    """함수 정보."""

    name: str
    line_start: int
    line_end: int
    args: list[str]
    decorators: list[str]
    is_async: bool
    complexity: int = 0
    docstring: Optional[str] = None


@dataclass
class ClassInfo:
    """클래스 정보."""

    name: str
    line_start: int
    line_end: int
    methods: list[str] = field(default_factory=list)
    bases: list[str] = field(default_factory=list)
    decorators: list[str] = field(default_factory=list)
    docstring: Optional[str] = None


@dataclass
class ImportInfo:
    """import 문 정보."""

    module: str
    names: list[str] = field(default_factory=list)
    line: int = 0
    is_from_import: bool = False


@dataclass
class CodeMetrics:
    """코드 메트릭."""

    total_lines: int = 0
    code_lines: int = 0
    blank_lines: int = 0
    comment_lines: int = 0
    function_count: int = 0
    class_count: int = 0
    import_count: int = 0
    avg_complexity: float = 0.0
    max_complexity: int = 0
    total_complexity: int = 0


@dataclass
class BugPattern:
    """탐지된 버그 패턴."""

    type: str  # "unused_import", "bare_except", "undefined_variable", etc.
    line: int
    message: str
    severity: str  # "low", "medium", "high"


@dataclass
class AnalysisResult:
    """정적 분석 결과."""

    file_path: str
    functions: list[FunctionInfo] = field(default_factory=list)
    classes: list[ClassInfo] = field(default_factory=list)
    imports: list[ImportInfo] = field(default_factory=list)
    metrics: CodeMetrics = field(default_factory=CodeMetrics)
    bug_patterns: list[BugPattern] = field(default_factory=list)
    undefined_variables: list[str] = field(default_factory=list)
    unused_variables: list[str] = field(default_factory=list)


class CodeAnalyzer:
    """
    Python 소스 코드 정적 분석기.

    ast 모듈을 사용하여 소스 코드를 파싱하고,
    구조 정보, 메트릭, 버그 패턴을 추출한다.

    모든 분석 규칙은 확정적이며 확률 기반이 아니다.
    스레드 안전성을 위해 RLock을 사용한다.
    """

    # 순환 복잡도를 증가시키는 노드 타입
    _COMPLEXITY_NODES = (
        ast.If,
        ast.For,
        ast.While,
        ast.Try,
        ast.With,
        ast.ExceptHandler,
        ast.BoolOp,
        ast.comprehension,
    )

    # 기본 내장 함수/타입 (정의되지 않은 변수에서 제외)
    _BUILTINS = {
        "abs", "all", "any", "ascii", "bin", "bool", "breakpoint", "bytearray",
        "bytes", "callable", "chr", "classmethod", "compile", "complex", "delattr",
        "dict", "dir", "divmod", "enumerate", "eval", "exec", "filter", "float",
        "format", "frozenset", "getattr", "globals", "hasattr", "hash", "help",
        "hex", "id", "input", "int", "isinstance", "issubclass", "iter", "len",
        "list", "locals", "map", "max", "memoryview", "min", "next", "object",
        "oct", "open", "ord", "pow", "print", "property", "range", "repr",
        "reversed", "round", "set", "setattr", "slice", "sorted", "staticmethod",
        "str", "sum", "super", "tuple", "type", "vars", "zip", "__import__",
        "True", "False", "None",
    }

    def __init__(
        self,
        config_loader: Optional[object] = None,
        max_complexity_threshold: int = 10,
    ) -> None:
        """
        CodeAnalyzer 초기화.

        Args:
            config_loader: 설정 로더 인스턴스 (선택)
            max_complexity_threshold: 순환 복잡도 임계값
        """
        self.config_loader = config_loader
        self.max_complexity_threshold = max_complexity_threshold
        self._lock = threading.RLock()

        # 설정 로더에서 임계값 읽기 (설정 파일이 있는 경우)
        if config_loader is not None:
            try:
                self.max_complexity_threshold = config_loader.get_int(
                    "code_analyzer", "max_complexity_threshold", 10
                )
            except Exception:
                pass

    # ------------------------------------------------------------------
    # 메인 분석 메서드
    # ------------------------------------------------------------------

    def analyze(self, source_code: str, file_path: str = "<unknown>") -> AnalysisResult:
        """
        Python 소스 코드를 정적 분석한다.

        Args:
            source_code: 분석할 Python 소스 코드
            file_path: 파일 경로 (결과에 기록됨)

        Returns:
            AnalysisResult: 분석 결과
        """
        with self._lock:
            result = AnalysisResult(file_path=file_path)

            try:
                tree = ast.parse(source_code, filename=file_path)
            except SyntaxError as e:
                result.bug_patterns.append(
                    BugPattern(
                        type="syntax_error",
                        line=e.lineno or 0,
                        message=f"구문 오류: {e.msg}",
                        severity="high",
                    )
                )
                return result

            lines = source_code.splitlines()
            result.metrics.total_lines = len(lines)
            result.metrics.code_lines, result.metrics.blank_lines, result.metrics.comment_lines = self._count_lines(lines)

            # 임포트 수집
            self._collect_imports(tree, result)

            # 함수 및 클래스 수집
            self._collect_functions_and_classes(tree, result)

            # 메트릭 계산
            self._compute_metrics(result)

            # 버그 패턴 탐지
            self._detect_bug_patterns(tree, result, source_code)

            # 미사용 변수 탐지
            self._detect_unused_variables(tree, result)

            return result

    def analyze_file(self, file_path: str) -> AnalysisResult:
        """
        파일을 읽어 정적 분석한다.

        Args:
            file_path: 분석할 파일 경로

        Returns:
            AnalysisResult: 분석 결과
        """
        with self._lock:
            try:
                with open(file_path, "r", encoding="utf-8") as f:
                    source_code = f.read()
            except (OSError, UnicodeDecodeError) as e:
                result = AnalysisResult(file_path=file_path)
                result.bug_patterns.append(
                    BugPattern(
                        type="file_error",
                        line=0,
                        message=f"파일 읽기 실패: {e}",
                        severity="high",
                    )
                )
                return result

            return self.analyze(source_code, file_path)

    # ------------------------------------------------------------------
    # 내부 분석 메서드
    # ------------------------------------------------------------------

    @staticmethod
    def _count_lines(lines: list[str]) -> tuple[int, int, int]:
        """코드 줄, 빈 줄, 주석 줄 수를 계산한다."""
        code = 0
        blank = 0
        comment = 0
        in_multiline_comment = False

        for line in lines:
            stripped = line.strip()

            if not stripped:
                blank += 1
                continue

            # 멀티라인 문자열 처리 (간단한 휴리스틱)
            if '"""' in stripped or "'''" in stripped:
                in_multiline_comment = not in_multiline_comment
                comment += 1
                continue

            if in_multiline_comment:
                comment += 1
                continue

            if stripped.startswith("#"):
                comment += 1
            else:
                code += 1

        return code, blank, comment

    def _collect_imports(self, tree: ast.AST, result: AnalysisResult) -> None:
        """import 문을 수집한다."""
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    result.imports.append(
                        ImportInfo(
                            module=alias.name,
                            names=[alias.asname or alias.name],
                            line=node.lineno,
                            is_from_import=False,
                        )
                    )
                    result.metrics.import_count += 1
            elif isinstance(node, ast.ImportFrom):
                module = node.module or ""
                names = [alias.name for alias in node.names]
                result.imports.append(
                    ImportInfo(
                        module=module,
                        names=names,
                        line=node.lineno,
                        is_from_import=True,
                    )
                )
                result.metrics.import_count += 1

    def _collect_functions_and_classes(
        self, tree: ast.AST, result: AnalysisResult
    ) -> None:
        """함수와 클래스 정보를 수집한다."""
        for node in ast.walk(tree):
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                complexity = self._calculate_complexity(node)
                decorators = [self._get_decorator_name(d) for d in node.decorator_list]
                args = [arg.arg for arg in node.args.args]
                docstring = ast.get_docstring(node)

                func_info = FunctionInfo(
                    name=node.name,
                    line_start=node.lineno,
                    line_end=node.end_lineno or node.lineno,
                    args=args,
                    decorators=decorators,
                    is_async=isinstance(node, ast.AsyncFunctionDef),
                    complexity=complexity,
                    docstring=docstring,
                )
                result.functions.append(func_info)
                result.metrics.function_count += 1
                result.metrics.total_complexity += complexity
                if complexity > result.metrics.max_complexity:
                    result.metrics.max_complexity = complexity

            elif isinstance(node, ast.ClassDef):
                methods = [
                    n.name
                    for n in node.body
                    if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef))
                ]
                bases = [self._get_base_name(b) for b in node.bases]
                decorators = [self._get_decorator_name(d) for d in node.decorator_list]
                docstring = ast.get_docstring(node)

                class_info = ClassInfo(
                    name=node.name,
                    line_start=node.lineno,
                    line_end=node.end_lineno or node.lineno,
                    methods=methods,
                    bases=bases,
                    decorators=decorators,
                    docstring=docstring,
                )
                result.classes.append(class_info)
                result.metrics.class_count += 1

    @staticmethod
    def _calculate_complexity(node: ast.AST) -> int:
        """순환 복잡도를 계산한다."""
        complexity = 1  # 기본 복잡도
        for child in ast.walk(node):
            if isinstance(child, CodeAnalyzer._COMPLEXITY_NODES):
                complexity += 1
        return complexity

    @staticmethod
    def _get_decorator_name(decorator: ast.expr) -> str:
        """데코레이터 이름을 반환한다."""
        if isinstance(decorator, ast.Name):
            return decorator.id
        elif isinstance(decorator, ast.Attribute):
            return decorator.attr
        elif isinstance(decorator, ast.Call):
            return CodeAnalyzer._get_decorator_name(decorator.func)
        return "unknown"

    @staticmethod
    def _get_base_name(base: ast.expr) -> str:
        """클래스 상속 기반 클래스 이름을 반환한다."""
        if isinstance(base, ast.Name):
            return base.id
        elif isinstance(base, ast.Attribute):
            return base.attr
        return "unknown"

    def _compute_metrics(self, result: AnalysisResult) -> None:
        """메트릭을 계산한다."""
        if result.functions:
            result.metrics.avg_complexity = (
                result.metrics.total_complexity / len(result.functions)
            )

    def _detect_bug_patterns(
        self, tree: ast.AST, result: AnalysisResult, source_code: str
    ) -> None:
        """버그 패턴을 탐지한다."""
        for node in ast.walk(tree):
            # 베어 except 탐지 (except: without exception type)
            if isinstance(node, ast.ExceptHandler) and node.type is None:
                result.bug_patterns.append(
                    BugPattern(
                        type="bare_except",
                        line=node.lineno,
                        message="베어 except 블록: 예외 타입을 지정하지 않음",
                        severity="medium",
                    )
                )

            # 미사용 import 탐지 (후처리 단계에서 처리)

    def _detect_unused_variables(
        self, tree: ast.AST, result: AnalysisResult, source_code: str = ""
    ) -> None:
        """미사용 변수와 정의되지 않은 변수를 탐지한다."""
        # 모든 이름 수집
        defined_names: set[str] = set()
        used_names: set[str] = set()
        imported_names: dict[str, int] = {}  # 이름 -> 라인

        # 임포트된 이름 기록
        for imp in result.imports:
            for name in imp.names:
                imported_names[name] = imp.line
                defined_names.add(name)

        # 함수/클래스 정의는 정의된 이름으로 기록
        for func in result.functions:
            defined_names.add(func.name)
            for arg in func.args:
                defined_names.add(arg)

        for cls in result.classes:
            defined_names.add(cls.name)

        # AST 순회로 정의 및 사용 추적
        for node in ast.walk(tree):
            if isinstance(node, ast.Name):
                if isinstance(node.ctx, ast.Store):
                    defined_names.add(node.id)
                elif isinstance(node.ctx, ast.Load):
                    used_names.add(node.id)

            # 함수 인자도 정의된 이름으로 기록
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                for arg in node.args.args:
                    defined_names.add(arg.arg)
                for arg in node.args.posonlyargs:
                    defined_names.add(arg.arg)
                for arg in node.args.kwonlyargs:
                    defined_names.add(arg.arg)
                if node.args.vararg:
                    defined_names.add(node.args.vararg.arg)
                if node.args.kwarg:
                    defined_names.add(node.args.kwarg.arg)

        # 정의되지 않은 변수 (사용되지만 정의되지 않은 이름)
        for name in used_names:
            if name not in defined_names and name not in self._BUILTINS:
                result.undefined_variables.append(name)

        # 미사용 import (정의되었지만 사용되지 않은 import 이름)
        for name, line in imported_names.items():
            if name not in used_names and name not in self._BUILTINS:
                result.unused_variables.append(name)
                result.bug_patterns.append(
                    BugPattern(
                        type="unused_import",
                        line=line,
                        message=f"미사용 import: '{name}'",
                        severity="low",
                    )
                )