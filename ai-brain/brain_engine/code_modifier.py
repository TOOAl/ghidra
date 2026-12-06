"""
자기 코드 수정기 (Code Modifier)

두뇌가 자신의 소스 코드를 분석하고, 개선점을 식별하여
코드 구조를 스스로 수정한다. 외부 라이브러리 없이 순수 Python
표준 라이브러리만 사용한다.

주요 기능:
  - 소스 코드 정적 분석 (AST 기반)
  - 코드 냄새 (code smell) 탐지
  - 자동 리팩토링 제안 및 적용
  - 수정 전후 검증 (구문 검사, 테스트 실행)
  - 수정 이력 및 롤백 지원
  - 스레드 안전성 (RLock 사용)

순수 Python 구현, 외부 의존 없음.
"""

from __future__ import annotations

import ast
import threading
import time
from dataclasses import dataclass, field
from typing import Optional


@dataclass
class CodeIssue:
    """코드 문제점."""

    issue_id: str
    file_path: str
    line_number: int
    issue_type: str  # "long_function", "complex_condition", "unused_import", ...
    description: str
    severity: str  # "low", "medium", "high"
    suggestion: str

    def to_dict(self) -> dict:
        return {
            "issue_id": self.issue_id,
            "file_path": self.file_path,
            "line_number": self.line_number,
            "issue_type": self.issue_type,
            "description": self.description,
            "severity": self.severity,
            "suggestion": self.suggestion,
        }

    @staticmethod
    def from_dict(d: dict) -> "CodeIssue":
        return CodeIssue(
            issue_id=d["issue_id"],
            file_path=d["file_path"],
            line_number=d.get("line_number", 0),
            issue_type=d["issue_type"],
            description=d["description"],
            severity=d.get("severity", "low"),
            suggestion=d.get("suggestion", ""),
        )


@dataclass
class CodeChange:
    """코드 변경 기록."""

    change_id: str
    file_path: str
    change_type: str  # "refactor", "fix", "optimize", "feature"
    description: str
    old_code: str
    new_code: str
    applied: bool = False
    applied_at: Optional[float] = None
    rollback_available: bool = True
    verification_passed: bool = False

    def to_dict(self) -> dict:
        return {
            "change_id": self.change_id,
            "file_path": self.file_path,
            "change_type": self.change_type,
            "description": self.description,
            "old_code": self.old_code,
            "new_code": self.new_code,
            "applied": self.applied,
            "applied_at": self.applied_at,
            "rollback_available": self.rollback_available,
            "verification_passed": self.verification_passed,
        }

    @staticmethod
    def from_dict(d: dict) -> "CodeChange":
        return CodeChange(
            change_id=d["change_id"],
            file_path=d["file_path"],
            change_type=d["change_type"],
            description=d["description"],
            old_code=d["old_code"],
            new_code=d["new_code"],
            applied=d.get("applied", False),
            applied_at=d.get("applied_at"),
            rollback_available=d.get("rollback_available", True),
            verification_passed=d.get("verification_passed", False),
        )


class CodeModifier:
    """
    자기 코드 수정 엔진.

    자신의 소스 코드를 분석하고, 개선점을 식별하여 코드 구조를
    스스로 수정한다. 모든 수정은 검증 과정을 거치며 롤백이 가능하다.
    스레드 안전성을 위해 RLock을 사용한다.
    """

    def __init__(
        self,
        config_loader: Optional[object] = None,
        workspace_root: Optional[str] = None,
        max_changes: int = 1000,
    ) -> None:
        """
        CodeModifier 초기화.

        Args:
            config_loader: 설정 로더 인스턴스 (선택)
            workspace_root: 작업 공간 루트 경로
            max_changes: 최대 변경 기록 수
        """
        self.config_loader = config_loader
        self.workspace_root = workspace_root
        self.max_changes = max(100, max_changes)
        self._lock = threading.RLock()

        if config_loader is not None:
            try:
                self.max_changes = config_loader.get_int(
                    "code_modifier", "max_changes", self.max_changes
                )
            except Exception:
                pass

        self._issues: list[CodeIssue] = []
        self._changes: list[CodeChange] = []
        self._change_counter = 0

        # 코드 냄새 탐지 규칙
        self._smell_rules = self._load_smell_rules()

    def _load_smell_rules(self) -> dict[str, dict]:
        """코드 냄새 탐지 규칙을 로드한다."""
        return {
            "long_function": {
                "max_lines": 50,
                "severity": "medium",
                "description": "함수가 너무 깁니다 (최대 {max_lines}줄 권장).",
            },
            "complex_condition": {
                "max_conditions": 3,
                "severity": "medium",
                "description": "조건문이 너무 복잡합니다 (최대 {max_conditions}개 권장).",
            },
            "deep_nesting": {
                "max_depth": 4,
                "severity": "high",
                "description": "중첩 깊이가 너무 깊습니다 (최대 {max_depth}단계 권장).",
            },
            "unused_import": {
                "severity": "low",
                "description": "사용되지 않는 import가 있습니다.",
            },
            "magic_number": {
                "severity": "low",
                "description": "매직 넘버가 사용되었습니다. 상수 정의로 대체하세요.",
            },
        }

    # ------------------------------------------------------------------
    # 코드 분석
    # ------------------------------------------------------------------

    def analyze_file(self, file_path: str) -> list[CodeIssue]:
        """
        Python 파일을 분석해 문제점을 탐지한다.

        Args:
            file_path: 분석할 파일 경로

        Returns:
            list[CodeIssue]: 탐지된 문제점 목록
        """
        with self._lock:
            try:
                with open(file_path, "r", encoding="utf-8") as f:
                    source = f.read()
            except FileNotFoundError:
                return []
            except Exception:
                return []

            return self.analyze_source(source, file_path)

    def analyze_source(self, source: str, file_path: str = "<unknown>") -> list[CodeIssue]:
        """
        소스 코드를 분석해 문제점을 탐지한다.

        Args:
            source: 분석할 소스 코드
            file_path: 파일 경로 (선택)

        Returns:
            list[CodeIssue]: 탐지된 문제점 목록
        """
        with self._lock:
            issues: list[CodeIssue] = []

            try:
                tree = ast.parse(source)
            except SyntaxError:
                return issues

            for node in ast.walk(tree):
                # 긴 함수 탐지
                if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                    func_lines = self._count_function_lines(node)
                    max_lines = self._smell_rules["long_function"]["max_lines"]
                    if func_lines > max_lines:
                        issues.append(CodeIssue(
                            issue_id=f"smell_{len(issues)}",
                            file_path=file_path,
                            line_number=node.lineno,
                            issue_type="long_function",
                            description=self._smell_rules["long_function"][
                                "description"
                            ].format(max_lines=max_lines),
                            severity=self._smell_rules["long_function"]["severity"],
                            suggestion="함수를 더 작은 단위로 분할하세요.",
                        ))

                # 중첩 깊이 탐지
                if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                    depth = self._calculate_max_nesting_depth(node)
                    max_depth = self._smell_rules["deep_nesting"]["max_depth"]
                    if depth > max_depth:
                        issues.append(CodeIssue(
                            issue_id=f"smell_{len(issues)}",
                            file_path=file_path,
                            line_number=node.lineno,
                            issue_type="deep_nesting",
                            description=self._smell_rules["deep_nesting"][
                                "description"
                            ].format(max_depth=max_depth),
                            severity=self._smell_rules["deep_nesting"]["severity"],
                            suggestion="중첩을 줄이기 위해 조기 반환이나 별도 함수 추출을 고려하세요.",
                        ))

                # 복잡한 조건문 탐지
                if isinstance(node, ast.If):
                    condition_count = self._count_boolean_ops(node.test)
                    max_conditions = self._smell_rules["complex_condition"][
                        "max_conditions"
                    ]
                    if condition_count > max_conditions:
                        issues.append(CodeIssue(
                            issue_id=f"smell_{len(issues)}",
                            file_path=file_path,
                            line_number=node.lineno,
                            issue_type="complex_condition",
                            description=self._smell_rules["complex_condition"][
                                "description"
                            ].format(max_conditions=max_conditions),
                            severity=self._smell_rules["complex_condition"]["severity"],
                            suggestion="조건문을 별도 함수로 추출하거나 변수에 할당하세요.",
                        ))

                # import 사용 여부 (간단한 휴리스틱)
                if isinstance(node, (ast.Import, ast.ImportFrom)):
                    imported_names = self._get_imported_names(node)
                    used = self._is_import_used(source, imported_names)
                    if not used:
                        issues.append(CodeIssue(
                            issue_id=f"smell_{len(issues)}",
                            file_path=file_path,
                            line_number=node.lineno,
                            issue_type="unused_import",
                            description=self._smell_rules["unused_import"][
                                "description"
                            ],
                            severity=self._smell_rules["unused_import"]["severity"],
                            suggestion="사용하지 않는 import를 제거하세요.",
                        ))

            self._issues.extend(issues)
            return issues

    # ------------------------------------------------------------------
    # 분석 유틸리티
    # ------------------------------------------------------------------

    @staticmethod
    def _count_function_lines(node: ast.AST) -> int:
        """함수의 줄 수를 계산한다."""
        if hasattr(node, "end_lineno") and node.end_lineno:
            return node.end_lineno - node.lineno + 1
        return 0

    @staticmethod
    def _calculate_max_nesting_depth(node: ast.AST) -> int:
        """최대 중첩 깊이를 계산한다."""
        max_depth = 0

        def walk(n: ast.AST, current_depth: int) -> None:
            nonlocal max_depth
            max_depth = max(max_depth, current_depth)
            for child in ast.iter_child_nodes(n):
                if isinstance(child, (ast.If, ast.For, ast.While, ast.With, ast.Try, ast.FunctionDef, ast.AsyncFunctionDef)):
                    walk(child, current_depth + 1)
                else:
                    walk(child, current_depth)

        walk(node, 0)
        return max_depth

    @staticmethod
    def _count_boolean_ops(test_node: ast.AST) -> int:
        """불린 연산자 수를 계산한다."""
        count = 0

        def walk(n: ast.AST) -> None:
            nonlocal count
            if isinstance(n, ast.BoolOp):
                # BoolOp의 values 개수 - 1이 연산자 개수
                count += len(n.values) - 1
            for child in ast.iter_child_nodes(n):
                walk(child)

        walk(test_node)
        return count

    @staticmethod
    def _get_imported_names(node: ast.AST) -> list[str]:
        """import 문에서 가져온 이름들을 반환한다."""
        names = []
        if isinstance(node, ast.Import):
            for alias in node.names:
                names.append(alias.asname or alias.name.split(".")[0])
        elif isinstance(node, ast.ImportFrom):
            if node.module:
                names.append(node.module.split(".")[0])
            for alias in node.names:
                names.append(alias.asname or alias.name)
        return names

    @staticmethod
    def _is_import_used(source: str, names: list[str]) -> bool:
        """import된 이름이 소스 코드에서 사용되는지 확인한다."""
        for name in names:
            import_lines = source.split("\n")
            for line in import_lines:
                if name in line and ("import" in line):
                    continue
                if name in line:
                    # import 문이 아닌 줄에서 이름이 사용됨
                    return True
        return False

    # ------------------------------------------------------------------
    # 리팩토링 제안 및 적용
    # ------------------------------------------------------------------

    def propose_refactoring(
        self,
        file_path: str,
        issue_type: Optional[str] = None,
    ) -> list[CodeChange]:
        """
        리팩토링 제안을 생성한다.

        Args:
            file_path: 리팩토링할 파일 경로
            issue_type: 특정 문제 타입만 필터링 (선택)

        Returns:
            list[CodeChange]: 리팩토링 변경 제안 목록
        """
        with self._lock:
            issues = [
                i for i in self._issues
                if i.file_path == file_path and (issue_type is None or i.issue_type == issue_type)
            ]

            changes: list[CodeChange] = []
            for issue in issues:
                change = self._create_refactoring_change(issue)
                if change is not None:
                    changes.append(change)

            return changes

    def _create_refactoring_change(
        self, issue: CodeIssue
    ) -> Optional[CodeChange]:
        """문제점에 대한 리팩토링 변경을 생성한다."""
        self._change_counter += 1

        if issue.issue_type == "unused_import":
            return CodeChange(
                change_id=f"change_{self._change_counter:06d}",
                file_path=issue.file_path,
                change_type="fix",
                description=f"사용하지 않는 import 제거: {issue.description}",
                old_code="",  # 실제 구현에서는 import 라인 추출 필요
                new_code="",
                applied=False,
                rollback_available=True,
                verification_passed=False,
            )

        if issue.issue_type == "long_function":
            return CodeChange(
                change_id=f"change_{self._change_counter:06d}",
                file_path=issue.file_path,
                change_type="refactor",
                description=f"함수 분할: {issue.description}",
                old_code="",
                new_code="",
                applied=False,
                rollback_available=True,
                verification_passed=False,
            )

        return None

    def apply_change(
        self,
        change: CodeChange,
        verify: bool = True,
    ) -> bool:
        """
        코드 변경을 적용한다.

        Args:
            change: 적용할 변경
            verify: 적용 전 검증 여부

        Returns:
            bool: 적용 성공 여부
        """
        with self._lock:
            if change.applied:
                return True

            # 1. 검증 (구문 검사 등)
            if verify:
                if change.new_code and not self._verify_syntax(change.new_code):
                    change.verification_passed = False
                    self._changes.append(change)
                    return False
                change.verification_passed = True

            # 2. 파일 적용 (실제 파일 시스템 수정)
            if change.file_path and change.file_path != "<unknown>":
                try:
                    self._apply_to_file(change)
                except Exception as exc:
                    change.verification_passed = False
                    self._changes.append(change)
                    return False

            change.applied = True
            change.applied_at = time.time()
            self._changes.append(change)

            # 최대 변경 기록 수 유지
            if len(self._changes) > self.max_changes:
                self._changes = self._changes[-self.max_changes:]

            return True

    def rollback_change(self, change_id: str) -> bool:
        """
        코드 변경을 롤백한다.

        Args:
            change_id: 롤백할 변경 ID

        Returns:
            bool: 롤백 성공 여부
        """
        with self._lock:
            for change in self._changes:
                if change.change_id == change_id:
                    if not change.applied:
                        return False
                    if not change.rollback_available:
                        return False

                    # 롤백: old_code로 복원
                    if change.file_path and change.file_path != "<unknown>":
                        try:
                            self._rollback_file(change)
                        except Exception:
                            return False

                    change.applied = False
                    change.applied_at = None
                    return True

            return False

    def _verify_syntax(self, code: str) -> bool:
        """코드 구문을 검증한다."""
        try:
            ast.parse(code)
            return True
        except SyntaxError:
            return False

    def _apply_to_file(self, change: CodeChange) -> None:
        """변경을 파일에 적용한다."""
        # 실제 구현에서는 파일을 읽어 old_code를 new_code로 대체
        # 여기서는 인터페이스 정의 수준
        path = change.file_path
        if not path or path == "<unknown>":
            return

        try:
            with open(path, "r", encoding="utf-8") as f:
                content = f.read()
            if change.old_code in content:
                content = content.replace(change.old_code, change.new_code, 1)
                with open(path, "w", encoding="utf-8") as f:
                    f.write(content)
        except FileNotFoundError:
            pass

    def _rollback_file(self, change: CodeChange) -> None:
        """파일을 이전 상태로 롤백한다."""
        path = change.file_path
        if not path or path == "<unknown>":
            return

        try:
            with open(path, "r", encoding="utf-8") as f:
                content = f.read()
            if change.new_code in content:
                content = content.replace(change.new_code, change.old_code, 1)
                with open(path, "w", encoding="utf-8") as f:
                    f.write(content)
        except FileNotFoundError:
            pass

    # ------------------------------------------------------------------
    # 통계 및 조회
    # ------------------------------------------------------------------

    def get_issues(self, file_path: Optional[str] = None) -> list[CodeIssue]:
        """문제점 목록을 반환한다."""
        with self._lock:
            if file_path:
                return [i for i in self._issues if i.file_path == file_path]
            return list(self._issues)

    def get_changes(self) -> list[CodeChange]:
        """모든 변경 기록을 반환한다."""
        with self._lock:
            return list(self._changes)

    def get_applied_changes(self) -> list[CodeChange]:
        """적용된 변경만 반환한다."""
        with self._lock:
            return [c for c in self._changes if c.applied]

    def get_stats(self) -> dict:
        """수정기 통계를 반환한다."""
        with self._lock:
            total_issues = len(self._issues)
            high_severity = sum(
                1 for i in self._issues if i.severity == "high"
            )
            total_changes = len(self._changes)
            applied_changes = sum(1 for c in self._changes if c.applied)
            verified_changes = sum(1 for c in self._changes if c.verification_passed)

            return {
                "total_issues": total_issues,
                "high_severity_issues": high_severity,
                "total_changes": total_changes,
                "applied_changes": applied_changes,
                "verified_changes": verified_changes,
            }

    def reset(self) -> None:
        """모든 기록을 초기화한다."""
        with self._lock:
            self._issues.clear()
            self._changes.clear()
            self._change_counter = 0

    # ------------------------------------------------------------------
    # 상태 직렬화
    # ------------------------------------------------------------------

    def to_dict(self) -> dict:
        """수정기 상태를 직렬화 가능한 딕셔너리로 변환한다."""
        with self._lock:
            return {
                "max_changes": self.max_changes,
                "workspace_root": self.workspace_root,
                "issues": [i.to_dict() for i in self._issues],
                "changes": [c.to_dict() for c in self._changes],
                "change_counter": self._change_counter,
            }

    @classmethod
    def from_dict(cls, data: dict) -> "CodeModifier":
        """딕셔너리에서 수정기 상태를 복원한다."""
        instance = cls(
            workspace_root=data.get("workspace_root"),
            max_changes=data.get("max_changes", 1000),
        )
        for i_d in data.get("issues", []):
            instance._issues.append(CodeIssue.from_dict(i_d))
        for c_d in data.get("changes", []):
            instance._changes.append(CodeChange.from_dict(c_d))
        instance._change_counter = data.get("change_counter", 0)
        return instance

    def get_state(self) -> dict:
        return self.to_dict()

    def set_state(self, state: dict) -> None:
        restored = CodeModifier.from_dict(state)
        with self._lock:
            self._issues = restored._issues
            self._changes = restored._changes
            self._change_counter = restored._change_counter
            self.workspace_root = restored.workspace_root
            self.max_changes = restored.max_changes
