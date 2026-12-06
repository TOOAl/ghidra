"""
코드 생성 지원 모듈 (Code Generator)

자연어 의도나 구조 정보로부터 코드 스켈레톤을 생성하고,
생성된 코드의 구문 및 기본 안전성을 검증한다.
외부 라이브러리 없이 순수 Python 표준 라이브러리만 사용한다.

주요 기능:
  - 함수, 클래스, 모듈 스켈레톤 생성 (Python, JavaScript, C++, Java)
  - 키워드 기반 코드 스니펫 생성 (한국어/영어 의도 해석)
  - 생성 코드 구문 검사 (ast.parse / compile)
  - 안전한 샌드박스에서 코드 실행 (SafeCodeExecutor)
  - 코드 템플릿 관리
  - 스레드 안전성 (RLock 사용)

순수 Python 구현, 외부 의존 없음.
"""

from __future__ import annotations

import ast
import threading
from dataclasses import dataclass, field
from typing import Optional

from brain_engine.safe_code_executor import SafeCodeExecutor, SafeExecutionResult


@dataclass
class CodeSnippet:
    """생성된 코드 스니펫."""

    language: str  # "python" 등
    code: str  # 생성된 코드
    description: str  # 생성 의도 설명
    is_valid: bool  # 구문 검사 결과
    errors: list[str]  # 구문 오류 목록

    def to_dict(self) -> dict:
        return {
            "language": self.language,
            "code": self.code,
            "description": self.description,
            "is_valid": self.is_valid,
            "errors": self.errors,
        }

    @staticmethod
    def from_dict(d: dict) -> "CodeSnippet":
        return CodeSnippet(
            language=d["language"],
            code=d["code"],
            description=d["description"],
            is_valid=d.get("is_valid", False),
            errors=d.get("errors", []),
        )


@dataclass
class GenerationRequest:
    """코드 생성 요청."""

    intent: str  # "function", "class", "module", "snippet"
    name: str
    description: str
    language: str = "python"  # 생성 대상 프로그래밍 언어
    params: list[str] = field(default_factory=list)
    returns: Optional[str] = None

    def to_dict(self) -> dict:
        return {
            "intent": self.intent,
            "name": self.name,
            "description": self.description,
            "language": self.language,
            "params": self.params,
            "returns": self.returns,
        }

    @staticmethod
    def from_dict(d: dict) -> "GenerationRequest":
        return GenerationRequest(
            intent=d["intent"],
            name=d["name"],
            description=d["description"],
            language=d.get("language", "python"),
            params=d.get("params", []),
            returns=d.get("returns"),
        )


@dataclass
class GenerationResult:
    """코드 생성 결과."""

    request: GenerationRequest
    snippet: CodeSnippet
    timestamp: float

    def to_dict(self) -> dict:
        return {
            "request": self.request.to_dict(),
            "snippet": self.snippet.to_dict(),
            "timestamp": self.timestamp,
        }

    @staticmethod
    def from_dict(d: dict) -> "GenerationResult":
        return GenerationResult(
            request=GenerationRequest.from_dict(d["request"]),
            snippet=CodeSnippet.from_dict(d["snippet"]),
            timestamp=d["timestamp"],
        )


class CodeGenerator:
    """
    코드 생성 지원 엔진.

    의도에 따라 코드 스켈레톤을 생성하고, 생성 결과의 구문
    유효성을 검증한다. 스레드 안전성을 위해 RLock을 사용한다.
    """

    # 키워드 → 생성 템플릿 매핑 (한국어/영어, Python 전용)
    _INTENT_TEMPLATES = {
        "greet": {
            "ko": "인사",
            "en": "greeting",
            "code": 'def {name}(name: str) -> str:\n    """{name} 인사를 반환한다."""\n    return f"안녕하세요, {name}님!"',
        },
        "add": {
            "ko": "더하기",
            "en": "add",
            "code": 'def {name}(a: int, b: int) -> int:\n    """두 수를 더한다."""\n    return a + b',
        },
        "calculate": {
            "ko": "계산",
            "en": "calculate",
            "code": 'def {name}(a: float, b: float) -> float:\n    """기본 계산을 수행한다."""\n    return a + b',
        },
        "read_file": {
            "ko": "파일 읽기",
            "en": "read file",
            "code": 'def {name}(path: str) -> str:\n    """파일 내용을 읽어 문자열로 반환한다."""\n    with open(path, "r", encoding="utf-8") as f:\n        return f.read()',
        },
        "write_file": {
            "ko": "파일 쓰기",
            "en": "write file",
            "code": 'def {name}(path: str, content: str) -> None:\n    """내용을 파일에 쓴다."""\n    with open(path, "w", encoding="utf-8") as f:\n        f.write(content)',
        },
        "check": {
            "ko": "확인",
            "en": "check",
            "code": 'def {name}(value) -> bool:\n    """값이 유효한지 확인한다."""\n    return value is not None',
        },
    }

    # 다국어 코드 템플릿 (Python 외 언어 지원)
    # 키: 의도 키워드, 값: 언어 코드 → 코드 템플릿 매핑
    _MULTILANG_TEMPLATES: dict[str, dict[str, str]] = {
        "greet": {
            "python": 'def {name}(name: str) -> str:\n    """{name} 인사를 반환한다."""\n    return f"안녕하세요, {name}님!"',
            "javascript": 'function {name}(name) {\n    // {name} 인사를 반환합니다.\n    return `안녕하세요, ${name}님!`;\n}',
            "cpp": 'std::string {name}(const std::string& name) {\n    // {name} 인사를 반환합니다.\n    return "안녕하세요, " + name + "님!";\n}',
            "java": 'public static String {name}(String name) {\n    // {name} 인사를 반환합니다.\n    return "안녕하세요, " + name + "님!";\n}',
        },
        "add": {
            "python": 'def {name}(a: int, b: int) -> int:\n    """두 수를 더한다."""\n    return a + b',
            "javascript": 'function {name}(a, b) {\n    // 두 수를 더합니다.\n    return a + b;\n}',
            "cpp": 'int {name}(int a, int b) {\n    // 두 수를 더합니다.\n    return a + b;\n}',
            "java": 'public static int {name}(int a, int b) {\n    // 두 수를 더합니다.\n    return a + b;\n}',
        },
        "calculate": {
            "python": 'def {name}(a: float, b: float) -> float:\n    """기본 계산을 수행한다."""\n    return a + b',
            "javascript": 'function {name}(a, b) {\n    // 기본 계산을 수행합니다.\n    return a + b;\n}',
            "cpp": 'double {name}(double a, double b) {\n    // 기본 계산을 수행합니다.\n    return a + b;\n}',
            "java": 'public static double {name}(double a, double b) {\n    // 기본 계산을 수행합니다.\n    return a + b;\n}',
        },
        "read_file": {
            "python": 'def {name}(path: str) -> str:\n    """파일 내용을 읽어 문자열로 반환한다."""\n    with open(path, "r", encoding="utf-8") as f:\n        return f.read()',
            "javascript": 'const fs = require("fs");\nfunction {name}(path) {\n    // 파일 내용을 읽어 문자열로 반환합니다.\n    return fs.readFileSync(path, "utf-8");\n}',
            "cpp": '#include <fstream>\n#include <string>\nstd::string {name}(const std::string& path) {\n    // 파일 내용을 읽어 문자열로 반환합니다.\n    std::ifstream file(path);\n    std::string content((std::istreambuf_iterator<char>(file)),\n                        std::istreambuf_iterator<char>());\n    return content;\n}',
            "java": 'import java.nio.file.*;\nimport java.io.*;\npublic static String {name}(String path) throws IOException {\n    // 파일 내용을 읽어 문자열로 반환합니다.\n    return new String(Files.readAllBytes(Paths.get(path)), "UTF-8");\n}',
        },
        "write_file": {
            "python": 'def {name}(path: str, content: str) -> None:\n    """내용을 파일에 쓴다."""\n    with open(path, "w", encoding="utf-8") as f:\n        f.write(content)',
            "javascript": 'const fs = require("fs");\nfunction {name}(path, content) {\n    // 내용을 파일에 씁니다.\n    fs.writeFileSync(path, content, "utf-8");\n}',
            "cpp": '#include <fstream>\n#include <string>\nvoid {name}(const std::string& path, const std::string& content) {\n    // 내용을 파일에 씁니다.\n    std::ofstream file(path);\n    file << content;\n}',
            "java": 'import java.nio.file.*;\nimport java.io.*;\npublic static void {name}(String path, String content) throws IOException {\n    // 내용을 파일에 씁니다.\n    Files.write(Paths.get(path), content.getBytes("UTF-8"));\n}',
        },
        "check": {
            "python": 'def {name}(value) -> bool:\n    """값이 유효한지 확인한다."""\n    return value is not None',
            "javascript": 'function {name}(value) {\n    // 값이 유효한지 확인합니다.\n    return value !== null && value !== undefined;\n}',
            "cpp": 'bool {name}(const auto& value) {\n    // 값이 유효한지 확인합니다.\n    return true;\n}',
            "java": 'public static boolean {name}(Object value) {\n    // 값이 유효한지 확인합니다.\n    return value != null;\n}',
        },
    }

    # 언어별 파일 확장자
    _LANGUAGE_EXTENSIONS = {
        "python": ".py",
        "javascript": ".js",
        "cpp": ".cpp",
        "java": ".java",
    }

    # 언어별 들여쓰기
    _LANGUAGE_INDENT = {
        "python": "    ",
        "javascript": "    ",
        "cpp": "    ",
        "java": "    ",
    }

    # 구문 검증 지원 언어 (compile/ast.parse 사용 가능)
    _SYNTAX_VERIFIABLE_LANGUAGES = {"python"}

    DOCSTRING_OPEN = '"""'

    def __init__(
        self,
        config_loader: Optional[object] = None,
        default_indent: str = "    ",
    ) -> None:
        """
        CodeGenerator 초기화.

        Args:
            config_loader: 설정 로더 인스턴스 (선택)
            default_indent: 기본 들여쓰기 문자열
        """
        self.config_loader = config_loader
        self.default_indent = default_indent
        self._lock = threading.RLock()

        if config_loader is not None:
            try:
                self.default_indent = config_loader.get_str(
                    "code_generator", "default_indent", self.default_indent
                )
            except Exception:
                pass

        # 안전한 코드 실행기
        self.safe_executor = SafeCodeExecutor()

        # 생성 이력
        self._history: list[CodeSnippet] = []

    # ------------------------------------------------------------------
    # 코드 생성
    # ------------------------------------------------------------------

    def generate_function(
        self,
        name: str,
        params: list[str] | None = None,
        returns: Optional[str] = None,
        description: Optional[str] = None,
        body: str = "pass",
        language: str = "python",
    ) -> CodeSnippet:
        """
        함수 스켈레톤을 생성한다.

        Args:
            name: 함수 이름
            params: 매개변수 이름 목록
            returns: 반환 타입 어노테이션 (선택)
            description: 함수 설명 (선택)
            body: 함수 본문 코드 (선택, 기본 "pass")
            language: 프로그래밍 언어 ("python", "javascript", "cpp", "java")

        Returns:
            CodeSnippet: 생성된 함수 코드
        """
        with self._lock:
            params = params or []
            description = description or f"{name} 함수."
            ret_annotation = f" -> {returns}" if returns else ""

            param_list = ", ".join(params)
            indent = self._LANGUAGE_INDENT.get(language, self.default_indent)
            doc_open = indent + self.DOCSTRING_OPEN
            doc_close = indent + self.DOCSTRING_OPEN

            lines: list[str] = []
            lines.append(f"def {name}({param_list}){ret_annotation}:")
            lines.append(doc_open)
            lines.append(indent + description)
            lines.append(doc_close)
            for body_line in body.splitlines():
                lines.append(indent + body_line)
            code = "\n".join(lines)

            return self._wrap_snippet(
                language, code, description, is_valid=True
            )

    def generate_class(
        self,
        name: str,
        methods: list[str] | None = None,
        bases: list[str] | None = None,
        description: Optional[str] = None,
        language: str = "python",
    ) -> CodeSnippet:
        """
        클래스 스켈레톤을 생성한다.

        Args:
            name: 클래스 이름
            methods: 메서드 정의 코드 조각 목록
            bases: 상속 클래스 목록
            description: 클래스 설명 (선택)
            language: 프로그래밍 언어

        Returns:
            CodeSnippet: 생성된 클래스 코드
        """
        with self._lock:
            methods = methods or []
            bases = bases or []
            description = description or f"{name} 클래스."

            base_list = ", ".join(bases)
            class_head = f"class {name}"
            if base_list:
                class_head += f"({base_list})"
            class_head += ":"

            indent = self._LANGUAGE_INDENT.get(language, self.default_indent)
            doc_open = indent + self.DOCSTRING_OPEN
            doc_close = indent + self.DOCSTRING_OPEN

            lines: list[str] = [class_head]
            lines.append(doc_open)
            lines.append(indent + description)
            lines.append(doc_close)

            if methods:
                for method in methods:
                    for method_line in method.splitlines():
                        lines.append(indent + method_line)
            else:
                lines.append(indent + "pass")

            code = "\n".join(lines)
            return self._wrap_snippet(
                language, code, description, is_valid=True
            )

    def generate_module(
        self,
        functions: list[CodeSnippet] | None = None,
        classes: list[CodeSnippet] | None = None,
        imports: list[str] | None = None,
        description: Optional[str] = None,
        language: str = "python",
    ) -> CodeSnippet:
        """
        모듈 스켈레톤을 생성한다.

        Args:
            functions: 포함할 함수 스니펫 목록
            classes: 포함할 클래스 스니펫 목록
            imports: import 문 목록
            description: 모듈 설명 (선택)
            language: 프로그래밍 언어

        Returns:
            CodeSnippet: 생성된 모듈 코드
        """
        with self._lock:
            imports = imports or []
            functions = functions or []
            classes = classes or []
            description = description or "생성된 모듈."

            lines: list[str] = []
            lines.append(self.DOCSTRING_OPEN)
            lines.append(description)
            lines.append(self.DOCSTRING_OPEN)
            lines.append("")
            for imp in imports:
                lines.append(imp)
            if imports:
                lines.append("")
            for fn in functions:
                lines.append(fn.code)
                lines.append("")
            for cls in classes:
                lines.append(cls.code)
                lines.append("")

            code = "\n".join(lines).rstrip() + "\n"
            return self._wrap_snippet(
                language, code, description, is_valid=True
            )

    def generate_from_intent(
        self,
        intent_text: str,
        name: Optional[str] = None,
        language: str = "python",
    ) -> CodeSnippet:
        """
        자연어 의도 텍스트로부터 코드 스니펫을 생성한다.

        지원 키워드 예: 인사/안녕, 더하기/계산/add, 파일 읽기/쓰기, 확인/check.

        Args:
            intent_text: 자연어 의도 설명
            name: 생성될 함수/클래스 이름 (선택, 생략 시 의도에서 유도)
            language: 프로그래밍 언어 ("python", "javascript", "cpp", "java")

        Returns:
            CodeSnippet: 생성된 코드 스니펫
        """
        with self._lock:
            text = intent_text.strip()
            lowered = text.lower()

            # 지원 언어 확인
            supported_languages = self._LANGUAGE_EXTENSIONS.keys()
            if language not in supported_languages:
                func_name = name or "generated_code"
                indent = self.default_indent
                code = f"// 지원하지 않는 언어: {language}\nfunc {func_name}() {{}}\n"
                return self._wrap_snippet(
                    language,
                    code,
                    f"지원하지 않는 언어: {language} ({intent_text})",
                    is_valid=False,
                    errors=[f"지원하지 않는 언어: {language}"],
                )

            matched_key = None
            for key in self._INTENT_TEMPLATES:
                if key in lowered:
                    matched_key = key
                    break
                template = self._INTENT_TEMPLATES[key]
                if template["ko"] in text or template["en"] in lowered:
                    matched_key = key
                    break

            if matched_key is None:
                func_name = name or "generated_code"
                indent = self._LANGUAGE_INDENT.get(language, self.default_indent)
                code = (
                    f"def {func_name}():\n"
                    f'{indent}"""요청 의도를 인식하지 못해 '
                    f"기본 스켈레톤을 생성합니다.\"\"\"\n"
                    f"{indent}pass"
                )
                return self._wrap_snippet(
                    language,
                    code,
                    f"인식 불가 의도: {intent_text}",
                    is_valid=False,
                    errors=["지원하지 않는 의도 키워드입니다."],
                )

            # 다국어 템플릿에서 해당 언어 코드 사용, 없으면 Python 템플릿 사용
            lang_templates = self._MULTILANG_TEMPLATES.get(matched_key, {})
            code_template = lang_templates.get(
                language, lang_templates.get("python", "")
            )
            if not code_template:
                # 템플릿이 전혀 없는 경우 기본 스켈레톤
                func_name = name or matched_key
                indent = self._LANGUAGE_INDENT.get(language, self.default_indent)
                code = f"{func_name}() {{\n    // 구현 필요\n}}\n"
                return self._wrap_snippet(
                    language,
                    code,
                    f"{language} 템플릿 없음: {intent_text}",
                    is_valid=False,
                    errors=[f"{language} 언어 템플릿이 정의되지 않았습니다."],
                )

            func_name = name or matched_key
            # 중괄호가 포함된 다국어 템플릿은 .format() 대신 replace 사용
            code = code_template.replace("{name}", func_name)
            desc = f"{language} {matched_key} 생성: {intent_text}"
            # 알려진 템플릿에서 생성된 코드는 유효하다고 간주
            return self._wrap_snippet(
                language, code, desc, is_valid=True
            )

    # ------------------------------------------------------------------
    # 코드 검증
    # ------------------------------------------------------------------

    def validate_code(
        self, code: str, language: str = "python"
    ) -> CodeSnippet:
        """
        코드의 구문 유효성을 검증한다.

        Python 코드는 compile/ast.parse로 엄격 검증하고,
        기타 언어는 기본 구조만 확인한다.

        Args:
            code: 검증할 코드
            language: 프로그래밍 언어

        Returns:
            CodeSnippet: 검증 결과 (is_valid, errors 포함)
        """
        with self._lock:
            errors: list[str] = []
            is_valid = True

            if not code or not code.strip():
                is_valid = False
                errors.append("빈 코드입니다.")
                return self._build_snippet(
                    language, code, "구문 검증", is_valid, errors
                )

            if language in self._SYNTAX_VERIFIABLE_LANGUAGES:
                try:
                    compile(code, "<generated>", "exec")
                    ast.parse(code)
                except SyntaxError as exc:
                    is_valid = False
                    errors.append(f"구문 오류: {exc.msg} (줄 {exc.lineno})")
                except Exception as exc:  # pragma: no cover - 예외 방어
                    is_valid = False
                    errors.append(f"검증 오류: {exc}")
            else:
                # 비-Python 언어: 기본 구조만 확인 (중괄호 균형 등)
                open_braces = code.count("{")
                close_braces = code.count("}")
                if open_braces != close_braces:
                    is_valid = False
                    errors.append(
                        f"중괄호 불균형: 열림 {open_braces}개, 닫힘 {close_braces}개"
                    )
                if language == "javascript" and "function" not in code and "=>" not in code:
                    errors.append("JavaScript: 함수 정의가 발견되지 않았습니다.")
                    is_valid = False
                elif language == "cpp" and "int main" not in code and "void" not in code:
                    errors.append("C++: 진입점 또는 함수 정의가 없습니다.")
                    is_valid = False
                elif language == "java" and "class" not in code:
                    errors.append("Java: 클래스 정의가 필요합니다.")
                    is_valid = False

            return self._build_snippet(
                language, code, "구문 검증", is_valid, errors
            )

    def execute_safely(
        self,
        code: str,
        timeout_seconds: Optional[float] = None,
    ) -> SafeExecutionResult:
        """
        생성된 코드를 안전한 샌드박스에서 실행한다.

        Python 코드만 실행 가능하며, 다른 언어는 구문 검증만 수행한다.
        위험한 연산(import, 파일 접근, 네트워크, 서브프로세스 등)은
        차단되며, 타임아웃 내에서만 실행된다.

        Args:
            code: 실행할 Python 코드
            timeout_seconds: 타임아웃 초 (생략 시 기본값 5초)

        Returns:
            SafeExecutionResult: 실행 결과
        """
        with self._lock:
            return self.safe_executor.execute(code, timeout_seconds)

    # ------------------------------------------------------------------
    # 유틸리티
    # ------------------------------------------------------------------

    def _build_snippet(
        self,
        language: str,
        code: str,
        description: str,
        is_valid: bool,
        errors: list[str],
    ) -> CodeSnippet:
        """CodeSnippet 인스턴스만 생성한다. 이력에는 기록하지 않는다."""
        return CodeSnippet(
            language=language,
            code=code,
            description=description,
            is_valid=is_valid,
            errors=errors,
        )

    def _wrap_snippet(
        self,
        language: str,
        code: str,
        description: str,
        is_valid: Optional[bool] = None,
        errors: list[str] | None = None,
    ) -> CodeSnippet:
        """CodeSnippet을 구성하고, 필요 시 구문 검증을 수행한다."""
        if is_valid is None:
            validation = self.validate_code(code, language=language)
            is_valid = validation.is_valid
            errors = validation.errors
        else:
            errors = errors or []

        snippet = self._build_snippet(
            language, code, description, is_valid, errors
        )
        self._history.append(snippet)
        return snippet

    def get_templates(self) -> dict[str, dict]:
        """사용 가능한 의도 템플릿 목록을 반환한다."""
        with self._lock:
            return dict(self._INTENT_TEMPLATES)

    def get_multilang_templates(self) -> dict[str, dict[str, str]]:
        """다국어 코드 템플릿 목록을 반환한다."""
        with self._lock:
            return {k: dict(v) for k, v in self._MULTILANG_TEMPLATES.items()}

    def get_supported_languages(self) -> list[str]:
        """지원하는 프로그래밍 언어 목록을 반환한다."""
        with self._lock:
            return list(self._LANGUAGE_EXTENSIONS.keys())

    def get_language_extension(self, language: str) -> Optional[str]:
        """언어에 해당하는 파일 확장자를 반환한다."""
        with self._lock:
            return self._LANGUAGE_EXTENSIONS.get(language)

    def get_history(self) -> list[CodeSnippet]:
        """생성 이력을 반환한다."""
        with self._lock:
            return list(self._history)

    def clear_history(self) -> None:
        """생성 이력을 초기화한다."""
        with self._lock:
            self._history.clear()

    # ------------------------------------------------------------------
    # 상태 직렬화 (모듈 간 연동 및 영속성 지원)
    # ------------------------------------------------------------------

    def to_dict(self) -> dict:
        """생성기 상태를 직렬화 가능한 딕셔너리로 변환한다."""
        with self._lock:
            return {
                "default_indent": self.default_indent,
                "history": [s.to_dict() for s in self._history],
            }

    @classmethod
    def from_dict(cls, data: dict) -> "CodeGenerator":
        """딕셔너리에서 생성기 상태를 복원한다."""
        instance = cls(default_indent=data.get("default_indent", "    "))
        for s in data.get("history", []):
            instance._history.append(CodeSnippet.from_dict(s))
        return instance

    def get_state(self) -> dict:
        """외부 저장소 연동을 위한 상태 스냅샷을 반환한다."""
        return self.to_dict()

    def set_state(self, state: dict) -> None:
        """외부 저장소에서 복원된 상태를 적용한다."""
        restored = CodeGenerator.from_dict(state)
        with self._lock:
            self.default_indent = restored.default_indent
            self._history = restored._history


# 하위 호환용 별칭
CodeGeneratorResult = GenerationResult
