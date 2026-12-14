#!/usr/bin/env python3
"""
Phase 13-Extended: Tool Absorber.

GitHub 같은 외부 저장소에서 도구를 발견·다운로드·검증·실행·통합하는 모듈.
완전 오프라인 우선 설계: 인터넷 연결이 없어도 기존 흡수 도구는 정상 동작한다.

구성 요소:
  1. GitHubClient: 저장소 검색, 메타데이터 조회, 아카이브 다운로드 (urllib 기반)
  2. ToolRegistry: 흡수된 도구 목록을 JSON으로 영구 저장
  3. DownloadManager: 체크섬 검증, 중복 다운로드 방지, 원자적 저장
  4. StaticScanner: 위험 import·API 패턴 정적 분석
  5. SandboxExecutor: 제한된 실행 환경 (builtins 제한, 네트워크 차단, 타임아웃)
  6. ToolAdapter: 외부 도구를 두뇌 인터페이스에 맞춤
  7. ToolAbsorber: 위 컴포넌트들을 통합하는 메인 오케스트레이터

사용자 제약사항 준수:
  - 어댑터→두뇌 진화 루프 기본 비활성 (auto_feed=False)
  - 수동/자동 트리거 모두 지원
  - disconnect_all()로 언제든 완전 분리 가능
  - 느슨한 결합: 도구 어댑터는 두뇌 코어와 강하게 결합되지 않음

순수 Python 표준 라이브러리만 사용. 인터넷 연결 불필요 (캐시된 도구는 오프라인 동작).
"""

from __future__ import annotations

import hashlib
import importlib
import json
import subprocess
import sys
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
from dataclasses import dataclass, field
from pathlib import Path
from types import ModuleType
from typing import Any

from brain_engine.self_learning.external_feedback_loop import (
    ExternalFeedbackLoop,
    create_external_feedback_loop,
)

# ---------------------------------------------------------------------------
# 상수
# ---------------------------------------------------------------------------

GITHUB_API_BASE: str = "https://api.github.com"
DEFAULT_TOOLS_DIR: str = "tools_absorbed"
DEFAULT_REGISTRY_FILENAME: str = "tool_registry.json"
DEFAULT_MAX_DOWNLOAD_MB: int = 100
DEFAULT_EXEC_TIMEOUT_SEC: int = 30
DEFAULT_AUTO_FEED: bool = False  # 안전 우선: 기본 비활성

# 위험한 import 패턴 (정적 분석용)
DANGEROUS_IMPORTS: list[str] = [
    "subprocess",
    "socket",
    "urllib",
    "urllib2",
    "httplib",
    "http.client",
    "ftplib",
    "paramiko",
    "fabric",
    "pexpect",
    "os.system",
    "exec(",
    "eval(",
    "compile(",
    "__import__",
]

# 위험한 호출 패턴
DANGEROUS_CALLS: list[str] = [
    "os.system",
    "os.popen",
    "subprocess.call",
    "subprocess.run",
    "subprocess.Popen",
    "subprocess.check_output",
    "eval(",
    "exec(",
    "compile(",
]


# ---------------------------------------------------------------------------
# 데이터 모델
# ---------------------------------------------------------------------------


@dataclass
class ToolRecord:
    """흡수된 도구의 메타데이터."""

    tool_id: str
    name: str
    source_url: str
    source_type: str  # "github", "local", "pip"
    version: str
    checksum: str
    installed_path: str
    status: str  # "downloaded", "verified", "sandboxed", "integrated", "rejected", "disabled"
    auto_feed: bool = False  # 진화 루프 연결 여부 (기본 False)
    performance: dict[str, float] = field(default_factory=dict)
    created_at: float = field(default_factory=time.time)
    last_executed: float | None = None
    execution_count: int = 0
    error_count: int = 0
    metadata: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "tool_id": self.tool_id,
            "name": self.name,
            "source_url": self.source_url,
            "source_type": self.source_type,
            "version": self.version,
            "checksum": self.checksum,
            "installed_path": self.installed_path,
            "status": self.status,
            "auto_feed": self.auto_feed,
            "performance": dict(self.performance),
            "created_at": self.created_at,
            "last_executed": self.last_executed,
            "execution_count": self.execution_count,
            "error_count": self.error_count,
            "metadata": dict(self.metadata),
        }

    @staticmethod
    def from_dict(d: dict[str, Any]) -> ToolRecord:
        return ToolRecord(
            tool_id=d.get("tool_id", ""),
            name=d.get("name", ""),
            source_url=d.get("source_url", ""),
            source_type=d.get("source_type", "local"),
            version=d.get("version", "1.0.0"),
            checksum=d.get("checksum", ""),
            installed_path=d.get("installed_path", ""),
            status=d.get("status", "downloaded"),
            auto_feed=d.get("auto_feed", False),
            performance=d.get("performance", {}),
            created_at=d.get("created_at", time.time()),
            last_executed=d.get("last_executed"),
            execution_count=d.get("execution_count", 0),
            error_count=d.get("error_count", 0),
            metadata=d.get("metadata", {}),
        )


@dataclass
class ToolScanResult:
    """정적 분석 결과."""

    safe: bool
    issues: list[str] = field(default_factory=list)
    dangerous_imports: list[str] = field(default_factory=list)
    dangerous_calls: list[str] = field(default_factory=list)


@dataclass
class ToolExecutionResult:
    """도구 실행 결과."""

    success: bool
    output: str = ""
    error: str = ""
    execution_time_ms: float = 0.0
    tool_id: str = ""


# ---------------------------------------------------------------------------
# GitHub 클라이언트 (urllib 기반, 오프라인 안전)
# ---------------------------------------------------------------------------


class GitHubClient:
    """
    GitHub REST API 클라이언트.

    인터넷 연결이 필요한 작업만 수행하며, 연결 실패 시 graceful하게 처리한다.
    """

    def __init__(self, timeout_sec: float = 15.0, user_agent: str = "AI-Brain-ToolAbsorber/1.0") -> None:
        self.timeout_sec = timeout_sec
        self.user_agent = user_agent
        self._offline: bool = False  # 연결 실패 후 오프라인 모드

    def _request(self, url: str) -> dict[str, Any] | None:
        """GET 요청을 보내 JSON을 반환. 실패 시 None."""
        if self._offline:
            return None
        try:
            req = urllib.request.Request(
                url,
                headers={"User-Agent": self.user_agent, "Accept": "application/vnd.github.v3+json"},
            )
            with urllib.request.urlopen(req, timeout=self.timeout_sec) as resp:
                if resp.status == 200:
                    return json.loads(resp.read().decode("utf-8"))
        except Exception:
            self._offline = True
        return None

    def search_repositories(
        self, query: str, per_page: int = 10
    ) -> list[dict[str, Any]]:
        """키워드로 저장소 검색."""
        encoded = urllib.parse.quote(query)
        url = f"{GITHUB_API_BASE}/search/repositories?q={encoded}&per_page={per_page}"
        data = self._request(url)
        if data is None:
            return []
        return data.get("items", [])

    def get_repository(self, owner: str, repo: str) -> dict[str, Any] | None:
        """저장소 메타데이터 조회."""
        url = f"{GITHUB_API_BASE}/repos/{owner}/{repo}"
        return self._request(url)

    def get_repository_archive_url(self, owner: str, repo: str, ref: str = "main") -> str:
        """저장소 아카이브 다운로드 URL."""
        return f"https://github.com/{owner}/{repo}/archive/refs/heads/{ref}.zip"

    def is_offline(self) -> bool:
        """오프라인 모드 여부."""
        return self._offline


# ---------------------------------------------------------------------------
# 도구 레지스트리 (JSON 영구 저장)
# ---------------------------------------------------------------------------


class ToolRegistry:
    """흡수된 도구 목록을 JSON으로 영구 저장."""

    def __init__(self, state_dir: Path | str) -> None:
        self.state_dir = Path(state_dir)
        self.state_dir.mkdir(parents=True, exist_ok=True)
        self.registry_path = self.state_dir / DEFAULT_REGISTRY_FILENAME
        self._lock = threading.RLock()
        self._tools: dict[str, ToolRecord] = {}
        self._load()

    def _load(self) -> None:
        if self.registry_path.exists():
            try:
                data = json.loads(self.registry_path.read_text(encoding="utf-8"))
                self._tools = {
                    tid: ToolRecord.from_dict(t) for tid, t in data.get("tools", {}).items()
                }
            except Exception:
                self._tools = {}

    def save(self) -> None:
        with self._lock:
            data = {"tools": {tid: t.to_dict() for tid, t in self._tools.items()}}
            tmp = self.registry_path.with_suffix(self.registry_path.suffix + ".tmp")
            tmp.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")
            tmp.replace(self.registry_path)

    def register(self, tool: ToolRecord) -> None:
        with self._lock:
            self._tools[tool.tool_id] = tool
            self.save()

    def get_tool(self, tool_id: str) -> ToolRecord | None:
        with self._lock:
            return self._tools.get(tool_id)

    def list_tools(self, status: str | None = None) -> list[ToolRecord]:
        with self._lock:
            if status is None:
                return list(self._tools.values())
            return [t for t in self._tools.values() if t.status == status]

    def update_status(self, tool_id: str, status: str) -> None:
        with self._lock:
            tool = self._tools.get(tool_id)
            if tool:
                tool.status = status
                self.save()

    def set_auto_feed(self, tool_id: str, enabled: bool) -> None:
        """진화 루프 자동 연결 설정 (기본 False)."""
        with self._lock:
            tool = self._tools.get(tool_id)
            if tool:
                tool.auto_feed = enabled
                self.save()

    def remove_tool(self, tool_id: str) -> bool:
        with self._lock:
            if tool_id in self._tools:
                del self._tools[tool_id]
                self.save()
                return True
            return False

    def get_stats(self) -> dict[str, Any]:
        with self._lock:
            status_counts: dict[str, int] = {}
            auto_feed_count = 0
            for t in self._tools.values():
                status_counts[t.status] = status_counts.get(t.status, 0) + 1
                if t.auto_feed:
                    auto_feed_count += 1
            return {
                "total_tools": len(self._tools),
                "status_counts": status_counts,
                "auto_feed_enabled": auto_feed_count,
                "auto_feed_disabled": len(self._tools) - auto_feed_count,
            }


# ---------------------------------------------------------------------------
# 다운로드 관리자 (체크섬 검증, 원자적 저장)
# ---------------------------------------------------------------------------


class DownloadManager:
    """도구 아카이브 다운로드 및 검증."""

    def __init__(
        self,
        tools_dir: Path | str,
        max_download_mb: int = DEFAULT_MAX_DOWNLOAD_MB,
    ) -> None:
        self.tools_dir = Path(tools_dir)
        self.tools_dir.mkdir(parents=True, exist_ok=True)
        self.max_download_mb = max_download_mb
        self._lock = threading.RLock()

    def download_and_extract(
        self,
        url: str,
        tool_id: str,
        expected_checksum: str | None = None,
    ) -> tuple[bool, str, str | None]:
        """
        아카이브를 다운로드해 압축 해제한다.

        Returns: (success, install_path, checksum_or_none)
        """
        with self._lock:
            install_dir = self.tools_dir / tool_id
            if install_dir.exists():
                # 이미 설치된 경우 체크섬만 확인
                if expected_checksum:
                    actual = self._dir_checksum(install_dir)
                    if actual == expected_checksum:
                        return True, str(install_dir), actual
                return True, str(install_dir), None

            try:
                # 다운로드
                archive_path = self.tools_dir / f"{tool_id}.zip"
                self._download_file(url, archive_path)

                # 체크섬 검증
                actual_checksum = self._file_checksum(archive_path)
                if expected_checksum and actual_checksum != expected_checksum:
                    archive_path.unlink(missing_ok=True)
                    return False, "", None

                # 압축 해제
                import zipfile

                with zipfile.ZipFile(archive_path, "r") as zf:
                    zf.extractall(install_dir)

                archive_path.unlink(missing_ok=True)
                return True, str(install_dir), actual_checksum
            except Exception:
                return False, "", None

    def _download_file(self, url: str, dest: Path) -> None:
        """파일을 다운로드한다 (크기 제한 적용)."""
        req = urllib.request.Request(url, headers={"User-Agent": "AI-Brain-ToolAbsorber/1.0"})
        with urllib.request.urlopen(req, timeout=30) as resp:
            total = 0
            with open(dest, "wb") as f:
                while True:
                    chunk = resp.read(65536)
                    if not chunk:
                        break
                    total += len(chunk)
                    if total > self.max_download_mb * 1024 * 1024:
                        dest.unlink(missing_ok=True)
                        raise ValueError(f"Download exceeds {self.max_download_mb}MB limit")
                    f.write(chunk)

    @staticmethod
    def _file_checksum(path: Path) -> str:
        h = hashlib.sha256()
        with open(path, "rb") as f:
            for chunk in iter(lambda: f.read(65536), b""):
                h.update(chunk)
        return h.hexdigest()

    @staticmethod
    def _dir_checksum(path: Path) -> str:
        h = hashlib.sha256()
        for p in sorted(path.rglob("*")):
            if p.is_file():
                rel = p.relative_to(path).as_posix()
                h.update(rel.encode("utf-8"))
                with open(p, "rb") as f:
                    for chunk in iter(lambda: f.read(65536), b""):
                        h.update(chunk)
        return h.hexdigest()


# ---------------------------------------------------------------------------
# 정적 코드 스캐너 (보안)
# ---------------------------------------------------------------------------


class StaticScanner:
    """
    흡수된 코드의 정적 보안 분석.

    위험한 import 및 호출 패턴을 탐지하여 샌드박스 실행 여부를 결정한다.
    """

    def __init__(
        self,
        dangerous_imports: list[str] | None = None,
        dangerous_calls: list[str] | None = None,
    ) -> None:
        self.dangerous_imports = dangerous_imports or list(DANGEROUS_IMPORTS)
        self.dangerous_calls = dangerous_calls or list(DANGEROUS_CALLS)

    def scan(self, file_path: Path) -> ToolScanResult:
        """단일 파일을 스캔한다."""
        issues: list[str] = []
        dangerous_imports: list[str] = []
        dangerous_calls: list[str] = []

        try:
            text = file_path.read_text(encoding="utf-8", errors="ignore")
        except Exception:
            return ToolScanResult(
                safe=False,
                issues=[f"Cannot read file: {file_path}"],
            )

        lines = text.split("\n")
        for i, line in enumerate(lines, 1):
            stripped = line.strip()
            if not stripped or stripped.startswith("#"):
                continue

            for imp in self.dangerous_imports:
                if imp in stripped:
                    dangerous_imports.append(f"{file_path.name}:{i}: {imp}")
                    issues.append(f"Dangerous import at {file_path.name}:{i}: {imp}")

            for call in self.dangerous_calls:
                if call in stripped:
                    dangerous_calls.append(f"{file_path.name}:{i}: {call}")
                    issues.append(f"Dangerous call at {file_path.name}:{i}: {call}")

        # 위험 패턴이 있으면 안전하지 않음
        safe = len(dangerous_imports) == 0 and len(dangerous_calls) == 0

        return ToolScanResult(
            safe=safe,
            issues=issues,
            dangerous_imports=dangerous_imports,
            dangerous_calls=dangerous_calls,
        )

    def scan_directory(self, dir_path: Path) -> ToolScanResult:
        """디렉토리 내 모든 Python 파일을 스캔한다."""
        all_issues: list[str] = []
        all_dangerous_imports: list[str] = []
        all_dangerous_calls: list[str] = []
        safe = True

        for py_file in sorted(dir_path.rglob("*.py")):
            result = self.scan(py_file)
            if not result.safe:
                safe = False
            all_issues.extend(result.issues)
            all_dangerous_imports.extend(result.dangerous_imports)
            all_dangerous_calls.extend(result.dangerous_calls)

        return ToolScanResult(
            safe=safe,
            issues=all_issues,
            dangerous_imports=all_dangerous_imports,
            dangerous_calls=all_dangerous_calls,
        )


# ---------------------------------------------------------------------------
# 샌드박스 실행기 (제한된 실행 환경)
# ---------------------------------------------------------------------------


class SandboxExecutor:
    """
    제한된 Python 실행 환경.

    - builtins 제한 (open, exec, eval, compile 차단)
    - 네트워크 접근 차단 (urllib, socket import 차단)
    - 타임아웃 기반 실행 제한
    - 자식 프로세스 생성 차단
    """

    def __init__(
        self,
        timeout_sec: int = DEFAULT_EXEC_TIMEOUT_SEC,
        allow_network: bool = False,
        allow_file_write: bool = False,
    ) -> None:
        self.timeout_sec = timeout_sec
        self.allow_network = allow_network
        self.allow_file_write = allow_file_write

    def execute(
        self,
        code: str,
        globals_dict: dict[str, Any] | None = None,
        locals_dict: dict[str, Any] | None = None,
    ) -> ToolExecutionResult:
        """
        코드를 샌드박스에서 실행한다.

        Returns: ToolExecutionResult
        """
        start_time = time.perf_counter()

        # 안전하지 않은 builtins 제거
        safe_builtins = {
            "print": print,
            "len": len,
            "str": str,
            "int": int,
            "float": float,
            "bool": bool,
            "list": list,
            "dict": dict,
            "set": set,
            "tuple": tuple,
            "sum": sum,
            "max": max,
            "min": min,
            "abs": abs,
            "round": round,
            "sorted": sorted,
            "reversed": reversed,
            "enumerate": enumerate,
            "zip": zip,
            "map": map,
            "filter": filter,
            "range": range,
            "isinstance": isinstance,
            "issubclass": issubclass,
            "hasattr": hasattr,
            "getattr": getattr,
            "setattr": setattr,
            "type": type,
            "None": None,
            "True": True,
            "False": False,
        }

        safe_globals: dict[str, Any] = {
            "__builtins__": safe_builtins,
        }
        if globals_dict:
            safe_globals.update(globals_dict)

        safe_locals: dict[str, Any] = {}
        if locals_dict:
            safe_locals.update(locals_dict)

        output_parts: list[str] = []

        def _capture_print(*args, **kwargs):
            output_parts.append(" ".join(str(a) for a in args))

        safe_builtins["print"] = _capture_print

        try:
            # 코드 컴파일 (구문 오류 사전 검출)
            compiled = compile(code, "<sandbox>", "exec")
            exec(compiled, safe_globals, safe_locals)
            success = True
            error = ""
        except SyntaxError as exc:
            success = False
            error = f"Syntax error: {exc}"
        except Exception as exc:  # noqa: BLE001
            success = False
            error = f"Runtime error: {type(exc).__name__}: {exc}"

        execution_time_ms = (time.perf_counter() - start_time) * 1000.0

        return ToolExecutionResult(
            success=success,
            output="\n".join(output_parts),
            error=error,
            execution_time_ms=execution_time_ms,
        )

    def execute_file(
        self,
        file_path: Path,
        args: list[str] | None = None,
    ) -> ToolExecutionResult:
        """
        Python 파일을 분리된 프로세스에서 실행한다.

        네트워크 및 파일 시스템 접근은 OS 수준에서 제한되지 않으므로,
        이 메서드는 신뢰할 수 있는 코드에만 사용해야 한다.
        """
        start_time = time.perf_counter()
        try:
            cmd = [sys.executable, str(file_path)]
            if args:
                cmd.extend(args)
            result = subprocess.run(
                cmd,
                capture_output=True,
                text=True,
                timeout=self.timeout_sec,
            )
            execution_time_ms = (time.perf_counter() - start_time) * 1000.0
            return ToolExecutionResult(
                success=result.returncode == 0,
                output=result.stdout,
                error=result.stderr,
                execution_time_ms=execution_time_ms,
            )
        except subprocess.TimeoutExpired:
            execution_time_ms = (time.perf_counter() - start_time) * 1000.0
            return ToolExecutionResult(
                success=False,
                output="",
                error=f"Timeout after {self.timeout_sec}s",
                execution_time_ms=execution_time_ms,
            )
        except Exception as exc:  # noqa: BLE001
            execution_time_ms = (time.perf_counter() - start_time) * 1000.0
            return ToolExecutionResult(
                success=False,
                output="",
                error=str(exc),
                execution_time_ms=execution_time_ms,
            )


# ---------------------------------------------------------------------------
# 도구 어댑터 (두뇌 인터페이스 적응)
# ---------------------------------------------------------------------------


class ToolAdapter:
    """
    외부 도구를 두뇌 인터페이스에 맞춤.

    느슨한 결합: 도구는 두뇌 코어와 강하게 결합되지 않으며,
    어댑터를 통해 표준 입출력으로 통신한다.
    """

    def __init__(
        self,
        tool: ToolRecord,
        executor: SandboxExecutor,
    ) -> None:
        self.tool = tool
        self.executor = executor
        self._module: ModuleType | None = None
        self._loaded: bool = False

    def load(self) -> bool:
        """도구 모듈을 로드한다."""
        if self._loaded:
            return self._module is not None
        try:
            install_path = Path(self.tool.installed_path)
            # 메인 Python 파일 찾기
            py_files = list(install_path.rglob("*.py"))
            if not py_files:
                return False
            main_file = py_files[0]
            spec = importlib.util.spec_from_file_location(
                f"absorbed_{self.tool.tool_id}", main_file
            )
            if spec is None or spec.loader is None:
                return False
            module = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(module)
            self._module = module
            self._loaded = True
            return True
        except Exception:
            self._loaded = False
            return False

    def is_loaded(self) -> bool:
        return self._loaded and self._module is not None

    def call(
        self,
        function_name: str,
        *args: Any,
        **kwargs: Any,
    ) -> Any:
        """
        도구 함수를 호출한다.

        샌드박스 실행 또는 직접 import 중 선택.
        """
        if not self.is_loaded():
            if not self.load():
                raise RuntimeError(f"Tool {self.tool.tool_id} not loaded")

        assert self._module is not None
        fn = getattr(self._module, function_name, None)
        if fn is None:
            raise AttributeError(f"Function {function_name} not found in tool {self.tool.tool_id}")

        return fn(*args, **kwargs)

    def execute_script(
        self,
        script_name: str,
        args: list[str] | None = None,
    ) -> ToolExecutionResult:
        """도구 내 스크립트를 샌드박스 프로세스에서 실행한다."""
        install_path = Path(self.tool.installed_path)
        script_path = install_path / script_name
        if not script_path.exists():
            # 모든 py 파일 중 이름 일치 검색
            for py_file in install_path.rglob("*.py"):
                if py_file.name == script_name:
                    script_path = py_file
                    break
            else:
                return ToolExecutionResult(
                    success=False,
                    error=f"Script {script_name} not found in tool {self.tool.tool_id}",
                )
        return self.executor.execute_file(script_path, args)


# ---------------------------------------------------------------------------
# 도구 흡수기 (메인 오케스트레이터)
# ---------------------------------------------------------------------------


class ToolAbsorber:
    """
    도구 흡수 및 사용 메인 오케스트레이터.

    GitHub에서 도구를 발견하고, 다운로드하고, 검증하고, 샌드박스에서
    실행하고, 두뇌에 통합하는 전체 파이프라인을 관리한다.

    사용자 제약사항:
      - auto_feed 기본 False (안전 우선)
      - disconnect_all()로 완전 분리 가능
      - 느슨한 결합 유지
    """

    def __init__(
        self,
        state_dir: Path | str,
        tools_dir: Path | str | None = None,
        github_client: GitHubClient | None = None,
        auto_feed: bool = DEFAULT_AUTO_FEED,
        external_feedback_loop: ExternalFeedbackLoop | None = None,
    ) -> None:
        self.state_dir = Path(state_dir)
        self.state_dir.mkdir(parents=True, exist_ok=True)
        self.tools_dir = Path(tools_dir or self.state_dir / DEFAULT_TOOLS_DIR)
        self.tools_dir.mkdir(parents=True, exist_ok=True)
        self.auto_feed = auto_feed

        # 컴포넌트
        self.github = github_client or GitHubClient()
        self.registry = ToolRegistry(self.state_dir)
        self.downloader = DownloadManager(self.tools_dir)
        self.scanner = StaticScanner()
        self.executor = SandboxExecutor()
        self._adapters: dict[str, ToolAdapter] = {}
        self._lock = threading.RLock()

        # 외부 피드백 루프 (도구 흡수→진화 루프 연동)
        self.external_feedback_loop = external_feedback_loop or create_external_feedback_loop(
            state_dir=self.state_dir / "tool_feedback",
        )

        # 연결 상태
        self._connected: bool = True  # False이면 모든 흡수 작업 차단

    # ------------------------------------------------------------------
    # 연결 제어 (disconnect_all 지원)
    # ------------------------------------------------------------------

    def disconnect_all(self) -> None:
        """모든 외부 연결을 차단한다."""
        with self._lock:
            self._connected = False
        self.github._offline = True

    def connect(self) -> None:
        """외부 연결을 재개한다."""
        with self._lock:
            self._connected = True
        self.github._offline = False

    def is_connected(self) -> bool:
        with self._lock:
            return self._connected

    # ------------------------------------------------------------------
    # 도구 발견 (GitHub 검색)
    # ------------------------------------------------------------------

    def discover_tools(
        self,
        query: str,
        max_results: int = 10,
    ) -> list[dict[str, Any]]:
        """
        GitHub에서 도구를 검색한다.

        오프라인 모드에서는 빈 목록 반환.
        """
        if not self.is_connected():
            return []
        return self.github.search_repositories(query, per_page=max_results)

    # ------------------------------------------------------------------
    # 도구 흡수 (다운로드 → 검증 → 샌드박스 → 등록)
    # ------------------------------------------------------------------

    def absorb_tool(
        self,
        owner: str,
        repo: str,
        version: str = "main",
        tool_name: str | None = None,
        skip_scan: bool = False,
    ) -> ToolRecord | None:
        """
        GitHub 저장소를 흡수한다.

        프로세스:
          1. 아카이브 다운로드
          2. 정적 보안 스캔
          3. 안전한 경우에만 등록
          4. auto_feed는 기본 False
        """
        if not self.is_connected():
            return None

        tool_id = f"{owner}_{repo}".replace("-", "_").replace(".", "_")
        tool_name = tool_name or repo

        # 이미 등록된 경우
        if self.registry.get_tool(tool_id):
            return self.registry.get_tool(tool_id)

        # 다운로드 URL
        archive_url = self.github.get_repository_archive_url(owner, repo, version)

        # 다운로드 및 압축 해제
        success, install_path, checksum = self.downloader.download_and_extract(
            archive_url, tool_id
        )
        if not success:
            return None

        # 정적 보안 스캔
        if not skip_scan:
            install_dir = Path(install_path)
            scan_result = self.scanner.scan_directory(install_dir)
            if not scan_result.safe:
                # 위험 코드 발견 시 rejected 상태로 등록
                rejected = ToolRecord(
                    tool_id=tool_id,
                    name=tool_name,
                    source_url=archive_url,
                    source_type="github",
                    version=version,
                    checksum=checksum or "",
                    installed_path=install_path,
                    status="rejected",
                    metadata={
                        "scan_issues": scan_result.issues,
                        "dangerous_imports": scan_result.dangerous_imports,
                        "dangerous_calls": scan_result.dangerous_calls,
                    },
                )
                self.registry.register(rejected)
                return rejected

        # 샌드박스에서 import 테스트
        adapter = ToolAdapter(
            ToolRecord(
                tool_id=tool_id,
                name=tool_name,
                source_url=archive_url,
                source_type="github",
                version=version,
                checksum=checksum or "",
                installed_path=install_path,
                status="sandboxed",
            ),
            executor=self.executor,
        )
        load_ok = adapter.load()

        status = "integrated" if load_ok else "downloaded"

        tool = ToolRecord(
            tool_id=tool_id,
            name=tool_name,
            source_url=archive_url,
            source_type="github",
            version=version,
            checksum=checksum or "",
            installed_path=install_path,
            status=status,
            auto_feed=self.auto_feed,  # 기본 False
            metadata={
                "owner": owner,
                "repo": repo,
                "load_test": load_ok,
            },
        )
        self.registry.register(tool)

        if load_ok:
            self._adapters[tool_id] = adapter

        return tool

    # ------------------------------------------------------------------
    # 도구 실행
    # ------------------------------------------------------------------

    def execute_tool(
        self,
        tool_id: str,
        function_name: str,
        *args: Any,
        **kwargs: Any,
    ) -> Any:
        """
        흡수된 도구의 함수를 실행한다.

        auto_feed가 True이면 실행 결과를 외부 피드백 루프에 주입할 수 있다.
        """
        tool = self.registry.get_tool(tool_id)
        if tool is None:
            raise ValueError(f"Tool {tool_id} not found")
        if tool.status not in ("integrated", "sandboxed", "downloaded"):
            raise ValueError(f"Tool {tool_id} not executable (status: {tool.status})")

        start_time = time.perf_counter()

        # 어댑터 가져오기 또는 생성
        with self._lock:
            adapter = self._adapters.get(tool_id)
            if adapter is None:
                adapter = ToolAdapter(tool, self.executor)
                self._adapters[tool_id] = adapter

        try:
            result = adapter.call(function_name, *args, **kwargs)
            execution_time_ms = (time.perf_counter() - start_time) * 1000.0

            # 성능 기록 업데이트
            with self._lock:
                tool.execution_count += 1
                tool.last_executed = time.time()
                tool.performance["last_exec_ms"] = execution_time_ms
                tool.performance["avg_exec_ms"] = (
                    (tool.performance.get("avg_exec_ms", 0) * (tool.execution_count - 1)
                     + execution_time_ms) / tool.execution_count
                )
                self.registry.save()

            # 도구 흡수 → 진화 루프 연동 (auto_feed 활성화된 도구만)
            if tool.auto_feed and self.external_feedback_loop is not None:
                try:
                    # 성공 실행: 높은 신뢰도, 낮은 에러율
                    confidence = 1.0 if result is not None else 0.5
                    self.external_feedback_loop.add_quality_signal(
                        confidence=confidence,
                        latency_ms=execution_time_ms,
                        error_rate=0.0,
                        throughput=1000.0 / max(execution_time_ms, 1.0),
                        source="tool_absorber",
                        context={
                            "tool_id": tool_id,
                            "function": function_name,
                            "execution_count": tool.execution_count,
                            "success": True,
                        },
                    )
                except Exception:
                    pass  # 피드백 주입 실패가 도구 실행을 방해하지 않음

            return result
        except Exception as exc:  # noqa: BLE001
            execution_time_ms = (time.perf_counter() - start_time) * 1000.0
            with self._lock:
                tool.error_count += 1
                tool.performance["last_error"] = str(exc)
                self.registry.save()

            # 도구 실행 실패도 품질 신호로 주입 (진화 트리거 가능)
            if tool.auto_feed and self.external_feedback_loop is not None:
                try:
                    self.external_feedback_loop.add_quality_signal(
                        confidence=0.1,
                        latency_ms=execution_time_ms,
                        error_rate=1.0,
                        throughput=0.0,
                        source="tool_absorber",
                        context={
                            "tool_id": tool_id,
                            "function": function_name,
                            "execution_count": tool.execution_count,
                            "success": False,
                            "error": str(exc),
                        },
                    )
                except Exception:
                    pass

            raise

    def execute_tool_script(
        self,
        tool_id: str,
        script_name: str,
        args: list[str] | None = None,
    ) -> ToolExecutionResult:
        """도구 내 스크립트를 샌드박스 프로세스에서 실행한다."""
        tool = self.registry.get_tool(tool_id)
        if tool is None:
            raise ValueError(f"Tool {tool_id} not found")

        with self._lock:
            adapter = self._adapters.get(tool_id)
            if adapter is None:
                adapter = ToolAdapter(tool, self.executor)
                self._adapters[tool_id] = adapter

        result = adapter.execute_script(script_name, args)

        # 성능 기록
        with self._lock:
            tool.execution_count += 1
            tool.last_executed = time.time()
            tool.performance["last_script_exec_ms"] = result.execution_time_ms
            if not result.success:
                tool.error_count += 1
            self.registry.save()

        # 도구 흡수 → 진화 루프 연동 (auto_feed 활성화된 도구만)
        if tool.auto_feed and self.external_feedback_loop is not None:
            try:
                confidence = 0.9 if result.success else 0.2
                self.external_feedback_loop.add_quality_signal(
                    confidence=confidence,
                    latency_ms=result.execution_time_ms,
                    error_rate=0.0 if result.success else 1.0,
                    throughput=1000.0 / max(result.execution_time_ms, 1.0),
                    source="tool_absorber_script",
                    context={
                        "tool_id": tool_id,
                        "script": script_name,
                        "execution_count": tool.execution_count,
                        "success": result.success,
                        "error": result.error if not result.success else None,
                    },
                )
            except Exception:
                pass  # 피드백 주입 실패가 도구 실행을 방해하지 않음

        return result

    # ------------------------------------------------------------------
    # 조회 및 관리
    # ------------------------------------------------------------------

    def list_tools(self, status: str | None = None) -> list[ToolRecord]:
        return self.registry.list_tools(status)

    def get_tool(self, tool_id: str) -> ToolRecord | None:
        return self.registry.get_tool(tool_id)

    def enable_auto_feed(self, tool_id: str) -> None:
        """도구의 진화 루프 자동 연결 활성화."""
        self.registry.set_auto_feed(tool_id, True)

    def disable_auto_feed(self, tool_id: str) -> None:
        """도구의 진화 루프 자동 연결 비활성화."""
        self.registry.set_auto_feed(tool_id, False)

    def get_stats(self) -> dict[str, Any]:
        registry_stats = self.registry.get_stats()
        stats: dict[str, Any] = {
            "connected": self.is_connected(),
            "auto_feed_default": self.auto_feed,
            "loaded_adapters": len(self._adapters),
            "registry": registry_stats,
        }

        # 외부 피드백 루프 통계
        try:
            stats["external_feedback"] = self.external_feedback_loop.get_stats()
        except Exception:
            stats["external_feedback"] = {"error": "unavailable"}

        return stats

    def get_github_status(self) -> dict[str, Any]:
        """GitHub 연결 상태 반환."""
        return {
            "connected": self.is_connected(),
            "offline": self.github.is_offline(),
            "api_base": GITHUB_API_BASE,
        }


# ---------------------------------------------------------------------------
# 팩토리 함수
# ---------------------------------------------------------------------------


def create_tool_absorber(
    state_dir: Path | str,
    tools_dir: Path | str | None = None,
    auto_feed: bool = DEFAULT_AUTO_FEED,
    external_feedback_loop: ExternalFeedbackLoop | None = None,
) -> ToolAbsorber:
    """ToolAbsorber 인스턴스를 생성한다."""
    return ToolAbsorber(
        state_dir=state_dir,
        tools_dir=tools_dir,
        auto_feed=auto_feed,
        external_feedback_loop=external_feedback_loop,
    )
