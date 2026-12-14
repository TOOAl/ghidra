#!/usr/bin/env python3
"""
Phase 12-1: Ghidra 설치 감지기 (Ghidra Detector).

시스템에 설치된 실제 Ghidra(NSA 리버스 엔지니어링 도구)를 감지하고,
헤드리스 분석 실행 경로(headless analyzer)를 제공한다.

오프라인 우선: 네트워크 연결 없이 로컬 파일 시스템만으로 Ghidra 위치를 탐지한다.
순수 Python 표준 라이브러리만 사용 (subprocess, pathlib, platform, shutil).
"""

from __future__ import annotations

import os
import platform
import shutil
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Any

# ---------------------------------------------------------------------------
# 데이터 모델
# ---------------------------------------------------------------------------


@dataclass
class GhidraInstallation:
    """감지된 Ghidra 설치 정보."""

    version: str
    install_dir: Path
    headless_script: Path | None  # analyzeHeadless(.bat/.sh) 경로
    support_dir: Path | None      # Ghid라 지원 디렉토리 (프로세서 모듈 등)
    is_usable: bool               # 헤드리스 스크립트가 존재하고 실행 가능한지
    platform: str                 # "windows", "macos", "linux"

    def to_dict(self) -> dict[str, Any]:
        return {
            "version": self.version,
            "install_dir": str(self.install_dir),
            "headless_script": (
                str(self.headless_script) if self.headless_script else None
            ),
            "support_dir": str(self.support_dir) if self.support_dir else None,
            "is_usable": self.is_usable,
            "platform": self.platform,
        }


# ---------------------------------------------------------------------------
# Ghidra 설치 감지기
# ---------------------------------------------------------------------------


class GhidraDetector:
    """시스템에 설치된 Ghidra를 감지한다."""

    # 플랫폼별 Ghidra 설치 후보 경로
    _WINDOWS_CANDIDATES: list[str] = [
        "C:\\Program Files\\National Security Agency\\Ghidra",
        "C:\\Program Files (x86)\\National Security Agency\\Ghidra",
        "%PROGRAMFILES%\\National Security Agency\\Ghidra",
        "%PROGRAMFILES(X86)%\\National Security Agency\\Ghidra",
    ]

    _MACOS_CANDIDATES: list[str] = [
        "/Applications/Ghidra.app/Contents/Resources/Ghidra",
        "/Applications/Ghidra",
        os.path.expanduser("~/Applications/Ghidra"),
    ]

    _LINUX_CANDIDATES: list[str] = [
        "/opt/ghidra",
        "/usr/local/ghidra",
        "/usr/share/ghidra",
        os.path.expanduser("~/ghidra"),
        os.path.expanduser("~/tools/ghidra"),
    ]

    # GHIDRA_INSTALL_DIR 환경 변수 우선
    _ENV_VAR = "GHIDRA_INSTALL_DIR"

    def __init__(self, install_dir: Path | str | None = None) -> None:
        self.system = platform.system().lower()
        self.install_dir = Path(install_dir).expanduser() if install_dir else None
        self._cached: GhidraInstallation | None = None

    # ------------------------------------------------------------------
    # 공개 API
    # ------------------------------------------------------------------

    def detect(self) -> GhidraInstallation | None:
        """설치된 Ghidra를 감지한다. 결과는 캐시된다."""
        if self._cached is not None:
            return self._cached

        # 1. Canonical install variable, historical alias, then explicit constructor.
        # Ghidra and PyGhidra both use GHIDRA_INSTALL_DIR; GHIDRA_HOME remains
        # accepted for older callers.
        candidates: list[Path] = []
        for variable in (self._ENV_VAR, "GHIDRA_HOME"):
            value = os.environ.get(variable, "").strip()
            if value:
                candidates.append(Path(os.path.expandvars(value)).expanduser())
        if self.install_dir is not None:
            candidates.insert(0, self.install_dir)

        # 2. The portable fetchers stage the same layout at
        # <toolchain>/ghidra_dist/ghidra_*/support.  Search the app-local path
        # first so discovery survives relocation without a host-specific env var.
        from brain_engine.portable_paths import application_root

        brain_root = application_root(__file__)
        configured_toolchain = os.environ.get("BRAIN_TOOLCHAIN_DIR", "").strip()
        machine = platform.machine().lower()
        machine = {"amd64": "x86_64", "arm64": "arm64", "aarch64": "arm64"}.get(
            machine, machine
        )
        platform_tag = {
            "windows": f"windows-{machine}",
            "darwin": f"macos-{machine}",
            "linux": f"linux-{machine}",
        }.get(self.system, "")
        toolchain_roots = []
        if configured_toolchain:
            toolchain_roots.append(
                Path(os.path.expandvars(configured_toolchain)).expanduser()
            )
        if platform_tag:
            toolchain_roots.append(brain_root / "runtime" / "ghidra" / platform_tag)
        toolchain_roots.append(brain_root / ".toolchain")
        candidates.extend(root / "ghidra_dist" for root in toolchain_roots)
        candidates.append(Path(tempfile.gettempdir()) / "ghidra_dist")

        # 3. Platform-standard installs remain supported.
        platform_candidates = (
            self._WINDOWS_CANDIDATES if self.system == "windows"
            else self._MACOS_CANDIDATES if self.system == "darwin"
            else self._LINUX_CANDIDATES
        )
        candidates.extend(
            Path(os.path.expandvars(candidate)).expanduser()
            for candidate in platform_candidates
        )

        seen: set[str] = set()
        for candidate in candidates:
            key = os.path.normcase(str(candidate))
            if key in seen:
                continue
            seen.add(key)
            inst = self._try_install_dir(candidate)
            if inst and inst.is_usable:
                self._cached = inst
                return inst

        # 3. PATH에서 ghidra 실행 파일 탐색 (간접 확인)
        ghidra_cmd = shutil.which("ghidra") or shutil.which("analyzeHeadless")
        if ghidra_cmd:
            cmd_path = Path(ghidra_cmd)
            # analyzeHeadless가 있는 디렉토리의 부모를 install_dir 후보로 잡음
            parent = cmd_path.parent
            # 예: .../ghidra_X.X/PUBLIC/support/analyzeHeadless -> .../ghidra_X.X
            install_candidate = (
                parent.parent.parent if len(parent.parents) >= 3 else parent
            )
            inst = self._try_install_dir(install_candidate)
            if inst and inst.is_usable:
                self._cached = inst
                return inst

        self._cached = None
        return None

    def is_available(self) -> bool:
        """사용 가능한 Ghidra가 설치되어 있는지 반환한다."""
        return self.detect() is not None

    def get_version(self) -> str | None:
        """Ghidra 버전을 반환한다 (감지 실패 시 None)."""
        inst = self.detect()
        return inst.version if inst else None

    # ------------------------------------------------------------------
    # 내부: 설치 디렉토리 검증
    # ------------------------------------------------------------------

    def _try_install_dir(self, install_dir: Path) -> GhidraInstallation | None:
        """주어진 경로 또는 배달 루트가 유효한 Ghidra 설치인지 검증한다."""
        try:
            path = install_dir.expanduser()
            if not path.exists():
                return None
            headless = self._find_headless_script(path)
            if headless is None:
                return None
            install_root = headless.parent.parent
            return GhidraInstallation(
                version=self._extract_version(install_root.name) or "unknown",
                install_dir=install_root,
                headless_script=headless,
                support_dir=headless.parent,
                is_usable=True,
                platform=self.system,
            )
        except OSError:
            return None

    def _find_headless_script(self, install_dir: Path) -> Path | None:
        """Find analyzeHeadless below an install, support, or unpack root."""
        native_names = (
            ("analyzeHeadless.bat", "analyzeHeadless.cmd", "analyzeHeadless")
            if self.system == "windows"
            else ("analyzeHeadless", "analyzeHeadless.sh")
        )
        accepted_names = {name.lower() for name in native_names}

        def runnable(candidate: Path) -> bool:
            return candidate.is_file() and (
                self.system == "windows" or os.access(candidate, os.X_OK)
            )

        if install_dir.is_file():
            if install_dir.name.lower() in accepted_names and runnable(install_dir):
                return install_dir
            return None

        if install_dir.name.lower() == "support":
            roots = [install_dir.parent]
        else:
            roots = [install_dir]
        if install_dir.name.lower() != "support":
            try:
                roots.extend(
                    child for child in sorted(install_dir.iterdir())
                    if child.is_dir() and child.name.lower().startswith("ghidra")
                )
            except OSError:
                pass

        for root in roots:
            for name in native_names:
                for candidate in (
                    root / "support" / name,
                    root / "PUBLIC" / "support" / name,
                ):
                    try:
                        if runnable(candidate):
                            return candidate
                    except OSError:
                        continue
        return None

    @staticmethod
    def _extract_version(dir_name: str) -> str | None:
        """디렉토리 이름에서 Ghidra 버전을 추출한다 (예: ghidra_10.3 -> 10.3)."""
        import re

        m = re.search(r"ghidra[_\s-]?(\d+(?:\.\d+)*)", dir_name, re.IGNORECASE)
        if m:
            return m.group(1)
        return None


# ---------------------------------------------------------------------------
# 편의 함수
# ---------------------------------------------------------------------------


def detect_ghidra() -> GhidraInstallation | None:
    """시스템에 설치된 Ghidra를 감지한다."""
    return GhidraDetector().detect()


def is_ghidra_available() -> bool:
    """사용 가능한 Ghidra가 설치되어 있는지 반환한다."""
    return GhidraDetector().is_available()


__all__ = [
    "GhidraDetector",
    "GhidraInstallation",
    "detect_ghidra",
    "is_ghidra_available",
]
