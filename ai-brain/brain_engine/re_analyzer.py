"""⚙️ Stage L — the reverse-engineering channel: real machine truth, two backends.

WHY THIS MODULE EXISTS
    The brain's machine memories must come from a disassembler, never from
    imagination.  Two backends produce the SAME note shape:

      objdump         always available (binutils), used right now
      analyzeHeadless the real Ghidra, used the moment a distribution exists
                      (see ai-brain/tools/fetch_ghidra_dist.sh; the sandbox
                      cannot download release assets, only committed content)

    Switching backends changes nothing downstream: notes carry `kind: code`,
    so CorpusChannels trains them in their OWN vocabulary budget — measured,
    sharing one budget with prose evicts 175 discriminative prose words and
    blinds the blind-spot detector.

WHY COSINE IS NOT USED INSIDE THIS CHANNEL
    Measured against the call graph objdump prints (/tmp/l_probe/code_thr2.py,
    1912 real functions, 18252 real call edges): call-connected pairs cos
    median 0.796 vs UNRELATED pairs 0.591 — overlapping distributions, every
    threshold admits 70-99% intruders.  Machine code is mostly the same
    mnemonics, so similarity there is theater.  The GRAPH is exact truth, and
    `CorpusChannels.code_orphans` states gaps structurally.
"""

from __future__ import annotations

import hashlib
import json
import os
import platform
import re
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple

CODE_CATEGORY = "역공학·분석결과"

# Windows 인지 — venv 인터프리터(Scripts\python.exe vs bin/python), JDK bin PATH
# 구분자(; vs :), Ghidra decompiler os 폴더·실행파일, analyzeHeadless.bat 가
# 플랫폼마다 달라요.  기본(False)은 Linux/macOS = 현재 라이브 숙주 행동 그대로.
_IS_WIN = os.name == "nt"


def norm_symbol(s: str) -> str:
    """`PySys_Audit@@Base` / `printf@plt` / `foo+0x10` -> the plain name."""
    return re.sub(r"[@+].*$", "", str(s)).strip()


# ── backend discovery ────────────────────────────────────────────────────────
def ghidra_headless(install_dir: Optional[Path | str] = None) -> Optional[Path]:
    """Find a delivered or system Ghidra install, including the portable cache.

    The fetch script stages Linux/macOS installs at ``<ai-brain>/.toolchain``
    by default.  Do not depend on the fetch process's temporary ``TMPDIR`` or
    on a shell-only environment variable: both disappear after migration.
    """
    from brain_engine.ghidra_learning.ghidra_detector import GhidraDetector

    installation = GhidraDetector(install_dir=install_dir).detect()
    if installation and installation.is_usable and installation.headless_script:
        return installation.headless_script
    return None


def _native_decompiler(headless: Path) -> Optional[Path]:
    """Locate the decompiler for the exact current OS/CPU (never cross-fallback)."""
    system = platform.system()
    machine = platform.machine().lower()
    is_arm64 = machine in {"arm64", "aarch64"}
    is_x86_64 = machine in {"amd64", "x86_64"}
    if system == "Windows" and is_x86_64:
        platform_dir, binary = "win_x86_64", "decompile.exe"
    elif system == "Darwin" and is_arm64:
        platform_dir, binary = "mac_arm_64", "decompile"
    elif system == "Darwin" and is_x86_64:
        platform_dir, binary = "mac_x86_64", "decompile"
    elif system == "Linux" and is_arm64:
        platform_dir, binary = "linux_arm_64", "decompile"
    elif system == "Linux" and is_x86_64:
        platform_dir, binary = "linux_x86_64", "decompile"
    else:
        return None
    candidate = (
        headless.parent.parent
        / "Ghidra"
        / "Features"
        / "Decompiler"
        / "os"
        / platform_dir
        / binary
    )
    if not candidate.is_file():
        return None
    if system != "Windows" and not os.access(candidate, os.X_OK):
        return None
    return candidate


def _java_env() -> Dict[str, str]:
    """JAVA_HOME for PyGhidra — asked from the interpreter that has it.

    Ghidra 12 speaks Python only through PyGhidra, which needs a real JDK
    home.  The server process runs on system python (no jdk4py module), so
    when the import fails we ask the PyGhidra interpreter itself where its
    bundled JDK lives.
    """
    env = dict(os.environ)
    jh = ""
    try:
        import jdk4py  # type: ignore

        jh = str(jdk4py.JAVA_HOME)
    except Exception:
        py = ghidra_python()
        if py:
            try:
                probe = subprocess.run(
                    [str(py), "-c", "import jdk4py;print(jdk4py.JAVA_HOME)"],
                    capture_output=True,
                    text=True,
                    timeout=60,
                    check=False,
                )
                jh = probe.stdout.strip()
            except Exception:
                jh = ""
    if jh:
        env["JAVA_HOME"] = jh
        env["PATH"] = os.path.join(jh, "bin") + os.pathsep + env.get("PATH", "")
    return env


def _wheel_compatible_on_host(filename: str) -> bool:
    """Small stdlib-only wheel-tag check for the native vendor wheels."""
    if not filename.lower().endswith(".whl"):
        return False
    parts = filename[:-4].rsplit("-", 3)
    if len(parts) != 4:
        return False
    _, python_tags, abi_tags, platform_tags = parts
    implementation = platform.python_implementation()
    major, minor = sys.version_info[:2]
    interpreter = f"cp{major}{minor}" if implementation == "CPython" else f"py{major}"
    supported_python = {interpreter, "py3"}
    supported_abi = {interpreter, "abi3", "none"}
    if not supported_python.intersection(python_tags.split(".")):
        return False
    if not supported_abi.intersection(abi_tags.split(".")):
        return False

    system = platform.system()
    machine = platform.machine().lower()
    machine = {"amd64": "x86_64", "arm64": "aarch64"}.get(machine, machine)
    for tag in platform_tags.split("."):
        if tag == "any":
            return True
        if system == "Windows" and machine == "x86_64" and tag == "win_amd64":
            return True
        if system == "Linux" and machine == "x86_64":
            if tag == "linux_x86_64":
                return True
            match = re.fullmatch(r"manylinux_(\d+)_(\d+)_x86_64", tag)
            if match:
                libc, version = platform.libc_ver()
                if libc == "glibc":
                    have = tuple(int(part) for part in version.split(".")[:2])
                    need = (int(match.group(1)), int(match.group(2)))
                    if have >= need:
                        return True
            legacy_manylinux = {
                "manylinux2014_x86_64": (2, 17),
                "manylinux2010_x86_64": (2, 12),
                "manylinux1_x86_64": (2, 5),
            }
            if tag in legacy_manylinux:
                libc, version = platform.libc_ver()
                have = (
                    tuple(int(part) for part in version.split(".")[:2])
                    if version
                    else ()
                )
                if libc == "glibc" and have >= legacy_manylinux[tag]:
                    return True
        if system == "Darwin" and machine in {"x86_64", "aarch64"}:
            match = re.fullmatch(r"macosx_(\d+)_(\d+)_(x86_64|arm64|universal2)", tag)
            if match:
                arch = match.group(3)
                host_arch = "arm64" if machine == "aarch64" else machine
                current = tuple(
                    int(part)
                    for part in platform.mac_ver()[0].split(".")[:2]
                    if part.isdigit()
                )
                required = (int(match.group(1)), int(match.group(2)))
                if (arch == "universal2" or arch == host_arch) and current >= required:
                    return True
    return False


_BUNDLED_WORKER_HOST_OVERRIDES = (
    "JAVA_HOME",
    "JDK_HOME",
    "JRE_HOME",
    "JDK_JAVA_OPTIONS",
    "JAVA_TOOL_OPTIONS",
    "_JAVA_OPTIONS",
    "JAVA_OPTS",
    "JAVA_OPTIONS",
    "CLASSPATH",
    "GHIDRA_HOME",
    "GHIDRA_INSTALL_DIR",
    "GHIDRA_JAVA_HOME",
    "GHIDRA_PYTHON",
    "GHIDRA_WORKER",
    "PYTHONHOME",
    "PYTHONPATH",
    "PYTHONEXECUTABLE",
    "PYTHONUSERBASE",
    "PYTHONSTARTUP",
    "VIRTUAL_ENV",
    "CONDA_PREFIX",
)


def _bundled_worker_environment() -> Dict[str, str]:
    """Avoid host Python/Java settings overriding the frozen drive-local worker."""
    env = dict(os.environ)
    for key in _BUNDLED_WORKER_HOST_OVERRIDES:
        env.pop(key, None)
    return env


def health() -> Dict[str, Any]:
    """정직한 자가 점검 — Ghidra 사슬의 각 고리를 지금 실제로 검증해요.

    조용한 가정 금지: 각 부품이 ✓/✗ 와 이유를 보고해서, 두뇌가 지금
    실제로 가진 능력만을 주장하게 해요.  경로 존재 여부(available_backends)
    와 달리 여기서는 subprocess 로 진짜 임포트·glibc 호환까지 봐요.
    """
    out: Dict[str, Any] = {}
    tools_dir = Path(__file__).resolve().parent.parent / "tools"
    _boot = "fetch_ghidra_dist.ps1" if _IS_WIN else "fetch_ghidra_dist.sh"
    headless = ghidra_headless()
    out["dist"] = {
        "ok": bool(headless),
        "detail": (
            str(headless) if headless else f"dist 없음 — tools/{_boot} 실행 필요"
        ),
    }
    if headless:
        decomp = _native_decompiler(headless)
        if decomp is None:
            out["decompiler"] = {
                "ok": False,
                "detail": "현재 OS/아키텍처용 decompile 바이너리가 dist 에 없음",
            }
        elif _IS_WIN or platform.system() == "Darwin":
            # ldd is Linux-only; macOS uses dyld and Windows ships a native exe.
            out["decompiler"] = {
                "ok": True,
                "detail": (
                    f"네이티브 decompiler 파일 존재: 동적 로더 실기동은 별도. {decomp}"
                ),
            }
        else:
            try:
                ldd = subprocess.run(
                    ["ldd", str(decomp)],
                    capture_output=True,
                    text=True,
                    timeout=30,
                    check=False,
                )
                missing = [
                    line.strip()
                    for line in ldd.stdout.splitlines()
                    if "not found" in line
                ]
                out["decompiler"] = {
                    "ok": ldd.returncode == 0 and not missing,
                    "detail": (
                        "native decompiler resolves on this Linux host"
                        if ldd.returncode == 0 and not missing
                        else (
                            "dynamic dependency check failed: "
                            f"{(missing or [ldd.stderr.strip()])[:1]}"
                        )
                    ),
                }
            except Exception as exc:  # ldd itself missing etc.
                out["decompiler"] = {
                    "ok": False,
                    "detail": f"점검 불가: {type(exc).__name__}",
                }
    else:
        out["decompiler"] = {"ok": False, "detail": "dist 없음"}
    worker = ghidra_worker()
    py = ghidra_python()
    if worker:
        try:
            probe = subprocess.run(
                [str(worker), "--health"],
                capture_output=True,
                text=True,
                timeout=180,
                check=False,
                env=_bundled_worker_environment(),
            )
            receipt = json.loads(probe.stdout) if probe.stdout.strip() else {}
            ok = probe.returncode == 0 and receipt.get("ok") is True
            worker_error = (probe.stderr or probe.stdout).strip()[-200:]
            detail = (
                f"bundled PyGhidra worker · JRE {receipt.get('java_home', '')[:100]}"
                if ok
                else f"worker probe failed: {worker_error}"
            )
        except Exception as exc:
            ok = False
            detail = f"worker probe exception: {type(exc).__name__}"
        out["pyghidra_python"] = {
            "ok": ok,
            "detail": detail,
        }
        out["jvm_and_bridge"] = {"ok": ok, "detail": detail}
    elif py:
        out["pyghidra_python"] = {"ok": True, "detail": str(py)}
        try:
            probe = subprocess.run(
                [str(py), "-c", "import jdk4py, pyghidra; print(jdk4py.JAVA_HOME)"],
                capture_output=True,
                text=True,
                timeout=180,
                check=False,
            )
            ok = probe.returncode == 0 and bool(probe.stdout.strip())
            detail = (
                f"JVM(JRE) = {probe.stdout.strip()[:100]} · pyghidra 임포트 성공"
                if ok
                else f"프로브 실패: {(probe.stderr or '').strip()[-200:]}"
            )
            out["jvm_and_bridge"] = {"ok": ok, "detail": detail}
        except Exception as exc:
            out["jvm_and_bridge"] = {
                "ok": False,
                "detail": f"프로브 예외: {type(exc).__name__}",
            }
    else:
        out["pyghidra_python"] = {
            "ok": False,
            "detail": "PyGhidra worker/interpreter 없음",
        }
        out["jvm_and_bridge"] = {"ok": False, "detail": "worker/interpreter 없음"}
    vendor = Path(__file__).resolve().parent.parent / "vendor"
    wheels = sorted(q.name for q in vendor.glob("*.whl")) if vendor.exists() else []
    required_wheels = ("jdk4py", "pyghidra", "jpype1", "packaging", "typing-extensions")
    normalized_wheels: Dict[str, List[str]] = {}
    for wheel in wheels:
        name = wheel.lower().split("-", 1)[0].replace("_", "-")
        normalized_wheels.setdefault(name, []).append(wheel)
    missing_wheels = (
        []
        if worker
        else [
            package
            for package in required_wheels
            if not any(
                _wheel_compatible_on_host(filename)
                for filename in normalized_wheels.get(package, [])
            )
        ]
    )
    host = (
        f"{platform.system()}/{platform.machine()} · "
        f"{platform.python_implementation()} "
        f"{sys.version_info.major}.{sys.version_info.minor}"
    )
    out["vendor_wheels"] = {
        "ok": worker is not None or not missing_wheels,
        "detail": (
            "대상 OS용 worker 안에 PyGhidra/JPype/JRE 포함"
            if worker
            else (
                f"{len(wheels)}개 저장소 휠 중 필수 패키지가 "
                f"현재 호스트 태그와 호환: {host}"
                if not missing_wheels
                else (
                    f"현재 호스트용 vendor 휠 누락: {missing_wheels}; "
                    "온라인 PyPI 폴백 필요"
                )
            )
        ),
    }
    if worker:
        out["tools"] = {
            "ok": True,
            "detail": "독립 worker 사용; 개발·재배달 도구는 대상 런타임에 불필요",
        }
    else:
        tools = ["ghidra_facts_pyghidra.py", "verify_ghidra_facts.py", _boot]
        miss = [t for t in tools if not (tools_dir / t).exists()]
        out["tools"] = {
            "ok": not miss,
            "detail": (
                "팩트 추출·검증·배달 스크립트 모두 존재"
                if not miss
                else f"빠진 도구: {miss}"
            ),
        }
    out["all_ok"] = all(v.get("ok") for k, v in out.items() if isinstance(v, dict))
    return out


def available_backends() -> List[str]:
    out = ["objdump"]
    if ghidra_headless() and ghidra_runtime_available():
        out.append("analyzeHeadless")
    return out


# ── objdump backend (real bytes in, real instructions out) ───────────────────
def parse_objdump(binary: Path, cap: int = 400) -> List[Dict[str, Any]]:
    proc = subprocess.run(
        ["objdump", "-d", "--no-show-raw-insn", str(binary)],
        capture_output=True,
        text=True,
        timeout=600,
    )
    funcs: List[Dict[str, Any]] = []
    cur: List[str] = []
    name = addr = ""
    for ln in proc.stdout.splitlines():
        m = re.match(r"^([0-9a-f]+) <(.+)>:$", ln.strip())
        if m:
            if name and len(cur) >= 3:
                funcs.append({"name": norm_symbol(name), "addr": addr, "insns": cur})
            if len(funcs) >= cap:
                break
            name, addr, cur = norm_symbol(m.group(2)), m.group(1), []
        elif name and re.match(r"^\s+[0-9a-f]+:\t", ln):
            cur.append(ln.strip())
    if name and len(cur) >= 3 and len(funcs) < cap:
        funcs.append({"name": norm_symbol(name), "addr": addr, "insns": cur})
    return funcs


def _calls_of(insns: Sequence[str], known: Set[str]) -> List[str]:
    out: List[str] = []
    for ln in insns:
        m = re.search(r"\bcall\w*\s+(?:[0-9a-f]+|0x[0-9a-f]+)\s+<([^>]+)>", ln)
        if m:
            t = norm_symbol(m.group(1))
            if t and t not in out:
                out.append(t)
    return out


def analyze(
    binary: Path,
    backend: str = "auto",
    cap: int = 400,
    project_dir: Optional[Path] = None,
    ghidra_install_dir: Optional[Path | str] = None,
) -> Dict[str, Any]:
    """Run one backend over one real binary and return uniform facts."""
    binary = Path(binary)
    if not binary.is_file():
        raise FileNotFoundError(f"일반 파일인 바이너리가 없어요: {binary}")
    if type(cap) is not int or not 1 <= cap <= 5000:
        raise ValueError("function cap must be between 1 and 5000")
    if backend == "auto":
        # 정직한 라우팅: Ghidra 는 형식(ELF/PE)이 있어야 읽어요.  헤더 없는
        # raw 바이트는 Ghidra 가 짐작할 수 없으니(거짓 언어를 발명하지 않아요)
        # objdump 채널로 보내고, 노트 tags 에 백엔드가 사실대로 기록돼요.
        with binary.open("rb") as fh:
            magic = fh.read(4)
        formatted = magic.startswith(b"\x7fELF") or magic.startswith(b"MZ")
        backend = (
            "analyzeHeadless"
            if formatted
            and ghidra_headless(ghidra_install_dir)
            and ghidra_runtime_available()
            else "objdump"
        )

    if backend == "analyzeHeadless":
        return _analyze_ghidra(binary, cap, project_dir, ghidra_install_dir)
    if backend != "objdump":
        raise ValueError(f"unsupported analysis backend: {backend}")

    funcs = parse_objdump(binary, cap=cap)
    known = {f["name"] for f in funcs}
    for f in funcs:
        f["calls"] = _calls_of(f["insns"], known)
        targets = re.findall(r"<([^>]+)>", "\n".join(f["insns"]))
        f["refs"] = sorted({norm_symbol(target) for target in targets})
        f["mnemonics"] = sorted({i.split("\t")[-1].split()[0] for i in f["insns"]})
    return {"backend": "objdump", "binary": binary.name, "functions": funcs}


def _host_platform_tag() -> str:
    """Return the stable directory name used by bundled native runtimes."""
    system = platform.system().lower()
    machine = platform.machine().lower()
    machine = {
        "amd64": "x86_64",
        "x64": "x86_64",
        "aarch64": "arm64",
        "arm64": "arm64",
    }.get(machine, machine)
    prefix = {"windows": "windows", "darwin": "macos", "linux": "linux"}.get(system)
    return f"{prefix}-{machine}" if prefix else ""


def _toolchain_roots() -> List[Path]:
    from brain_engine.portable_paths import application_root

    brain_root = application_root(__file__)
    configured = os.environ.get("BRAIN_TOOLCHAIN_DIR", "").strip()
    roots = [Path(os.path.expandvars(configured)).expanduser()] if configured else []
    platform_tag = _host_platform_tag()
    if platform_tag:
        roots.append(brain_root / "runtime" / "ghidra" / platform_tag)
    roots.extend([brain_root / ".toolchain", Path(tempfile.gettempdir())])
    unique: List[Path] = []
    seen = set()
    for root in roots:
        key = os.path.normcase(str(root))
        if key not in seen:
            seen.add(key)
            unique.append(root)
    return unique


def ghidra_python() -> Optional[Path]:
    """Return the portable PyGhidra venv interpreter for this host.

    Linux/macOS fetchers use ``BRAIN_TOOLCHAIN_DIR/jdkenv``; Windows may use
    the same drive-local cache or its historical ``%TEMP%/jdkenv`` location.
    Explicit ``GHIDRA_PYTHON`` continues to override auto-discovery.
    """
    configured = os.environ.get("GHIDRA_PYTHON", "").strip()
    candidates = (
        [Path(os.path.expandvars(configured)).expanduser()] if configured else []
    )
    relative = Path("Scripts/python.exe") if _IS_WIN else Path("bin/python")
    candidates.extend(root / "jdkenv" / relative for root in _toolchain_roots())
    for candidate in candidates:
        try:
            if candidate.is_file() and (_IS_WIN or os.access(candidate, os.X_OK)):
                return candidate
        except OSError:
            continue
    return None


def ghidra_worker() -> Optional[Path]:
    """Return the self-contained PyGhidra worker for a frozen drive package."""
    configured = os.environ.get("GHIDRA_WORKER", "").strip()
    executable = "ghidra_facts_pyghidra.exe" if _IS_WIN else "ghidra_facts_pyghidra"
    candidates = (
        [Path(os.path.expandvars(configured)).expanduser()] if configured else []
    )
    candidates.extend(root / "worker" / executable for root in _toolchain_roots())
    for candidate in candidates:
        try:
            if candidate.is_file() and (_IS_WIN or os.access(candidate, os.X_OK)):
                return candidate
        except OSError:
            continue
    return None


def ghidra_runtime_available() -> bool:
    """Whether a bundled worker or a host-specific PyGhidra interpreter exists."""
    return bool(ghidra_worker() or ghidra_python())


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for block in iter(lambda: source.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def _analyze_ghidra(
    binary: Path,
    cap: int,
    project_dir: Optional[Path],
    install_dir: Optional[Path | str] = None,
) -> Dict[str, Any]:
    """Run the real Ghidra analyzer through PyGhidra and validate its receipt."""
    headless = ghidra_headless(install_dir)
    if not headless:
        raise RuntimeError(
            "Ghidra distribution missing; run the platform fetch/setup step"
        )
    worker = ghidra_worker()
    py = None if worker else ghidra_python()
    if not worker and not py:
        raise RuntimeError(
            "PyGhidra worker/interpreter missing; check the bundled runtime or "
            "BRAIN_TOOLCHAIN_DIR/GHIDRA_PYTHON"
        )
    if type(cap) is not int or not 1 <= cap <= 5000:
        raise ValueError("Ghidra function cap must be between 1 and 5000")
    binary = Path(binary).resolve(strict=True)
    before = binary.stat()
    source_sha256 = _sha256_file(binary)
    tool = Path(__file__).resolve().parent.parent / "tools" / "ghidra_facts_pyghidra.py"

    # Each request gets its own result file. Concurrent analyses must not unlink
    # or consume one another's output through a fixed /tmp/brain_facts.json path.
    with tempfile.TemporaryDirectory(prefix="ai-brain-ghidra-facts-") as scratch:
        out_json = Path(scratch) / "facts.json"
        env = _java_env() if py else _bundled_worker_environment()
        install_root = headless.parent.parent
        env["GHIDRA_INSTALL_DIR"] = str(install_root)
        project_root = (
            Path(project_dir).expanduser().resolve()
            if project_dir is not None
            else Path(scratch) / "projects"
        )
        env["AI_BRAIN_GHIDRA_PROJECT_DIR"] = str(project_root)
        command = (
            [str(worker), str(binary), str(out_json), str(cap)]
            if worker
            else [str(py), str(tool), str(binary), str(out_json), str(cap)]
        )
        proc = subprocess.run(
            command,
            capture_output=True,
            text=True,
            timeout=1800,
            check=False,
            env=env,
        )
        if proc.returncode != 0:
            tail = ((proc.stderr or "") + (proc.stdout or "")).strip()[-1000:]
            message = tail or "no diagnostic output"
            raise RuntimeError(f"PyGhidra failed (rc={proc.returncode}): {message}")
        if not out_json.is_file():
            raise RuntimeError(
                "PyGhidra exited successfully without writing a facts file"
            )
        try:
            raw = json.loads(out_json.read_text(encoding="utf-8"))
        except (OSError, UnicodeError, json.JSONDecodeError) as exc:
            raise RuntimeError(
                f"PyGhidra facts receipt is unreadable ({type(exc).__name__})"
            ) from exc

    after = binary.stat()
    identity_before = (before.st_dev, before.st_ino, before.st_size, before.st_mtime_ns)
    identity_after = (after.st_dev, after.st_ino, after.st_size, after.st_mtime_ns)
    if identity_before != identity_after or _sha256_file(binary) != source_sha256:
        raise RuntimeError("input binary changed during Ghidra analysis")
    if not isinstance(raw, dict):
        raise RuntimeError("PyGhidra facts receipt must be a JSON object")
    if (
        raw.get("backend") != "analyzeHeadless"
        or raw.get("binary") != binary.name
        or raw.get("source_sha256") != source_sha256
        or raw.get("source_size") != before.st_size
        or raw.get("project_key") != "ghidra_pyproj_" + source_sha256[:16]
    ):
        raise RuntimeError("PyGhidra facts do not match the input binary snapshot")
    functions = raw.get("functions")
    if (
        not isinstance(functions, list)
        or len(functions) > cap
        or not all(
            isinstance(item, dict)
            and isinstance(item.get("name"), str)
            and isinstance(item.get("addr"), str)
            and isinstance(item.get("insns"), list)
            and all(isinstance(instruction, str) for instruction in item["insns"])
            and isinstance(item.get("mnemonics"), list)
            and all(isinstance(mnemonic, str) for mnemonic in item["mnemonics"])
            and isinstance(item.get("calls"), list)
            and all(isinstance(target, str) for target in item["calls"])
            and isinstance(item.get("refs"), list)
            and all(isinstance(target, str) for target in item["refs"])
            and isinstance(item.get("decompile"), str)
            and type(item.get("insns_complete")) is bool
            and type(item.get("decompile_truncated")) is bool
            for item in functions
        )
    ):
        raise RuntimeError("PyGhidra returned an invalid function list")
    return {
        "backend": "analyzeHeadless",
        "binary": Path(binary).name,
        "source_sha256": source_sha256,
        "source_size": before.st_size,
        "project_key": raw.get("project_key"),
        "functions": functions[:cap],
    }


# ── facts -> memories ────────────────────────────────────────────────────────
def build_notes(facts: Dict[str, Any]) -> List[Dict[str, Any]]:
    bn = facts["binary"]
    notes: List[Dict[str, Any]] = []
    for f in facts["functions"]:
        insns = f.get("insns") or []
        calls = f.get("calls") or []
        refs = f.get("refs") or []
        mn = f.get("mnemonics") or sorted({i.split("\t")[-1].split()[0] for i in insns})
        body = "\n".join(f"  {i}" for i in insns[:16])
        if len(insns) > 16:
            body += f"\n... 명령 {len(insns) - 16}개는 노트 표시에서 생략됨"
        if f.get("insns_complete") is False:
            body += "\n주의: 함수 명령 수집이 64개 상한에 도달해 불완전할 수 있음"
        if calls:
            body += "\n호출: " + " ".join(calls[:10])
        if refs:
            body += "\n참조: " + " ".join(refs[:10])
        dec = f.get("decompile") or ""
        dec_lines = dec.splitlines()
        if dec_lines:
            body += "\n디컴파일:\n" + "\n".join(dec_lines[:24])
            if len(dec_lines) > 24:
                body += f"\n... 디컴파일 {len(dec_lines) - 24}줄은 노트 표시에서 생략됨"
        if f.get("decompile_truncated"):
            body += "\n주의: 디컴파일 출력이 120줄 상한에서 잘림"
        tags = ["machine-output", facts["backend"], bn]
        if not f.get("insns_complete", True) or f.get("decompile_truncated"):
            tags.append("analysis-truncated")
        notes.append(
            {
                "kind": "code",
                "slug": f"re-{bn}-{f['name']}-{f.get('addr', '0')}",
                "title": f"{f['name']} (0x{f.get('addr', '0')})",
                "category": CODE_CATEGORY,
                "tags": tags,
                "summary": (
                    f"{bn} 의 {f['name']}: 명령 {len(insns)}개"
                    + (f", 호출 {len(calls)}개" if calls else "")
                    + f", 니모닉 {' '.join(mn[:8])}"
                ),
                "body": body,
                "links": [],
            }
        )
    return notes


def write_code_notes(vault_dir: Path, notes: Sequence[Dict[str, Any]]) -> List[Path]:
    """Land machine memories as vault files that say `kind: code` in front matter."""
    dest = Path(vault_dir) / "30_Ghidra"
    dest.mkdir(parents=True, exist_ok=True)
    written: List[Path] = []
    for n in notes:
        safe = re.sub(r"[^\w가-힣.-]", "_", n["slug"])[:90]
        p = dest / f"{safe}.md"
        tags = ", ".join(n["tags"])
        p.write_text(
            "---\n"
            f'title: "{n["title"]}"\n'
            f'category: "{n["category"]}"\n'
            f"tags: [{tags}]\n"
            'kind: "code"\n'
            f'created: "{n.get("created", "")}"\n'
            "---\n\n"
            f"# {n['title']}\n\n"
            f"## 💡 핵심 요약\n{n['summary']}\n\n"
            f"## 🔩 기계어 진실\n{n['body']}\n",
            encoding="utf-8",
        )
        written.append(p)
    return written


def call_edges(notes: Sequence[Dict[str, Any]]) -> Set[Tuple[str, str]]:
    """Exact truth of this channel: who calls whom, as printed by the backend."""
    names = {re.sub(r"\s*\(0x[0-9a-f]+\)\s*$", "", n["title"]).strip() for n in notes}
    edges: Set[Tuple[str, str]] = set()
    for n in notes:
        caller = re.sub(r"\s*\(0x[0-9a-f]+\)\s*$", "", n["title"]).strip()
        for ln in str(n.get("body") or "").splitlines():
            if ln.startswith("호출:"):
                for t in ln.split(":")[1].split():
                    if t in names and t != caller:
                        edges.add((caller, t))
    return edges
