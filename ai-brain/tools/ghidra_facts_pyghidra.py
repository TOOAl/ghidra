"""⚙️ Stage L — drive the REAL Ghidra in-process (PyGhidra) and dump brain facts.

WHY NOT `analyzeHeadless -postScript`
  Two measured walls in this sandbox:
    * Ghidra 12 dropped Jython — a .py postScript dies with "Ghidra was not
      started with PyGhidra. Python is not available".
    * a .java postScript must be compiled at runtime, and the only JDK on the
      allow-list (PyPI jdk4py) ships no jdk.compiler module, so Ghidra's
      LaunchSupport rejects the home and there is no TTY to prompt.
  PyGhidra (also on PyPI, also allowed) starts the very same distribution
  through JPype and speaks the full program API from Python — same analyzers,
  same decompiler, same truths, no compiler involved.

Usage:  python ghidra_facts_pyghidra.py <binary> <out.json> [cap]
Env:    GHIDRA_INSTALL_DIR, JAVA_HOME
"""

from __future__ import annotations

import hashlib
import json
import sys
import warnings
from pathlib import Path

TOOLS_DIR = Path(__file__).resolve().parent
if str(TOOLS_DIR) not in sys.path:
    sys.path.insert(0, str(TOOLS_DIR))
from console_encoding import configure_console_encoding  # noqa: E402

warnings.filterwarnings("ignore")

# 채집 캡. ⚠ 캡에 걸리면 데이터가 **잘리므로**, 잘림 여부를 아래 플래그로
#   데이터에 명시해요(insns_complete / decompile_truncated). oracle 도 RET 없이
#   끝나는 스트림을 `trunc:no-ret` 로 정직 bail 해서 침묵 오답을 막아요.
#   (이전값: insn 16 → magic-number 나눗셈 함수(imod5≈20)가 잘렸었어요.
#     디컴파일 24줄 → 큰 함수의 C 가 잘려 합성이 불완전해졌었어요.)
_INSN_CAP = 64
_DEC_LINE_CAP = 120
_BUNDLED_ENV_OVERRIDES = (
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
    "GHIDRA_JAVA_HOME",
    "PYTHONHOME",
    "PYTHONPATH",
    "PYTHONEXECUTABLE",
    "PYTHONUSERBASE",
    "PYTHONSTARTUP",
    "VIRTUAL_ENV",
    "CONDA_PREFIX",
)


def _configure_bundled_java(java_home: Path, *, frozen: bool | None = None) -> None:
    """Use the worker's shipped JRE in frozen deployments, never host JAVA_HOME."""
    import os

    if frozen is None:
        frozen = bool(getattr(sys, "frozen", False))
    if frozen:
        for key in _BUNDLED_ENV_OVERRIDES:
            os.environ.pop(key, None)
    if java_home.is_dir():
        resolved_java_home = java_home.resolve()
        if frozen:
            os.environ["JAVA_HOME"] = str(resolved_java_home)
        else:
            os.environ.setdefault("JAVA_HOME", str(resolved_java_home))
    elif frozen:
        raise RuntimeError("frozen PyGhidra worker is missing its bundled JRE")


def _health() -> int:
    """Import the complete offline worker stack and verify its bundled JRE."""
    try:
        import jdk4py
        import jpype
        import pyghidra

        java_home = Path(jdk4py.JAVA_HOME).resolve(strict=True)
        if not java_home.is_dir():
            raise RuntimeError("jdk4py returned a non-directory JAVA_HOME")
    except Exception as exc:
        print(json.dumps({"ok": False, "error": type(exc).__name__}))
        return 3
    print(
        json.dumps(
            {
                "ok": True,
                "java_home": str(java_home),
                "pyghidra": str(Path(pyghidra.__file__).resolve().parent),
                "jpype": jpype.__version__,
            }
        )
    )
    return 0


def main() -> int:
    configure_console_encoding()
    if sys.argv[1:] == ["--health"]:
        return _health()
    if len(sys.argv) not in (3, 4):
        raise SystemExit(
            "usage: ghidra_facts_pyghidra.py <binary> <out.json> [cap] | --health"
        )
    binary_path = Path(sys.argv[1]).expanduser().resolve(strict=True)
    if not binary_path.is_file():
        raise ValueError("binary input must be a regular file")
    out_path = Path(sys.argv[2]).expanduser()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    binary = str(binary_path)
    out = str(out_path)
    cap = int(sys.argv[3]) if len(sys.argv) > 3 else 400
    if not 1 <= cap <= 5000:
        raise ValueError("cap must be between 1 and 5000")

    import os
    import tempfile

    import jdk4py
    import pyghidra

    bundled_java_home = Path(jdk4py.JAVA_HOME)
    _configure_bundled_java(bundled_java_home)

    # LaunchSupport insists on a full JDK; jdk4py is an honest JRE and we
    # never compile Java here, so when JAVA_HOME is known we hand it to the
    # launcher directly (its setter skips the probe) instead of faking a
    # javac.  Without JAVA_HOME, fall back to PyGhidra's own discovery.
    java_home = os.environ.get("JAVA_HOME", "")
    if java_home and os.path.isdir(java_home):
        from pyghidra.launcher import HeadlessPyGhidraLauncher

        launcher = HeadlessPyGhidraLauncher()
        launcher.java_home = Path(java_home)
        launcher.start()
    else:
        pyghidra.start()
    from ghidra.app.decompiler import DecompInterface
    from ghidra.util.task import TaskMonitor

    # ⚠ 결함 수정(live 검증에서 발견): 프로젝트 캐시 위치가 **고정**이었어요
    #   (`gettempdir()/ghidra_pyproj`). 그러면 내용이 바뀐 바이너리를 **같은 경로**로
    #   다시 채집할 때 PyGhidra 가 이전 분석을 그대로 재사용해요 — 즉 다른 바이너리의
    #   사실을 침묵으로 돌려주는 오염이에요(캡 잘림과 같은 종류의 "침묵 오염").
    #   해결: 캐시 키를 **바이너리 내용 해시**로 만들어요(같은 내용은 여전히 빠르게
    #   재사용, 내용이 다르면 새 프로젝트) + 출처를 facts 에 기록해 데이터가
    #   스스로 "내가 어느 바이트에서 나왔는지" 말하게 해요.
    _h = hashlib.sha256()
    with open(binary, "rb") as _bf:
        for _chunk in iter(lambda: _bf.read(1 << 20), b""):
            _h.update(_chunk)
    _digest = _h.hexdigest()
    facts = {
        "backend": "analyzeHeadless",
        "binary": binary_path.name,
        "source_sha256": _digest,
        "source_size": os.path.getsize(binary),
        "project_key": "ghidra_pyproj_" + _digest[:16],
        "insn_cap": _INSN_CAP,
        "dec_line_cap": _DEC_LINE_CAP,
        "decompile_errors": [],
        "functions": [],
    }
    project_root = (
        Path(os.environ.get("AI_BRAIN_GHIDRA_PROJECT_DIR") or tempfile.gettempdir())
        .expanduser()
        .resolve()
    )
    project_root.mkdir(parents=True, exist_ok=True)
    _proj = str(project_root / facts["project_key"])
    with pyghidra.open_program(binary, project_location=_proj, analyze=True) as flat:
        program = flat.getCurrentProgram()
        fm = program.getFunctionManager()
        listing = program.getListing()
        refs_mgr = program.getReferenceManager()
        symtab = program.getSymbolTable()
        decomp = DecompInterface()
        if not decomp.openProgram(program):
            try:
                detail = " ".join(str(decomp.getLastMessage() or "").split())[:400]
            except Exception as exc:
                detail = f"could not read decompiler status ({type(exc).__name__})"
            facts["decompile_errors"].append(
                {"function": "<program>", "reason": detail or "openProgram returned false"}
            )
            decomp.dispose()
            decomp = None
        for f in fm.getFunctions(True):
            if len(facts["functions"]) >= cap:
                break
            if f.isThunk() or f.isExternal():
                continue
            insns, mnem, calls, refnames = [], [], [], []
            instr = listing.getInstructionAt(f.getEntryPoint())
            guard = 0
            # N4: magic-number 나눗셈/나머지 함수는 16 명령을 넘긴다(imod5≈20).
            # 함수 본문 끝까지(또는 _INSN_CAP) 모아 잘림으로 인한 oracle 오차를 막는다.
            while (
                instr is not None
                and f.getBody().contains(instr.getMinAddress())
                and guard < _INSN_CAP
            ):
                # 전체 피연산자까지 — 첫 피연산자만 적던 버그(XOR AL) 를 고쳐요.
                # 에뮬레이터·노트 모두 완전한 명령 텍스트가 필요해요.
                insns.append("%s:\t%s" % (instr.getMinAddress(), instr.toString()))
                m = instr.getMnemonicString()
                if m not in mnem:
                    mnem.append(m)
                for r in refs_mgr.getReferencesFrom(instr.getMinAddress()):
                    to = r.getToAddress()
                    tgt = fm.getFunctionContaining(to)
                    nm = tgt.getName() if tgt is not None else None
                    if nm is None:
                        ps = symtab.getPrimarySymbol(to)
                        nm = ps.getName() if ps is not None else None
                    if nm is not None:
                        if nm not in refnames:
                            refnames.append(nm)
                        ft = r.getReferenceType()
                        if (
                            ft is not None
                            and ft.isCall()
                            and nm != f.getName()
                            and nm not in calls
                        ):
                            calls.append(nm)
                instr = instr.getNext()
                guard += 1
            if len(insns) < 3:
                continue
            dec = ""
            dec_trunc = False
            if decomp is not None:
                try:
                    dr = decomp.decompileFunction(f, 20, TaskMonitor.DUMMY)
                    reason = ""
                    if dr is None:
                        reason = "decompiler returned no result"
                    elif not dr.decompileCompleted():
                        reason = dr.getErrorMessage() or decomp.getLastMessage() or "decompile did not complete"
                    else:
                        decompiled = dr.getDecompiledFunction()
                        if decompiled is None:
                            reason = dr.getErrorMessage() or "decompiler returned no function"
                        else:
                            c = decompiled.getC()
                            if c:
                                dlines = c.split("\n")
                                dec_trunc = len(dlines) > _DEC_LINE_CAP
                                dec = "\n".join(dlines[:_DEC_LINE_CAP])
                            else:
                                reason = "decompiler returned empty C"
                    if reason:
                        detail = " ".join(str(reason).split())[:400]
                        facts["decompile_errors"].append(
                            {"function": f.getName(), "reason": detail}
                        )
                except Exception as exc:
                    detail = " ".join(str(exc).split())[:400]
                    facts["decompile_errors"].append(
                        {
                            "function": f.getName(),
                            "reason": f"{type(exc).__name__}: {detail or 'decompile exception'}",
                        }
                    )
            facts["functions"].append(
                {
                    "name": f.getName(),
                    "addr": str(f.getEntryPoint()),
                    "insns": insns,
                    "mnemonics": mnem,
                    "calls": calls,
                    "refs": refnames,
                    "decompile": dec,
                    # 침묵 잘림 방지: 캡에 걸려 데이터가 불완전한지 데이터가
                    # 스스로 말해요.
                    "insns_complete": guard < _INSN_CAP,
                    "decompile_truncated": dec_trunc,
                }
            )
        if decomp is not None:
            decomp.dispose()
    with open(out, "w", encoding="utf-8") as fh:
        json.dump(facts, fh, ensure_ascii=False)
    if facts["decompile_errors"]:
        print(
            "⚠ PyGhidra decompiler diagnostics: "
            + json.dumps(facts["decompile_errors"][:8], ensure_ascii=False),
            file=sys.stderr,
        )
    print("✅ PyGhidra facts: %d functions -> %s" % (len(facts["functions"]), out))
    return 0


if __name__ == "__main__":
    sys.exit(main())
