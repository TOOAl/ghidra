#!/usr/bin/env python3
"""🧳 외장하드 이식 게이트 — 두뇌가 **빠지는 것 없이** 옮겨가는지 기계로 증명해요.

두뇌 자신의 설계 계약 (`vault/10_Wiki/외장하드_서식형_포터블_다마고치_두뇌_설계.md`):
    "모델 가중치(GGUF), 추론 실행기(llama-server), 마크다운 기억 금고(vault),
     다마고치 영혼(soul.json)을 모두 외장하드 한 폴더 안에 상대경로로 가두어
     어느 PC에 꽂아도 즉시 깨어난다."
    "일반 AI 도구는 C드라이브 사용자 폴더에 파일을 흩뿌려 PC를 옮기면 기억이
     끊기지만, 포터블 구조는 **흔적을 남기지 않는다**."

이 계약은 지금까지 *산문*이었어요. 이 파일은 그것을 **검사 가능**하게 만들어요.

왜 필요한가 — 이식은 두 가지 방식으로 조용히 실패해요
  (1) **빠짐**: `models/*.gguf`·`runtime/`·`state/*.json`·`skills/skill_*.py`·
      `vault/00_Raw/*.md` 는 `.gitignore` 대상이에요(의도적으로 — 무겁고 PC 고유).
      그래서 `git clone`/`git bundle` 로 옮기면 **두뇌가 자란 흔적이 전부 사라져요.**
      되돌릴 수 없는 사본은 git 밖에 있다는 뜻이에요.
  (2) **깨짐**: 옮겨진 자리에서 실행이 안나요 — 절대경로, 실행비트 상실
      (exFAT/NTFS 에는 POSIX 권한이 없어요), 파일명 규칙, 경로 길이, 호스트 임시폴더.

검사 (기본 실행 = 게이트)
  [1] 전체 파일 목록과 보존 등급 보고 (A는 git 추적 증명이 아닌 기본 분류)
  [2] 보조 스크립트의 고정 호스트 경로 검사 (환경변수 TEMP 사용은 탐지 대상 아님)
  [3] 파일시스템 이름·경로·링크·FAT32 크기 제약 검사
  [4] 공백·한글 경로 재배치 후 오프라인 게이트 실행
  [5] Python 게이트 실행비트 비의존성 (네이티브 실행기 보증 아님)
  [6] 모델 없는 상태의 조립 및 dormant 보고
  [7] 런처의 자기 위치 기준 경로 계약
  [8] 게이트 실행 전 원본 manifest와 복사본 대조

사용 (실제 이식 절차)
    python tools/brain_portability.py                     # 게이트(기본)
    python tools/brain_portability.py --manifest M.json   # 이식 목록 뽑기
    python tools/brain_portability.py --ship /경로/드라이브/ai-brain
                                                          # 복사+검증+스모크 한 번에
    python tools/brain_portability.py --verify /경로/...   # 이미 복사한 곳 검증
    python tools/brain_portability.py --smoke  /경로/...   # 그 자리에서 게이트 실행

정직 원칙: 이 게이트는 "이식된다"고 주장하지 않고, 매 실행마다 **복사해서 실제로
돌려봐요.** 실물 외장하드(exFAT/NTFS)는 이 샌드박스에 없으므로, 그 파일시스템이
만드는 *조건*(권한 비트 없음·파일명 규칙·경로 길이·낯선 위치)을 재현해서 검사해요.
실물 드라이브에서는 `--ship` 으로 같은 검사를 그 자리에서 다시 돌리면 돼요.
"""
from __future__ import annotations

import argparse
import fnmatch
import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import unicodedata
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Set, Tuple

BRAIN = Path(__file__).resolve().parent.parent
HERE = BRAIN / "tools"

# 오프라인 게이트 — 이식된 자리에서 **실제로** 돌려요.
# (live Ghidra 가 필요한 verify_* 와 변이 스위트자체은 제외: 전자는 선행조건이
#  없으면 rc=3 정직 skip 이라 판정이 무의미하고, 후자는 이 게이트를 재귀로
#  부르면 소요가 곱으로 늘어나요. 변이 스위트는 별도로 이 게이트를 검증해요.)
OFFLINE_GATES = [
    "test_evaluation_readiness.py",
    "test_evidence_monitor.py",
    "test_runtime_audit.py",
    "test_audit_structural.py",
    "test_n4_muldiv.py",
    "test_n3_craft.py",
    "test_n3_slm_online.py",
    "test_quest_resilience.py",
    "verify_windows_bootstrap.py",
    "audit_brain.py",
]

# ── tier 계약 ─────────────────────────────────────────────────────────────
# B = **되돌릴 수 없는 사본**. git 밖에 있고 다시 만들 수 없어요.
TIER_B_PATTERNS = [
    "models/*.gguf", "models/*.sbrain", "models/*.bin", "models/*.safetensors",
    "models/forged_brains.json", "models/*",
    "runtime/*", "specimens/*", "skills/*", "vault/00_Raw/*",
    "state/*.json", "state/*.db", "state/*.db-journal", "state/*.db-wal",
    "skills/skill_*.py",
    "vault/00_Raw/*.md",
]
# C = 재생성 가능 (없어도 두뇌가 다시 만들 수 있음을 [6] 에서 확인해요)
TIER_C_PATTERNS = [
    "__pycache__/*", "*.pyc",
    
]
# B 안에서도 "다시 만들 수 있는" 것 → C 로 정정 (근거를 명시해요)
TIER_C_OVERRIDES = ["state/wiki_index.db"]      # vault/*.md 에서 재구성된다고 .gitignore 가 밝힘
# git 이 **추적하는** 자리표시자·초기값 → A. (패턴만 보면 models/.gitkeep 같은
# 추적 파일이 B 로 오분류돼요. tier 는 git 유무와 무관하게 결정적이어야 하므로
# 예외를 명시적으로 선언해요.)
TIER_A_OVERRIDES = ["models/.gitkeep", "runtime/.gitkeep", "skills/.gitkeep",
                    "specimens/.gitkeep", "state/.gitignore", "state/soul.json"]

PASS = 0
FAIL = 0
FAILURES: List[str] = []


def check(cond: bool, label: str, detail: str = "") -> None:
    global PASS, FAIL
    if cond:
        PASS += 1
        print(f"  ✅ {label}")
    else:
        FAIL += 1
        FAILURES.append(label)
        print(f"  ❌ {label}" + (f"\n       → {detail}" if detail else ""))


def _rel(p: Path) -> str:
    try:
        return p.relative_to(BRAIN).as_posix()
    except ValueError:
        return p.as_posix()


def _match_any(rel: str, pats: Iterable[str]) -> bool:
    return any(fnmatch.fnmatch(rel, pat) or fnmatch.fnmatch(Path(rel).name, pat)
               for pat in pats)


def walk_files(root: Path) -> List[Path]:
    out: List[Path] = []
    for dirpath, dirnames, filenames in os.walk(root):
        dirnames[:] = [d for d in dirnames if d not in (".git", "__pycache__", ".toolchain")]
        for fn in filenames:
            p = Path(dirpath) / fn
            if p.is_symlink():
                out.append(p)          # 링크는 **파일로서** 검사 대상이에요
                continue
            if p.is_file():
                out.append(p)
    return sorted(out)


def classify(rel: str) -> str:
    """A(default) · B(preserve) · C(rebuildable)."""
    if rel.endswith("/.gitkeep") or rel in TIER_A_OVERRIDES:
        return "A"
    if rel in {"brain_manifest.json", "state/brain.lock"}:
        return "C"
    if rel in TIER_C_OVERRIDES or _match_any(rel, TIER_C_PATTERNS):
        return "C"
    if _match_any(rel, TIER_B_PATTERNS):
        return "B"
    return "A"


def sha256_of(p: Path, chunk: int = 1 << 20) -> str:
    h = hashlib.sha256()
    with p.open("rb") as fh:
        while True:
            b = fh.read(chunk)
            if not b:
                break
            h.update(b)
    return h.hexdigest()


# ── manifest ──────────────────────────────────────────────────────────────
def build_manifest(root: Path) -> Dict[str, object]:
    """옮겨가야 할 **모든 것**의 목록. sha256 + 크기 + 실행비트 + tier."""
    entries: List[Dict[str, object]] = []
    for p in walk_files(root):
        rel = _rel(p) if root == BRAIN else p.relative_to(root).as_posix()
        st = p.lstat()
        entries.append({
            "path": rel,
            "tier": classify(rel),
            "bytes": st.st_size,
            "sha256": None if p.is_symlink() else sha256_of(p),
            "exec": bool(st.st_mode & 0o111),
            "symlink": p.is_symlink(),
        })
    tally: Dict[str, int] = {}
    size: Dict[str, int] = {}
    for e in entries:
        t = str(e["tier"])
        tally[t] = tally.get(t, 0) + 1
        size[t] = size.get(t, 0) + int(e["bytes"])
    return {"schema": 1, "count": len(entries), "tier_count": tally,
            "tier_bytes": size, "files": entries}


def write_manifest(path: Path, root: Path = BRAIN) -> Dict[str, object]:
    man = build_manifest(root)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(man, ensure_ascii=False, indent=1), encoding="utf-8")
    return man


def verify_against_manifest(dest: Path, man: Dict[str, object],
                            strict_tiers: Tuple[str, ...] = ("A", "B")) -> List[str]:
    """복사본이 목록과 일치하는지. 반환값 = 문제 목록(빈 목록이면 완전)."""
    problems: List[str] = []
    files = [e for e in man["files"] if isinstance(e, dict)]
    have: Dict[str, Path] = {_rel(p) if dest == BRAIN else p.relative_to(dest).as_posix(): p
                             for p in walk_files(dest)}
    missing_b = missing_a = corrupt = modelost = 0
    for e in files:
        rel = str(e["path"])
        tier = str(e["tier"])
        if Path(rel).is_absolute() or ".." in Path(rel).parts or "\\" in rel:
            problems.append(f"잘못된 manifest 경로: {rel}")
            continue
        got = have.get(rel)
        if got is None:
            if tier == "C":
                continue                      # 재생성 가능 → 빠짐 허용(보고만)
            if tier in strict_tiers:
                if tier == "A":
                    missing_a += 1
                else:
                    missing_b += 1
                problems.append(f"빠짐[{tier}] {rel}")
            continue
        if not e["symlink"] and e["sha256"] and sha256_of(got) != e["sha256"]:
            corrupt += 1
            problems.append(f"손상[{tier}] {rel}")
        if bool(got.lstat().st_mode & 0o111) != bool(e["exec"]):
            modelost += 1
            problems.append(f"실행비트[{tier}] {rel} (기대 exec={e['exec']})")
    declared = {str(e["path"]) for e in files}
    extra = sorted(set(have) - declared)
    extra_real = [x for x in extra if classify(x) != "C"]
    print(f"  목록 {len(files)}건 vs 대상 {len(have)}건 · "
          f"빠짐 A={missing_a} B={missing_b} · 손상 {corrupt} · 실행비트 다름 {modelost} · "
          f"선언 안 된 초과 {len(extra_real)}건")
    for x in extra_real[:5]:
        problems.append(f"초과[미선언] {x}")
    return problems


# ── 복사 유틸 ─────────────────────────────────────────────────────────────
def copy_brain(dest: Path) -> None:
    """__pycache__ 를 빼고 복사해요(오래된 바이트코드가 이식되면 안 되므로)."""
    if any(p.is_symlink() for p in BRAIN.rglob("*")):
        raise ValueError("심볼릭링크가 있는 원본은 이식하지 않습니다")
    dest.parent.mkdir(parents=True, exist_ok=True)
    shutil.copytree(BRAIN, dest, symlinks=False,
                    ignore=shutil.ignore_patterns("__pycache__", "*.pyc", ".toolchain"))


def run_gates_at(root: Path, gates: Optional[List[str]] = None) -> List[str]:
    """그 자리에서 게이트를 실제로 돌려요. 반환 = 실패한 게이트 목록."""
    bad: List[str] = []
    for g in (gates or OFFLINE_GATES):
        script = root / "tools" / g
        if not script.exists():
            bad.append(f"{g} (스크립트 없음)")
            continue
        cache = tempfile.mkdtemp(prefix="port_pyc_")
        try:
            env = dict(os.environ, PYTHONPYCACHEPREFIX=cache)
            cp = subprocess.run([sys.executable, str(script)], capture_output=True,
                                text=True, cwd=str(root), timeout=900, env=env)
        finally:
            shutil.rmtree(cache, ignore_errors=True)
        if cp.returncode != 0:
            why = re.findall(r"❌ (.+)", cp.stdout)
            why = [w for w in why if "FAILED" not in w]
            bad.append(f"{g} rc={cp.returncode}" + (f" — {why[0][:60]}" if why else
                                                     f" — {cp.stderr.strip()[-60:]}"))
    return bad


# ── [1] 전수 조사 ─────────────────────────────────────────────────────────
def audit_census() -> Dict[str, object]:
    print("\n[1] 이식 대상 전수 조사 — 무엇이 함께 가야 하나")
    man = build_manifest(BRAIN)
    tc = man["tier_count"]
    tb = man["tier_bytes"]

    def mb(n: int) -> str:
        return f"{n / (1 << 20):.1f}MB"

    print(f"     A(코드·문서 등 기본 분류) {tc.get('A', 0)}개 · {mb(tb.get('A', 0))}")
    print(f"     B(**되돌릴 수 없는 사본**)  {tc.get('B', 0)}개 · {mb(tb.get('B', 0))}")
    print(f"     C(재생성 가능)              {tc.get('C', 0)}개 · {mb(tb.get('C', 0))}")

    # git 이 있는 자리에서는 "추적도 아니고 무시도 아닌" 파일 = 이식 사각지대
    orphan: List[str] = []
    in_git = subprocess.run(["git", "rev-parse", "--is-inside-work-tree"],
                            capture_output=True, text=True, cwd=str(BRAIN)).stdout.strip() == "true"
    if in_git:
        cp = subprocess.run(["git", "ls-files", "--others", "--exclude-standard", "."],
                            capture_output=True, text=True, cwd=str(BRAIN))
        orphan = [ln for ln in cp.stdout.splitlines() if ln.strip()
                  and ln != "tools/brain_portability.py" and not ln.startswith("tools/test_portability")]
    else:
        print("     (git 밖에서 실행 — 추적 여부 대신 tier 선언만으로 검사해요)")
    print(f"     git 미추적 작업 파일 {len(orphan)}개 — git clone 대신 전체 파일 복사로 보존")
    check(bool(man["files"]), "이식 목록이 비어있지 않음")

    b_files = [str(e["path"]) for e in man["files"] if e["tier"] == "B"]
    print(f"     B tier 실물: {', '.join(b_files[:6]) if b_files else '(현재 0개 — 새 클론이라 축적 상태 없음)'}")
    # B 가 비어 있어도 **계약**은 살아 있어야 해요: .gitignore 가 그 경로들을 선언하고,
    # 런처가 그 디렉터리를 만들 수 있어야 해요.
    gi = (BRAIN / ".gitignore").read_text(encoding="utf-8") if (BRAIN / ".gitignore").exists() else ""
    declared = [p for p in ("models/", "runtime/", "state/", "skills/", "vault/00_Raw/")
                if p.rstrip("/") in gi]
    check(len(declared) >= 4,
          f".gitignore 가 되돌릴 수 없는 경로들을 선언함 ({len(declared)}/5)",
          f"선언 {declared}")
    return man


# ── [2] 호스트 흔적 ───────────────────────────────────────────────────────
HOST_TRACE_RE = re.compile(r"(?<![\w/])/tmp(?![\w])|/home/[a-z_]|C:\\+Users|"
                           r"\$HOME\b|%USERPROFILE%|~/\.")


def audit_host_traces() -> None:
    print("\n[2] 호스트 흔적 0 — 계약: \"PC를 옮기면 기억이 끊긴다\"를 피하기")
    offenders: List[str] = []
    scanned = 0
    for p in walk_files(BRAIN):
        if p.suffix not in (".sh", ".ps1", ".bat"):
            continue
        rel = _rel(p)
        if rel.startswith("tools/test_") or "verify_" in rel or rel.endswith("brain_portability.py"):
            continue                      # 검사 도구 자신의 주석·문구는 대상이 아니에요
        try:
            txt = p.read_text(encoding="utf-8", errors="ignore")
        except OSError:
            continue
        scanned += 1
        for i, line in enumerate(txt.splitlines(), 1):
            s = line.strip()
            if s.startswith("#") or s.startswith("::") or s.upper().startswith("REM "):
                continue                  # 주석은 실행되지 않아요(audit_brain 과 동일 기준)
            if HOST_TRACE_RE.search(line):
                offenders.append(f"{rel}:{i}:{s[:56]}")
    check(not offenders,
          f"스크립트·코드에 호스트 고유 경로 하드코딩 0 (스캔 {scanned}개)",
          "; ".join(offenders[:5]))
    check(scanned >= 3, "스캔이 실제로 돌았음(0개면 검사가 빈 껍데기)", f"scanned={scanned}")


# ── [3] 파일시스템 능력 한계 ──────────────────────────────────────────────
WIN_ILLEGAL = re.compile(r'[<>:"/\\|?*\x00-\x1f]')
WIN_RESERVED = {"CON", "PRN", "AUX", "NUL"} | {f"COM{i}" for i in range(1, 10)} \
    | {f"LPT{i}" for i in range(1, 10)}
DRIVE_PREFIX_LEN = len("D:\\외장하드\\ai-brain\\")     # 현실적인 최악의 마운트 접두


def audit_fs_limits() -> None:
    print("\n[3] 파일시스템 능력 한계 — exFAT·NTFS·FAT32 로 옮겨도 이름이 살아남나")
    files = walk_files(BRAIN)
    links = [p for p in files if p.is_symlink()]
    hard = [p for p in files if not p.is_symlink() and p.stat().st_nlink > 1]
    sparse: List[Path] = []
    for p in files:
        if p.is_symlink():
            continue
        st = p.stat()
        blocks = getattr(st, "st_blocks", None)
        if blocks is not None and st.st_size > 0 and blocks * 512 < st.st_size * 0.8:
            sparse.append(p)
    check(not links, f"심볼릭링크 0 (exFAT 은 표현 불가) — 실측 {len(links)}개",
          ", ".join(_rel(p) for p in links[:4]))
    check(not hard, f"하드링크 0 (복사 시 이중 사본·불일치 위험) — 실측 {len(hard)}개",
          ", ".join(_rel(p) for p in hard[:4]))
    check(not sparse, f"sparse 파일 0 (드라이브에 따라 크기 왜곡) — 실측 {len(sparse)}개",
          ", ".join(_rel(p) for p in sparse[:4]))

    big = [p for p in files if not p.is_symlink() and p.stat().st_size >= (4 << 30) - 1]
    check(not big, f"단일 파일 < 4GB (FAT32 한계) — 최대 "
                   f"{max((p.stat().st_size for p in files if not p.is_symlink()), default=0) >> 20}MB",
          ", ".join(_rel(p) for p in big[:3]))

    longest_comp = max((max((len(c) for c in _rel(p).split("/")), default=0), p)
                       for p in files) if files else (0, BRAIN)
    check(longest_comp[0] <= 255,
          f"파일명 컴포넌트 ≤ 255자 (NTFS·exFAT 한계) — 최대 {longest_comp[0]}자",
          _rel(longest_comp[1]))

    longest_path = max(((DRIVE_PREFIX_LEN + len(_rel(p).replace("/", "\\")), p) for p in files),
                       default=(0, BRAIN))
    over260 = [p for n, p in
               ((DRIVE_PREFIX_LEN + len(_rel(p).replace("/", "\\")), p) for p in files) if n > 260]
    check(not over260,
          f"Windows 전체경로 ≤ 260자 (드라이브 접두 {DRIVE_PREFIX_LEN}자 포함 가정) — "
          f"최대 {longest_path[0]}자",
          ", ".join(_rel(p)[:50] for p in over260[:3]))

    illegal: List[str] = []
    reserved: List[str] = []
    trail: List[str] = []
    case_coll: Dict[str, List[str]] = {}
    nfd: List[str] = []
    nonascii: List[str] = []
    for p in files:
        rel = _rel(p)
        for comp in rel.split("/"):
            stem = comp.rsplit(".", 1)[0].upper()
            if WIN_ILLEGAL.search(comp):
                illegal.append(rel)
            if stem in WIN_RESERVED:
                reserved.append(rel)
            if comp != comp.rstrip(". "):
                trail.append(rel)
            if comp != unicodedata.normalize("NFC", comp):
                nfd.append(rel)
            if any(ord(c) > 127 for c in comp):
                nonascii.append(rel)
        case_coll.setdefault(rel.lower(), []).append(rel)
    dupes = [v for v in case_coll.values() if len(v) > 1]
    check(not illegal, f"Windows 불법 파일명 문자 0 — 실측 {len(illegal)}건",
          ", ".join(illegal[:4]))
    check(not reserved, f"Windows 예약 이름(CON·NUL·COM1…) 0 — 실측 {len(reserved)}건",
          ", ".join(reserved[:4]))
    check(not trail, f"이름 끝 공백·점 0 (Windows 가 잘라냄) — 실측 {len(trail)}건",
          ", ".join(trail[:4]))
    check(not dupes, f"대소문자만 다른 충돌 0 (Windows·exFAT 는 구분 못 함) — {len(dupes)}건",
          str(dupes[:2]))
    check(not nfd, f"NFD(분해형) 파일명 0 (macOS ↔ Windows 복사 시 이름 불일치) — {len(nfd)}건",
          ", ".join(nfd[:3]))
    print(f"     참고: 비ASCII(한글) 파일명 {len(set(nonascii))}건 — 불법은 아니지만 "
          f"인코딩을 훼손하는 복사 도구는 이름을 깨뜨려요. manifest 로 대조하세요.")


# ── [4][5][6][8] 재배치 시험 ──────────────────────────────────────────────
def audit_relocation(man: Dict[str, object]) -> None:
    print("\n[4] 위치 독립성 — 낯선 경로(공백 + 한글 + 깊은 중첩)로 옮겨서 실제로 돌리기")
    base = Path(tempfile.mkdtemp(prefix="brain_port_"))
    # 일부러 험한 경로: 공백, 한글, 깊은 중첩 — realpath 도 오래 걸리게
    dest = base / "외장 드라이브 시뮬" / "a b" / "깊은" / "중첩" / "ai-brain"
    try:
        copy_brain(dest)
        print(f"     복사 완료: {len(list(dest.rglob('*')))}개 항목 "
              f"→ …/{dest.parent.name}/{dest.name}")

        # [8] 을 **먼저**·손대지 않은 복사본에서 해요. 게이트를 돌리면 런타임 파일이
        # 생기고 [5][6] 은 일부러 파일을 지우므로, 그 뒤에 대조하면 "빠짐·초과"가
        # 실제 이식 결함이 아니라 제 시험 흔적이 되어 검사가 무의미해져요.
        print("\n[8] manifest 왕복 — 목록으로 복사본을 대조(빠짐·손상·초과)")
        mpath = base / "manifest.json"
        write_manifest(mpath, BRAIN)
        problems = verify_against_manifest(
            dest, json.loads(mpath.read_text(encoding="utf-8")))
        check(not problems,
              "manifest 대조: A·B tier 빠짐 0 · 손상 0 · 실행비트 차이 0 · 초과 0",
              "; ".join(problems[:5]))

        leaked = []
        src_str = str(BRAIN)
        for p in walk_files(dest):
            if p.suffix not in (".py", ".sh", ".ps1", ".bat", ".json"):
                continue
            try:
                if src_str in p.read_text(encoding="utf-8", errors="ignore"):
                    leaked.append(_rel(p))
            except OSError:
                pass
        check(not leaked,
              "복사본 어느 파일에도 원래 자리 절대경로가 남아있지 않음 (위치 독립)",
              ", ".join(leaked[:4]))

        bad = run_gates_at(dest)
        check(not bad,
              f"옮긴 자리에서 오프라인 게이트 {len(OFFLINE_GATES)}개 전부 통과",
              "; ".join(bad[:4]))

        print("\n[5] 실행비트 상실 — exFAT·NTFS 에는 POSIX 권한이 없어요")
        stripped: List[Path] = []
        for p in walk_files(dest):
            if p.is_symlink():
                continue
            try:
                p.chmod(p.stat().st_mode & ~0o111)
                stripped.append(p)
            except OSError:
                pass
        exec_before = [str(e["path"]) for e in man["files"] if e["exec"]]
        print(f"     +x 를 {len(stripped)}개 파일에서 제거 (원래 +x 였던 것: {exec_before})")
        bad2 = run_gates_at(dest, ["audit_brain.py", "test_quest_resilience.py"])
        check(not bad2,
              "실행비트가 전부 없어도 게이트는 인터프리터로 돈다 (exec 비트 비의존)",
              "; ".join(bad2[:3]))
        # manifest 에 기록된 모드로 복원되는가 — 이게 실전 복구 수단이에요
        restored = 0
        for e in man["files"]:
            if not e["exec"]:
                continue
            q = dest / str(e["path"])
            if q.exists():
                q.chmod(q.stat().st_mode | 0o111)
                restored += 1
        ok = all(bool((dest / str(e["path"])).stat().st_mode & 0o111)
                 for e in man["files"] if e["exec"] and (dest / str(e["path"])).exists())
        check(ok and restored == len(exec_before),
              f"manifest 의 모드로 실행비트를 복원할 수 있음 ({restored}/{len(exec_before)})",
              "복원 후에도 +x 가 아닌 파일이 있어요")

        print("\n[6] 빈 드라이브 기동 — models·runtime·state 가 없는 새 외장하드")
        for victim in ("models", "runtime"):
            shutil.rmtree(dest / victim, ignore_errors=True)
        st = dest / "state"
        if st.exists():
            for q in st.iterdir():
                if q.suffix in (".json", ".db", ".db-journal", ".db-wal"):
                    q.unlink()
        probe = (
            "import sys; sys.path.insert(0, '.');"
            "from pathlib import Path;"
            "import launch_brain as L;"
            "root = Path('.').resolve();"
            "s = L.BrainState(root);"
            "eng = s.slm.detect_active_engine();"
            "print('OK', bool(s.soul), eng.get('online'), (root / 'state').exists())"
        )
        cache = tempfile.mkdtemp(prefix="port_probe_")
        try:
            cp = subprocess.run([sys.executable, "-c", probe], capture_output=True,
                                text=True, cwd=str(dest), timeout=300,
                                env=dict(os.environ, PYTHONPYCACHEPREFIX=cache))
        finally:
            shutil.rmtree(cache, ignore_errors=True)
        out = cp.stdout.strip()
        check(cp.returncode == 0 and out.startswith("OK True False"),
              "모델·런타임·학습상태가 없어도 깨어나고 SLM 은 정직하게 dormant 보고",
              out[:120] or cp.stderr.strip()[-200:])

    finally:
        shutil.rmtree(base, ignore_errors=True)


# ── [7] 런처 계약 ─────────────────────────────────────────────────────────
def audit_launchers() -> None:
    print("\n[7] 런처 3종 계약 — 자기 자리에서 경로를 파생하는가")
    sh = BRAIN / "start_mac_linux.sh"
    bat = BRAIN / "start_windows.bat"
    py = BRAIN / "launch_brain.py"
    for p in (sh, bat, py):
        check(p.exists(), f"런처 존재: {p.name}")
    if sh.exists():
        t = sh.read_text(encoding="utf-8", errors="ignore")
        check("SCRIPT_DIR=" in t and 'dirname' in t,
              "start_mac_linux.sh 가 $SCRIPT_DIR 을 자기 위치에서 파생")
        check('OLLAMA_MODELS="$SCRIPT_DIR/models"' in t,
              "start_mac_linux.sh 가 모델을 **드라이브 안** models/ 로 고정(호스트 오염 0)")
        check(not re.search(r"(?<![\w/])/tmp(?![\w])|/home/[a-z_]", t),
              "start_mac_linux.sh 에 호스트 절대경로 없음")
    if bat.exists():
        t = bat.read_text(encoding="utf-8", errors="ignore")
        check("%~dp0" in t, "start_windows.bat 가 %~dp0(자기 자리) 기준")
        check('OLLAMA_MODELS=%~dp0models' in t,
              "start_windows.bat 가 모델을 드라이브 안 models\\ 로 고정")
        check(not re.search(r"[A-Za-z]:\\+Users", t), "start_windows.bat 에 C:\\Users 류 없음")
    if py.exists():
        t = py.read_text(encoding="utf-8", errors="ignore")
        check("Path(__file__).resolve().parent" in t,
              "launch_brain.py 가 BRAIN_ROOT 를 __file__ 에서 파생")
        check(re.search(r'"models"\s*/\s*"\.gitkeep"', t) is not None
              or 'models" / ".gitkeep' in t,
              "launch_brain.py 가 models/ 를 스스로 생성(빈 드라이브 자가치유)")
        check('runtime" / ".gitkeep' in t,
              "launch_brain.py 가 runtime/ 를 스스로 생성(빈 드라이브 자가치유)")


# ── CLI: ship / verify / smoke ────────────────────────────────────────────
def cmd_manifest(out: Path) -> int:
    man = write_manifest(out)
    tc = man["tier_count"]
    print(f"✅ manifest 기록: {out}")
    print(f"   {man['count']}개 · A={tc.get('A', 0)} B={tc.get('B', 0)} C={tc.get('C', 0)}")
    print("   B = 되돌릴 수 없는 사본이에요. 이 목록 없이 옮기면 잃어도 모릅니다.")
    return 0


def cmd_verify(dest: Path, man_path: Optional[Path]) -> int:
    if not dest.exists():
        print(f"❌ 대상이 없어요: {dest}")
        return 1
    if man_path is None:
        man_path = dest / "brain_manifest.json"
        if not man_path.exists():
            print(f"  (대상에 manifest 가 없어요 — "
                  f"\"원본과 같은가\"는 검증할 수 없고 \"자기 일관성\"만 봐요)")
            print("❌ 원본 manifest 없이는 이식 무결성을 증명할 수 없어요")
            return 1
        else:
            man = json.loads(man_path.read_text(encoding="utf-8"))
    else:
        man = json.loads(man_path.read_text(encoding="utf-8"))
    print(f"🔎 검증: {dest}")
    problems = verify_against_manifest(dest, man)
    if problems:
        print(f"❌ 문제 {len(problems)}건")
        for p in problems[:20]:
            print(f"   · {p}")
        return 1
    print("✅ 완전해요 — 빠짐 0 · 손상 0 · 초과 0")
    return 0


def cmd_smoke(dest: Path) -> int:
    if not (dest / "launch_brain.py").exists():
        print(f"❌ 두뇌 뿌리가 아니에요(launch_brain.py 없음): {dest}")
        return 1
    print(f"🔥 스모크: {dest} 에서 오프라인 게이트 {len(OFFLINE_GATES)}개를 돌려요")
    bad = run_gates_at(dest)
    for g in OFFLINE_GATES:
        print(f"   {'❌' if any(g in b for b in bad) else '✅'} {g}")
    if bad:
        print(f"❌ 옮겨진 자리에서 {len(bad)}개 게이트 실패")
        for b in bad:
            print(f"   · {b}")
        return 1
    print("✅ 옮겨진 자리에서 전부 통과 — 그 자리에서 실제로 돌아요")
    return 0


def cmd_ship(dest: Path) -> int:
    print(f"🚚 이식: {BRAIN} → {dest}")
    dest = dest.resolve()
    if dest == BRAIN or BRAIN in dest.parents or dest in BRAIN.parents:
        print("❌ 대상이 원본과 같아요")
        return 1
    if dest.exists():
        print(f"❌ 대상이 비어있지 않아요(덮어쓰지 않음): {dest}")
        return 1
    dest.parent.mkdir(parents=True, exist_ok=True)
    man = build_manifest(BRAIN)
    copy_brain(dest)
    man_path = dest / "brain_manifest.json"
    man_path.write_text(json.dumps(man, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"   목록 기록: {man_path.name} ({man['count']}개)")
    rc = cmd_verify(dest, man_path)
    if rc:
        return rc
    return cmd_smoke(dest)


def main(argv: List[str]) -> int:
    ap = argparse.ArgumentParser(description="외장하드 이식 게이트 · 이식 키트")
    ap.add_argument("--manifest", type=Path, help="이식 목록을 이 파일로 기록")
    ap.add_argument("--verify", type=Path, help="복사본을 manifest 와 대조 검증")
    ap.add_argument("--smoke", type=Path, help="복사본 자리에서 게이트 실행")
    ap.add_argument("--ship", type=Path, help="복사 + manifest + 검증 + 스모크")
    ap.add_argument("--manifest-file", type=Path, default=None,
                    help="--verify 와 함께 쓸 manifest 경로")
    a = ap.parse_args(argv)

    if a.manifest:
        return cmd_manifest(a.manifest)
    if a.ship:
        return cmd_ship(a.ship)
    if a.verify:
        return cmd_verify(a.verify, a.manifest_file)
    if a.smoke:
        return cmd_smoke(a.smoke)

    print("🧳 외장하드 이식 게이트 — 두뇌가 빠지는 것 없이 옮겨가는지 증명")
    print(f"   뿌리: {BRAIN}")
    man = audit_census()
    audit_host_traces()
    audit_fs_limits()
    audit_relocation(man)
    audit_launchers()
    print(f"\n{'=' * 64}")
    total = PASS + FAIL
    if FAIL:
        print(f"❌ PORTABILITY FAILED — {PASS}/{total} (실패 {FAIL})")
        for f in FAILURES:
            print(f"   · {f}")
        print("   이 상태에서 외장하드로 옮기면 기능이 빠지거나 그 자리에서 깨질 수 있어요.")
        return 1
    print(f"✅ PORTABILITY VERIFIED — {PASS}/{total} 통과")
    print("   증명된 것: 낯선 경로에서 게이트 전부 통과 · 실행비트 없어도 동작 ·")
    print("   빈 드라이브에서도 깨어남 · 검사 대상 스크립트의 고정 호스트 경로 0 · 파일명/경로 한계 이내 ·")
    print("   manifest 로 빠짐·손상 0 을 대조.")
    print("   정직 잔여: 실물 exFAT/NTFS 매체와 Windows/macOS 실기는 이 샌드박스에 없어")
    print("   그 *조건*을 재현한 것까지예요. 실제 드라이브에서는 --ship 으로 다시 도세요.")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
