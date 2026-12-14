"""🚚 Stage L — end-to-end verification of a delivered Ghidra distribution.

Run AFTER tools/fetch_ghidra_dist.sh has unpacked a dist and its smoke test has
written /tmp/brain_facts.json through ghidra_facts_pyghidra.py (PyGhidra,
in-process — Ghidra 12 has no Jython and no javac is available).  This script then
proves, with numbers, that the REAL Ghidra (not objdump) now feeds the machine
channel without touching the prose channel:

  1. the facts file is genuine Ghidra output (functions, mnemonics, calls)
  2. the decompiler actually produced C (the thing objdump can never give)
  3. the facts become `kind: code` memories that survive a vault round-trip
  4. training them beside a fixed synthetic prose fixture leaves prose behavior
     unchanged within the same run (vocabulary, orphan set, pair-similarity ranking)
  5. the machine channel's blind spots are structural facts from the call graph

Exit code 0 = the delivery is real and safe to teach from.
"""

from __future__ import annotations

import hashlib
import json
import shutil
import sys
import tempfile
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
TOOLS_DIR = Path(__file__).resolve().parent
if str(TOOLS_DIR) not in sys.path:
    sys.path.insert(0, str(TOOLS_DIR))
from console_encoding import configure_console_encoding  # noqa: E402

_VERIFY_TMP = tempfile.TemporaryDirectory(prefix="ai-brain-verify-ghidra-")
# A unique scratch root avoids deleting artifacts from another verification run.
_TMP = Path(_VERIFY_TMP.name)

from brain_engine import re_analyzer  # noqa: E402
from brain_engine.semantic_memory import (  # noqa: E402
    CODE_KIND,
    PROSE_KIND,
    CorpusChannels,
    note_kind,
)
from brain_engine.wiki_gardener import WikiGardener  # noqa: E402

# 공유 가변 경로를 믿지 않아요: verify 는 검증용 팩트를 **스스로 뽑아요**
# (마지막 ingest/craft 가 /tmp/brain_facts.json 을 덮어쓴 사고 실측).
FACTS = _TMP / "verify_facts.json"
SAMPLE = (
    Path(__file__).resolve().parent.parent / "tests" / "fixtures" / "ghidra_smoke.elf"
)
# This isolated scratch vault contains only the synthetic Ghidra/code notes.
SCRATCH = _TMP / "l_ghidra_vault"
STATE = _TMP / "l_ghidra_state"

ok = True


def _synthetic_prose_notes() -> list[dict[str, Any]]:
    """Return deterministic public test prose, never reading a user's vault."""
    fixtures = (
        {
            "slug": "fixture-skill-cartridge",
            "title": "스킬 카트리지",
            "tags": ["plugin", "cartridge", "software", "extension"],
            "summary": (
                "Plugin cartridge package and software extension modules install "
                "into a tool."
            ),
            "body": (
                "A cartridge packages reusable plugin tools and software modules. "
                "The extension manager loads each plugin package and "
                "installs the cartridge."
            ),
        },
        {
            "slug": "fixture-plugin-installation",
            "title": "플러그인 설치 가이드",
            "tags": ["plugin", "cartridge", "software", "extension"],
            "summary": (
                "Plugin installation loads a cartridge package and reusable "
                "software extension."
            ),
            "body": (
                "The extension manager installs plugin cartridges. Software tools "
                "load each reusable extension module from the package."
            ),
        },
        {
            "slug": "fixture-star-chart",
            "title": "성좌 원탁 담론",
            "tags": ["astronomy", "constellation", "star", "telescope"],
            "summary": (
                "Astronomy studies stars, constellations, planets and telescope "
                "observations."
            ),
            "body": (
                "A star chart maps constellations in the night sky. Astronomers "
                "observe stellar positions, planets and distant galaxies "
                "with a telescope."
            ),
        },
        {
            "slug": "fixture-constellation-atlas",
            "title": "별자리 관측 지도",
            "tags": ["astronomy", "constellation", "star", "telescope"],
            "summary": "A constellation atlas maps stars for astronomy observations.",
            "body": (
                "The telescope reveals stellar positions and constellations. "
                "Astronomers compare each star chart with the night sky "
                "and planetary orbit."
            ),
        },
        {
            "slug": "fixture-llm-wiki",
            "title": "LLM 위키",
            "tags": ["language-model", "transformer", "tokenizer", "inference"],
            "summary": (
                "A large language model uses transformer layers and tokenization "
                "for text inference."
            ),
            "body": (
                "LLM inference processes language tokens through "
                "transformer attention. "
                "A tokenizer maps text vocabulary to model input and output."
            ),
        },
        {
            "slug": "fixture-transformer-notes",
            "title": "트랜스포머 언어 모델 메모",
            "tags": ["language-model", "transformer", "tokenizer", "inference"],
            "summary": (
                "Transformer language models perform text inference using tokenizers "
                "and attention."
            ),
            "body": (
                "The model converts language text into tokens. Transformer layers "
                "compute attention, and the tokenizer decodes generated "
                "output from model inference."
            ),
        },
        {
            "slug": "fixture-pufferfish",
            "title": "복어",
            "tags": ["marine", "fish", "ocean", "biology"],
            "summary": (
                "Pufferfish are marine fish with distinctive biology "
                "and defensive toxins."
            ),
            "body": (
                "Pufferfish live in the ocean and inflate their bodies. Marine biology "
                "studies fish species, toxic defenses and reef habitats."
            ),
        },
        {
            "slug": "fixture-marine-life",
            "title": "해양 어류 생태",
            "tags": ["marine", "fish", "ocean", "biology"],
            "summary": (
                "Marine biology examines ocean fish, reef habitats and aquatic species."
            ),
            "body": (
                "Ocean ecology studies marine fish populations, reef habitats and "
                "pufferfish behavior. Aquatic biologists survey species "
                "in coastal waters."
            ),
        },
    )
    return [{**fixture, "kind": PROSE_KIND} for fixture in fixtures]


def check(label: str, cond: bool, detail: str = "") -> None:
    global ok
    ok = ok and bool(cond)
    print(f"  {'✅' if cond else '❌'} {label} {detail}")


def main() -> int:
    import subprocess

    configure_console_encoding()
    headless = re_analyzer.ghidra_headless()
    if not headless or not SAMPLE.exists():
        print("❌ dist 또는 표본이 없어요 — fetch_ghidra_dist.sh 를 먼저.")
        return 3
    env = re_analyzer._java_env()
    env["GHIDRA_INSTALL_DIR"] = str(headless.parent.parent)
    env["AI_BRAIN_GHIDRA_PROJECT_DIR"] = str(_TMP / "ghidra_projects")
    tool = Path(__file__).resolve().parent / "ghidra_facts_pyghidra.py"
    proc = subprocess.run(
        [sys.executable, str(tool), str(SAMPLE), str(FACTS), "400"],
        capture_output=True,
        text=True,
        timeout=1200,
        check=False,
        env=env,
    )
    if proc.returncode != 0 or not FACTS.is_file():
        tail = ((proc.stderr or "") + (proc.stdout or "")).strip()[-600:]
        print(f"❌ 팩트 자가 추출 실패 (rc={proc.returncode}):", tail)
        return 3
    try:
        raw = json.loads(FACTS.read_text(encoding="utf-8"))
    except (OSError, UnicodeError, json.JSONDecodeError) as exc:
        print(f"❌ 사실 파일 JSON 읽기 실패 ({type(exc).__name__})")
        return 3
    sample_hash = hashlib.sha256(SAMPLE.read_bytes()).hexdigest()
    if (
        not isinstance(raw, dict)
        or raw.get("backend") != "analyzeHeadless"
        or raw.get("binary") != SAMPLE.name
        or raw.get("source_sha256") != sample_hash
        or raw.get("source_size") != SAMPLE.stat().st_size
        or raw.get("project_key") != "ghidra_pyproj_" + sample_hash[:16]
        or not isinstance(raw.get("functions"), list)
    ):
        print("❌ 사실 파일 receipt 가 표본/추출 백엔드와 일치하지 않아요.")
        return 3
    funcs = raw["functions"]
    if not all(isinstance(function, dict) for function in funcs):
        print("❌ 사실 파일 functions 목록에 잘못된 항목이 있어요.")
        return 3
    print(f"── 1) Ghidra 사실 파일: {raw.get('binary')} · 함수 {len(funcs)}개 ──")
    check("함수 존재", len(funcs) > 0, f"= {len(funcs)}")
    check("니모닉 존재", all(f.get("mnemonics") for f in funcs[:20]))
    dec = [f for f in funcs if (f.get("decompile") or "").strip()]
    print("── 2) 디컴파일러(objdump는 결코 못 주는 것) ──")
    check("디컴파일된 C 존재", len(dec) > 0, f"= {len(dec)}개 함수")
    if not dec:
        diagnostics = raw.get("decompile_errors")
        if isinstance(diagnostics, list):
            for diagnostic in diagnostics[:5]:
                if isinstance(diagnostic, dict):
                    print("     decompiler:", json.dumps(diagnostic, ensure_ascii=False))
    if dec:
        first = dec[0]["decompile"].strip().splitlines()
        print("     예:", first[0][:80] if first else "-")
    print("── 3) 사실 → 기계 기억 → vault 왕복 ──")
    notes = re_analyzer.build_notes(
        {
            "backend": raw.get("backend", "analyzeHeadless"),
            "binary": raw.get("binary", "ghidra"),
            "functions": funcs,
        }
    )
    check(
        "kind=code 부여",
        all(note_kind(note) == CODE_KIND for note in notes),
        f"{len(notes)}장",
    )
    shutil.rmtree(SCRATCH, ignore_errors=True)
    (SCRATCH / "30_Ghidra").mkdir(parents=True, exist_ok=True)
    paths = re_analyzer.write_code_notes(SCRATCH, notes)

    class _Stub:
        vault_dir = SCRATCH

    back = [WikiGardener._parse_markdown(_Stub(), p) for p in paths]
    check(
        "왕복 후 kind 보존",
        all(note_kind(n) == CODE_KIND for n in back),
        f"{sum(1 for n in back if note_kind(n) == CODE_KIND)}/{len(back)}",
    )
    edges = re_analyzer.call_edges(back)
    print("── 4) 합성 산문 픽스처 불변(Stage L 불변식) ──")
    prose = _synthetic_prose_notes()
    # 같은 고정 fixture로 산문만 훈련한 채널과 산문+기계 노트 채널을
    # 비교해요. 실제 vault나 사용자 데이터는 읽지 않습니다.
    STATE2 = _TMP / "l_ghidra_state_base"
    shutil.rmtree(STATE, ignore_errors=True)
    shutil.rmtree(STATE2, ignore_errors=True)
    base = CorpusChannels(STATE2)
    st0 = base.train(prose)
    ch = CorpusChannels(STATE)
    st = ch.train(prose + back)
    pro0 = (st0.get("channels") or {}).get("prose") or {}
    pro = (st.get("channels") or {}).get("prose") or {}
    check(
        "산문 어휘: 코드 수유 전후 동일",
        pro0.get("vocab_size") == pro.get("vocab_size"),
        f"= {pro0.get('vocab_size')} vs {pro.get('vocab_size')}",
    )
    orp0 = [g["slug"] for g in base.orphans(prose, cos_min=0.45, top_k=99)]
    orp = [
        g["slug"]
        for g in ch.orphans(prose + back, cos_min=0.45, top_k=99)
        if note_kind(next(n for n in prose + back if n["slug"] == g["slug"]))
        == PROSE_KIND
    ]
    check(
        "산문 구멍 목록: 코드 수유 전후 동일",
        orp0 == orp,
        f"= {len(orp)}장 {orp if len(orp) <= 5 else ''}",
    )

    def byt(ns, k):
        return next(n for n in ns if k in n["title"])

    a1 = base.pair_similarity(byt(prose, "스킬 카트리지"), byt(prose, "성좌 원탁 담론"))
    a2 = base.pair_similarity(byt(prose, "LLM 위키"), byt(prose, "복어"))
    n1 = ch.pair_similarity(byt(prose, "스킬 카트리지"), byt(prose, "성좌 원탁 담론"))
    n2 = ch.pair_similarity(byt(prose, "LLM 위키"), byt(prose, "복어"))
    check(
        "산문 쌍 코사인: 코드 수유 전후 동일",
        abs(a1 - n1) < 1e-9 and abs(a2 - n2) < 1e-9,
        f"= {round(n1, 3)}/{round(n2, 3)} (전 {round(a1, 3)}/{round(a2, 3)})",
    )

    # 음성 쌍의 절대 cosine 값은 산문 코퍼스가 진화하면 함께 움직여요.
    # 고정 임계값 대신 각 노트의 최근린보다 낮은지 같은 런 안에서 검사해요.
    def _nn(chan: Any, notes: Any, target: Any) -> float:
        return max(
            (
                chan.pair_similarity(target, o)
                for o in notes
                if o["slug"] != target["slug"]
            ),
            default=0.0,
        )

    t1 = byt(prose, "스킬 카트리지")
    t2 = byt(prose, "LLM 위키")
    nn1, nn2 = _nn(ch, prose, t1), _nn(ch, prose, t2)
    check(
        "비관련 산문 쌍이 각 노트의 최근린보다 낮음(상대 판별력)",
        n1 < nn1 and n2 < nn2,
        f"n1={round(n1, 3)} vs nn1={round(nn1, 3)} · "
        f"n2={round(n2, 3)} vs nn2={round(nn2, 3)}",
    )
    print("── 5) 기계 채널의 구조적 구멍 ──")
    cg = ch.code_orphans(prose + back)
    check(
        "구조적 구멍 보고",
        isinstance(cg, list) and all("in_edges" in g for g in cg),
        f"= {len(cg)}개 · 간선 {len(edges)}개",
    )
    print("\n" + ("✅ GHIDRA DELIVERY END-TO-END PASSED" if ok else "❌ FAILED"))
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
