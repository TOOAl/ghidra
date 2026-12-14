"""The Ghidra smoke verifier must run without reading a user's private vault."""

from __future__ import annotations

import hashlib
import json
import subprocess
from pathlib import Path
from types import SimpleNamespace

from tools import verify_ghidra_facts as verifier


def test_verifier_uses_only_synthetic_prose_and_is_vault_independent(monkeypatch):
    sample = verifier.SAMPLE
    source_hash = hashlib.sha256(sample.read_bytes()).hexdigest()
    function = {
        "name": "entry",
        "addr": "00400000",
        "insns": ["00400000:\tRET"],
        "mnemonics": ["RET"],
        "calls": [],
        "refs": [],
        "decompile": "int entry(void) { return 0; }",
        "insns_complete": True,
        "decompile_truncated": False,
    }

    monkeypatch.setattr(
        verifier.re_analyzer,
        "ghidra_headless",
        lambda: Path("/fake/ghidra/support/analyzeHeadless"),
    )
    monkeypatch.setattr(verifier.re_analyzer, "_java_env", lambda: {})

    def fake_run(command, **_kwargs):
        facts_path = Path(command[3])
        facts_path.write_text(
            json.dumps(
                {
                    "backend": "analyzeHeadless",
                    "binary": sample.name,
                    "source_sha256": source_hash,
                    "source_size": sample.stat().st_size,
                    "project_key": "ghidra_pyproj_" + source_hash[:16],
                    "functions": [function],
                }
            ),
            encoding="utf-8",
        )
        return SimpleNamespace(returncode=0, stdout="", stderr="")

    monkeypatch.setattr(subprocess, "run", fake_run)

    assert verifier.main() == 0
