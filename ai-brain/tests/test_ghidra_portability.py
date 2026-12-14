"""Isolated path, delivery, and receipt tests for real Ghidra integration.

These tests mock the external JVM/Ghidra process boundary. They prove discovery
and failure handling only; they are not a substitute for a live Ghidra run.
"""

from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
from types import SimpleNamespace

import pytest

from brain_engine import portable_paths, re_analyzer
from brain_engine.ghidra_learning import ghidra_connector, ghidra_headless
from brain_engine.ghidra_learning.ghidra_detector import GhidraDetector
from tools import ghidra_facts_pyghidra


def _make_install(
    root: Path, *, windows: bool = False, executable: bool = True
) -> Path:
    install = root / "ghidra_12.3_PUBLIC"
    support = install / "support"
    support.mkdir(parents=True)
    launcher = support / ("analyzeHeadless.bat" if windows else "analyzeHeadless")
    launcher.write_text(
        "@echo off\r\n" if windows else "#!/bin/sh\nexit 0\n", encoding="utf-8"
    )
    if executable:
        launcher.chmod(launcher.stat().st_mode | 0o111)
    else:
        launcher.chmod(0o644)
    return install


def _receipt(binary: Path) -> dict[str, object]:
    digest = hashlib.sha256(binary.read_bytes()).hexdigest()
    return {
        "backend": "analyzeHeadless",
        "binary": binary.name,
        "source_sha256": digest,
        "source_size": binary.stat().st_size,
        "project_key": "ghidra_pyproj_" + digest[:16],
        "functions": [
            {
                "name": "entry",
                "addr": "00401000",
                "insns": ["00401000:\tRET"],
                "mnemonics": ["RET"],
                "calls": [],
                "refs": [],
                "decompile": "int entry(void) { return 0; }",
                "insns_complete": True,
                "decompile_truncated": False,
            }
        ],
    }


def test_bootstrap_smoke_sample_is_inside_the_transferred_ai_brain_tree():
    brain = Path(__file__).resolve().parents[1]
    fixture = brain / "tests" / "fixtures" / "ghidra_smoke.elf"
    shell_bootstrap = (brain / "tools" / "fetch_ghidra_dist.sh").read_text(
        encoding="utf-8"
    )
    windows_bootstrap = (brain / "tools" / "fetch_ghidra_dist.ps1").read_text(
        encoding="utf-8"
    )
    facts_verifier = (brain / "tools" / "verify_ghidra_facts.py").read_text(
        encoding="utf-8"
    )

    assert fixture.is_file()
    assert fixture.read_bytes()[:4] == bytes((0x7F, 0x45, 0x4C, 0x46))
    assert "tests/fixtures/ghidra_smoke.elf" in shell_bootstrap
    assert "ghidra_smoke.elf" in windows_bootstrap
    assert '"tests" / "fixtures" / "ghidra_smoke.elf"' in facts_verifier
    assert "GhidraDocs" not in shell_bootstrap + windows_bootstrap


def test_ghidra_delivery_verifier_uses_only_synthetic_prose_fixtures():
    brain = Path(__file__).resolve().parents[1]
    source = (brain / "tools" / "verify_ghidra_facts.py").read_text(encoding="utf-8")

    assert "def _synthetic_prose_notes()" in source
    assert "prose = _synthetic_prose_notes()" in source
    assert "FIXTURE.rglob" not in source
    assert 'parent.parent / "vault"' not in source


def test_detector_finds_portable_dist_on_configured_drive(tmp_path, monkeypatch):
    cache = tmp_path / "portable-cache"
    install = _make_install(cache / "ghidra_dist")
    monkeypatch.delenv("GHIDRA_INSTALL_DIR", raising=False)
    monkeypatch.delenv("GHIDRA_HOME", raising=False)
    monkeypatch.setenv("BRAIN_TOOLCHAIN_DIR", str(cache))

    found = GhidraDetector().detect()

    assert found is not None
    assert found.install_dir == install
    assert found.headless_script == install / "support" / "analyzeHeadless"
    assert found.is_usable


def test_frozen_bundle_discovers_toolchain_beside_executable(tmp_path, monkeypatch):
    app_root = tmp_path / "portable-app"
    app_root.mkdir()
    executable = app_root / "AI Brain.exe"
    executable.touch()
    install = _make_install(app_root / ".toolchain" / "ghidra_dist")
    monkeypatch.setattr(portable_paths.sys, "frozen", True, raising=False)
    monkeypatch.setattr(portable_paths.sys, "executable", str(executable))
    monkeypatch.delenv("GHIDRA_INSTALL_DIR", raising=False)
    monkeypatch.delenv("GHIDRA_HOME", raising=False)
    monkeypatch.delenv("BRAIN_TOOLCHAIN_DIR", raising=False)

    found = GhidraDetector().detect()

    assert found is not None
    assert found.install_dir == install
    assert app_root / ".toolchain" in re_analyzer._toolchain_roots()


def test_detector_explicit_install_path_overrides_environment(tmp_path, monkeypatch):
    explicit = _make_install(tmp_path / "chosen")
    _make_install(tmp_path / "environment")
    monkeypatch.setenv(
        "GHIDRA_INSTALL_DIR", str(tmp_path / "environment" / "ghidra_12.3_PUBLIC")
    )

    found = GhidraDetector(install_dir=explicit).detect()

    assert found is not None
    assert found.install_dir == explicit


def test_detector_rejects_non_executable_posix_launcher(tmp_path, monkeypatch):
    install = _make_install(tmp_path, executable=False)
    detector = GhidraDetector()
    detector.system = "linux"
    monkeypatch.setattr("os.access", lambda *_args: False)

    assert detector._try_install_dir(install) is None


def test_detector_accepts_native_windows_batch_launcher(tmp_path):
    install = _make_install(tmp_path, windows=True, executable=False)
    detector = GhidraDetector(install_dir=install)
    detector.system = "windows"

    found = detector.detect()

    assert found is not None
    assert found.headless_script == install / "support" / "analyzeHeadless.bat"


def test_headless_wrapper_honors_explicit_install_dir(tmp_path, monkeypatch):
    install = _make_install(tmp_path / "external-drive")
    temp_root = tmp_path / "temp"
    monkeypatch.setattr(ghidra_headless.tempfile, "gettempdir", lambda: str(temp_root))

    wrapper = ghidra_headless.GhidraHeadlessWrapper(ghidra_install_dir=install)

    assert wrapper.install_dir == install
    assert wrapper.is_available()


def test_python_interpreter_discovery_uses_portable_toolchain_root(
    tmp_path, monkeypatch
):
    cache = tmp_path / "portable-cache"
    interpreter = cache / "jdkenv" / "bin" / "python"
    interpreter.parent.mkdir(parents=True)
    interpreter.write_text("#!/bin/sh\nexit 0\n", encoding="utf-8")
    interpreter.chmod(0o755)
    monkeypatch.setattr(re_analyzer, "_IS_WIN", False)
    monkeypatch.setenv("BRAIN_TOOLCHAIN_DIR", str(cache))
    monkeypatch.delenv("GHIDRA_PYTHON", raising=False)

    assert re_analyzer.ghidra_python() == interpreter


def test_windows_python_interpreter_uses_scripts_layout(tmp_path, monkeypatch):
    cache = tmp_path / "portable-cache"
    interpreter = cache / "jdkenv" / "Scripts" / "python.exe"
    interpreter.parent.mkdir(parents=True)
    interpreter.write_bytes(b"test stub")
    monkeypatch.setattr(re_analyzer, "_IS_WIN", True)
    monkeypatch.setenv("BRAIN_TOOLCHAIN_DIR", str(cache))
    monkeypatch.delenv("GHIDRA_PYTHON", raising=False)

    assert re_analyzer.ghidra_python() == interpreter


def test_self_contained_worker_discovery_uses_drive_local_runtime(
    tmp_path, monkeypatch
):
    cache = tmp_path / "runtime" / "ghidra" / "windows-x86_64"
    worker = cache / "worker" / "ghidra_facts_pyghidra.exe"
    worker.parent.mkdir(parents=True)
    worker.write_bytes(b"frozen worker stub")
    monkeypatch.setattr(re_analyzer, "_IS_WIN", True)
    monkeypatch.setenv("BRAIN_TOOLCHAIN_DIR", str(cache))
    monkeypatch.delenv("GHIDRA_WORKER", raising=False)

    assert re_analyzer.ghidra_worker() == worker
    assert re_analyzer.ghidra_runtime_available()


def test_frozen_worker_runs_without_host_python_or_java(tmp_path, monkeypatch):
    binary = tmp_path / "specimen.elf"
    binary.write_bytes(b"ELF worker fixture")
    install = _make_install(tmp_path / "runtime")
    worker = tmp_path / "worker" / "ghidra_facts_pyghidra"
    worker.parent.mkdir()
    worker.write_text("worker stub", encoding="utf-8")
    facts = _receipt(binary)
    calls: dict[str, object] = {}

    monkeypatch.setattr(
        re_analyzer,
        "ghidra_headless",
        lambda path=None: install / "support" / "analyzeHeadless",
    )
    monkeypatch.setattr(re_analyzer, "ghidra_worker", lambda: worker)
    monkeypatch.setattr(re_analyzer, "ghidra_python", lambda: None)
    monkeypatch.setenv("JAVA_HOME", "/host/jdk")
    monkeypatch.setenv("PYTHONPATH", "/host/python")
    monkeypatch.setenv("JDK_JAVA_OPTIONS", "-Dhost.option=true")
    monkeypatch.setenv("GHIDRA_HOME", "/host/ghidra")
    monkeypatch.setenv("GHIDRA_INSTALL_DIR", "/host/ghidra-install")
    monkeypatch.setenv("GHIDRA_PYTHON", "/host/python")
    monkeypatch.setenv("GHIDRA_WORKER", "/host/worker")
    monkeypatch.setattr(
        re_analyzer,
        "_java_env",
        lambda: (_ for _ in ()).throw(AssertionError("host Java lookup")),
    )

    def fake_run(command, **kwargs):
        calls["command"] = command
        calls["env"] = kwargs["env"]
        Path(command[2]).write_text(json.dumps(facts), encoding="utf-8")
        return SimpleNamespace(returncode=0, stdout="ok", stderr="")

    monkeypatch.setattr(re_analyzer.subprocess, "run", fake_run)
    project_dir = tmp_path / "drive" / "projects"
    result = re_analyzer._analyze_ghidra(binary, 10, project_dir)

    assert result["backend"] == "analyzeHeadless"
    assert calls["command"][0] == str(worker)
    assert calls["command"][1] == str(binary.resolve())
    assert calls["env"]["GHIDRA_INSTALL_DIR"] == str(install)
    assert calls["env"]["AI_BRAIN_GHIDRA_PROJECT_DIR"] == str(project_dir.resolve())
    assert "JAVA_HOME" not in calls["env"]
    assert "PYTHONPATH" not in calls["env"]
    assert "JDK_JAVA_OPTIONS" not in calls["env"]
    assert "GHIDRA_HOME" not in calls["env"]
    assert "GHIDRA_PYTHON" not in calls["env"]
    assert "GHIDRA_WORKER" not in calls["env"]


def test_bundled_worker_health_does_not_require_source_tool_scripts(
    tmp_path, monkeypatch
):
    internal = tmp_path / "_internal"
    module_path = internal / "brain_engine" / "re_analyzer.py"
    module_path.parent.mkdir(parents=True)
    module_path.touch()
    worker = tmp_path / "runtime" / "worker" / "ghidra_facts_pyghidra"
    worker.parent.mkdir(parents=True)
    worker.touch()
    headless = (
        tmp_path
        / "runtime"
        / "ghidra_dist"
        / "ghidra_12.3_PUBLIC"
        / "support"
        / "analyzeHeadless"
    )
    headless.parent.mkdir(parents=True)
    headless.touch()
    decompiler = tmp_path / "runtime" / "decompile"
    decompiler.touch()
    monkeypatch.setattr(re_analyzer, "__file__", str(module_path))
    monkeypatch.setattr(re_analyzer, "ghidra_headless", lambda: headless)
    monkeypatch.setattr(re_analyzer, "_native_decompiler", lambda _headless: decompiler)
    monkeypatch.setattr(re_analyzer, "ghidra_worker", lambda: worker)
    monkeypatch.setattr(re_analyzer, "ghidra_python", lambda: None)
    monkeypatch.setattr(re_analyzer.platform, "system", lambda: "Darwin")
    for name in ("GHIDRA_INSTALL_DIR", "GHIDRA_PYTHON", "GHIDRA_WORKER"):
        monkeypatch.setenv(name, f"/host/{name.lower()}")

    def fake_run(command, **kwargs):
        assert command == [str(worker), "--health"]
        assert "JAVA_HOME" not in kwargs["env"]
        assert "GHIDRA_INSTALL_DIR" not in kwargs["env"]
        assert "GHIDRA_PYTHON" not in kwargs["env"]
        assert "GHIDRA_WORKER" not in kwargs["env"]
        return SimpleNamespace(
            returncode=0,
            stdout=json.dumps({"ok": True, "java_home": "bundled"}),
            stderr="",
        )

    monkeypatch.setattr(re_analyzer.subprocess, "run", fake_run)

    health = re_analyzer.health()

    assert health["tools"]["ok"] is True
    assert health["vendor_wheels"]["ok"] is True
    assert health["all_ok"] is True


def test_frozen_worker_forces_its_bundled_java_runtime(tmp_path, monkeypatch):
    bundled_java = tmp_path / "runtime" / "jre"
    bundled_java.mkdir(parents=True)
    monkeypatch.setenv("JAVA_HOME", "/host/java")
    monkeypatch.setenv("JAVA_TOOL_OPTIONS", "-Dhost.option=true")
    monkeypatch.setenv("PYTHONPATH", "/host/python")
    monkeypatch.setenv("GHIDRA_HOME", "/host/ghidra")

    ghidra_facts_pyghidra._configure_bundled_java(bundled_java, frozen=True)

    assert os.environ["JAVA_HOME"] == str(bundled_java)
    assert "JAVA_TOOL_OPTIONS" not in os.environ
    assert "PYTHONPATH" not in os.environ
    assert "GHIDRA_HOME" not in os.environ


def test_generated_notes_disclose_analysis_and_display_truncation():
    function = {
        "name": "entry",
        "addr": "00401000",
        "insns": [f"004010{i:02x}:\tNOP" for i in range(17)],
        "mnemonics": ["NOP"],
        "calls": [],
        "refs": [],
        "decompile": "\n".join(f"line_{line}" for line in range(30)),
        "insns_complete": False,
        "decompile_truncated": True,
    }

    note = re_analyzer.build_notes(
        {
            "backend": "analyzeHeadless",
            "binary": "specimen.elf",
            "functions": [function],
        }
    )[0]

    assert "analysis-truncated" in note["tags"]
    assert "명령 1개는 노트 표시에서 생략됨" in note["body"]
    assert "64개 상한" in note["body"]
    assert "120줄 상한" in note["body"]
    assert "디컴파일 6줄은 노트 표시에서 생략됨" in note["body"]


def test_vendor_wheel_compatibility_accepts_platform_independent_wheels():
    assert re_analyzer._wheel_compatible_on_host("pyghidra-3.2.0-py3-none-any.whl")
    assert not re_analyzer._wheel_compatible_on_host("not-a-wheel.txt")


def test_decompiler_discovery_never_uses_another_architecture(tmp_path, monkeypatch):
    install = _make_install(tmp_path)
    headless = install / "support" / "analyzeHeadless"
    x64_decompiler = (
        install
        / "Ghidra"
        / "Features"
        / "Decompiler"
        / "os"
        / "linux_x86_64"
        / "decompile"
    )
    x64_decompiler.parent.mkdir(parents=True)
    x64_decompiler.write_text("x64 placeholder", encoding="utf-8")
    x64_decompiler.chmod(0o755)
    monkeypatch.setattr(re_analyzer.platform, "system", lambda: "Linux")
    monkeypatch.setattr(re_analyzer.platform, "machine", lambda: "aarch64")

    assert re_analyzer._native_decompiler(headless) is None


def test_decompiler_discovery_selects_exact_host_architecture(tmp_path, monkeypatch):
    install = _make_install(tmp_path)
    headless = install / "support" / "analyzeHeadless"
    native = (
        install
        / "Ghidra"
        / "Features"
        / "Decompiler"
        / "os"
        / "linux_x86_64"
        / "decompile"
    )
    native.parent.mkdir(parents=True)
    native.write_text("x64 placeholder", encoding="utf-8")
    native.chmod(0o755)
    monkeypatch.setattr(re_analyzer.platform, "system", lambda: "Linux")
    monkeypatch.setattr(re_analyzer.platform, "machine", lambda: "x86_64")
    monkeypatch.setattr("os.access", lambda *_args: True)

    assert re_analyzer._native_decompiler(headless) == native


def test_pyghidra_analysis_propagates_explicit_install_and_validates_receipt(
    tmp_path, monkeypatch
):
    binary = tmp_path / "specimen.elf"
    binary.write_bytes(b"ELF test bytes")
    install = _make_install(tmp_path / "ghidra")
    interpreter = tmp_path / "jdkenv" / "bin" / "python"
    interpreter.parent.mkdir(parents=True)
    interpreter.write_text("python stub", encoding="utf-8")
    facts = _receipt(binary)
    calls: dict[str, object] = {}

    def fake_headless(path=None):
        calls["install"] = path
        return install / "support" / "analyzeHeadless"

    monkeypatch.setattr(re_analyzer, "ghidra_headless", fake_headless)
    monkeypatch.setattr(re_analyzer, "ghidra_python", lambda: interpreter)
    monkeypatch.setattr(re_analyzer, "_java_env", lambda: {})
    scratch = tmp_path / "scratch"
    scratch.mkdir()
    monkeypatch.setattr(re_analyzer.tempfile, "tempdir", str(scratch))

    def fake_run(command, **kwargs):
        calls["command"] = command
        calls["env"] = kwargs["env"]
        Path(command[3]).write_text(json.dumps(facts), encoding="utf-8")
        return SimpleNamespace(returncode=0, stdout="ok", stderr="")

    monkeypatch.setattr(re_analyzer.subprocess, "run", fake_run)
    result = re_analyzer._analyze_ghidra(binary, 10, tmp_path / "projects", install)

    assert result["backend"] == "analyzeHeadless"
    assert result["source_sha256"] == facts["source_sha256"]
    assert result["functions"][0]["name"] == "entry"
    assert calls["install"] == install
    assert calls["env"]["GHIDRA_INSTALL_DIR"] == str(install)
    assert calls["env"]["AI_BRAIN_GHIDRA_PROJECT_DIR"] == str(tmp_path / "projects")


@pytest.mark.parametrize("receipt_kind", ["missing", "wrong_source", "bad_functions"])
def test_pyghidra_rejects_missing_or_invalid_receipts(
    tmp_path, monkeypatch, receipt_kind
):
    binary = tmp_path / "specimen.elf"
    binary.write_bytes(b"ELF test bytes")
    install = _make_install(tmp_path / "ghidra")
    monkeypatch.setattr(
        re_analyzer,
        "ghidra_headless",
        lambda path=None: install / "support" / "analyzeHeadless",
    )
    monkeypatch.setattr(re_analyzer, "ghidra_python", lambda: tmp_path / "python")
    monkeypatch.setattr(re_analyzer, "_java_env", lambda: {})
    scratch = tmp_path / "scratch"
    scratch.mkdir()
    monkeypatch.setattr(re_analyzer.tempfile, "tempdir", str(scratch))
    receipt = _receipt(binary)
    if receipt_kind == "wrong_source":
        receipt["source_sha256"] = "0" * 64
    elif receipt_kind == "bad_functions":
        receipt["functions"] = "not a function list"

    def fake_run(command, **kwargs):
        if receipt_kind != "missing":
            Path(command[3]).write_text(json.dumps(receipt), encoding="utf-8")
        return SimpleNamespace(returncode=0, stdout="ok", stderr="")

    monkeypatch.setattr(re_analyzer.subprocess, "run", fake_run)
    with pytest.raises(RuntimeError):
        re_analyzer._analyze_ghidra(binary, 10, None)


def test_legacy_headless_exit_zero_without_json_is_not_success(tmp_path, monkeypatch):
    install = _make_install(tmp_path / "ghidra")
    binary = tmp_path / "sample.bin"
    binary.write_bytes(b"sample")
    temp_root = tmp_path / "temp"
    monkeypatch.setattr(ghidra_headless.tempfile, "gettempdir", lambda: str(temp_root))
    monkeypatch.setattr(re_analyzer, "ghidra_python", lambda: None)
    wrapper = ghidra_headless.GhidraHeadlessWrapper(ghidra_install_dir=install)
    monkeypatch.setattr(
        ghidra_headless.subprocess,
        "run",
        lambda *args, **kwargs: SimpleNamespace(
            returncode=0, stdout="no receipt", stderr=""
        ),
    )

    result = wrapper._run_ghidra_headless(
        binary, ["full"], tmp_path / "project", "test"
    )

    assert not result.success
    assert result.ghidra_used
    assert "without writing" in (result.error or "")


def test_legacy_headless_accepts_only_a_complete_json_receipt(tmp_path, monkeypatch):
    install = _make_install(tmp_path / "ghidra")
    binary = tmp_path / "sample.bin"
    binary.write_bytes(b"sample")
    temp_root = tmp_path / "temp"
    monkeypatch.setattr(ghidra_headless.tempfile, "gettempdir", lambda: str(temp_root))
    monkeypatch.setattr(re_analyzer, "ghidra_python", lambda: None)
    wrapper = ghidra_headless.GhidraHeadlessWrapper(ghidra_install_dir=install)
    receipt = {
        "program": {"name": binary.name},
        "functions": [{"name": "entry"}],
        "instructions": [{"address": "00401000", "mnemonic": "RET"}],
        "instruction_count": 1,
    }

    def fake_run(command, **kwargs):
        assert kwargs["env"]["GHIDRA_INSTALL_DIR"] == str(install)
        Path(command[7]).write_text(json.dumps(receipt), encoding="utf-8")
        return SimpleNamespace(returncode=0, stdout="ok", stderr="")

    monkeypatch.setattr(ghidra_headless.subprocess, "run", fake_run)
    result = wrapper._run_ghidra_headless(
        binary, ["full"], tmp_path / "project", "test"
    )

    assert result.success and result.ghidra_used
    assert result.details["instruction_count"] == 1


def test_wrapper_routes_ghidra_12_through_shared_pyghidra_path(tmp_path, monkeypatch):
    install = _make_install(tmp_path / "ghidra")
    binary = tmp_path / "sample.elf"
    binary.write_bytes(b"sample")
    interpreter = tmp_path / "jdkenv" / "bin" / "python"
    interpreter.parent.mkdir(parents=True)
    interpreter.write_text("python stub", encoding="utf-8")
    calls: dict[str, object] = {}
    facts = _receipt(binary)
    facts["functions"][0]["calls"] = ["helper"]
    monkeypatch.setattr(re_analyzer, "ghidra_python", lambda: interpreter)

    def fake_analyze(*args, **kwargs):
        calls["kwargs"] = kwargs
        return facts

    monkeypatch.setattr(re_analyzer, "analyze", fake_analyze)
    monkeypatch.setattr(
        ghidra_headless.tempfile, "gettempdir", lambda: str(tmp_path / "temp")
    )
    wrapper = ghidra_headless.GhidraHeadlessWrapper(ghidra_install_dir=install)

    result = wrapper.analyze_binary(binary, project_dir=tmp_path / "project")

    assert result.success and result.ghidra_used
    assert result.details["instruction_count"] == 1
    assert result.details["dataflow"] == [
        {"from": "entry", "to": "helper", "kind": "call"}
    ]
    assert result.confidence == pytest.approx(0.85)
    assert 0.0 <= result.completeness <= 1.0
    assert result.accuracy == pytest.approx(result.confidence * result.completeness)
    assert calls["kwargs"]["ghidra_install_dir"] == install
    assert result.file_hash == facts["source_sha256"]


def test_wrapper_prefer_false_skips_ghidra(tmp_path, monkeypatch):
    install = _make_install(tmp_path / "ghidra")
    binary = tmp_path / "sample.bin"
    binary.write_bytes(b"sample")
    wrapper = ghidra_headless.GhidraHeadlessWrapper(ghidra_install_dir=install)
    fallback = ghidra_headless.GhidraAnalysisResult(
        file_path=str(binary),
        file_hash="fallback-hash",
        success=True,
        analysis_type="disassembly",
    )
    calls: dict[str, object] = {}

    def unexpected_ghidra(*args, **kwargs):
        pytest.fail("prefer_ghidra=False must not launch Ghidra")

    def fake_fallback(path, analysis_types):
        calls["path"] = path
        calls["analysis_types"] = analysis_types
        return fallback

    monkeypatch.setattr(wrapper, "_run_ghidra_headless", unexpected_ghidra)
    monkeypatch.setattr(wrapper, "_run_fallback_analysis", fake_fallback)

    result = wrapper.analyze_binary(
        binary, analysis_types=["disassembly"], prefer_ghidra=False
    )

    assert result is fallback
    assert calls["path"] == binary.resolve()
    assert calls["analysis_types"] == ["disassembly"]


@pytest.mark.parametrize("failure_kind", ["exception", "failed_result"])
def test_wrapper_falls_back_after_ghidra_failure(tmp_path, monkeypatch, failure_kind):
    install = _make_install(tmp_path / "ghidra")
    binary = tmp_path / "sample.bin"
    binary.write_bytes(b"sample")
    wrapper = ghidra_headless.GhidraHeadlessWrapper(ghidra_install_dir=install)
    fallback = ghidra_headless.GhidraAnalysisResult(
        file_path=str(binary),
        file_hash="fallback-hash",
        success=True,
        analysis_type="full",
    )

    def fake_ghidra(*args, **kwargs):
        if failure_kind == "exception":
            raise RuntimeError("JVM startup failed")
        return ghidra_headless.GhidraAnalysisResult(
            file_path=str(binary),
            file_hash="source-hash",
            success=False,
            analysis_type="full",
            error="Ghidra receipt missing",
            ghidra_used=True,
        )

    monkeypatch.setattr(wrapper, "_run_ghidra_headless", fake_ghidra)
    monkeypatch.setattr(wrapper, "_run_fallback_analysis", lambda *_: fallback)

    result = wrapper.analyze_binary(binary)

    assert result is fallback
    expected = (
        "RuntimeError: JVM startup failed"
        if failure_kind == "exception"
        else "Ghidra receipt missing"
    )
    assert result.details["ghidra_fallback_reason"] == expected


@pytest.mark.parametrize(
    "connector_module",
    [ghidra_connector, ghidra_headless],
    ids=["shared-connector", "headless-connector"],
)
@pytest.mark.parametrize("prefer_ghidra", [False, True])
def test_connector_forwards_prefer_ghidra(
    tmp_path, monkeypatch, connector_module, prefer_ghidra
):
    binary = tmp_path / "sample.bin"
    binary.write_bytes(b"sample")
    calls: dict[str, object] = {}
    result = SimpleNamespace(
        file_path=str(binary),
        file_hash="source-hash",
        success=True,
        analysis_type="full",
        confidence=0.5,
        completeness=0.5,
        accuracy=0.25,
        latency_ms=1.0,
        details={},
        error=None,
        ghidra_used=False,
    )

    class RecordingWrapper:
        def analyze_binary(self, **kwargs):
            calls.update(kwargs)
            return result

    wrapper = RecordingWrapper()
    monkeypatch.setattr(connector_module, "GhidraHeadlessWrapper", lambda: wrapper)
    connector = connector_module.GhidraConnector(
        state_dir=tmp_path / "state",
        prefer_ghidra=prefer_ghidra,
    )

    assert connector.analyze_binary(binary) is result
    assert calls["prefer_ghidra"] is prefer_ghidra
    assert connector.get_stats().fallback_uses == 1
