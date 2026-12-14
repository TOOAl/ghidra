#!/usr/bin/env python3
"""Mock-only CPU model selection/start lifecycle; no native inference is run."""
from __future__ import annotations

import json
import os
import shutil
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from brain_engine import cpu_runtime as cpu  # noqa: E402


class FakeProcess:
    def __init__(self, return_code=None):
        self.return_code = return_code
        self.terminated = False
        self.killed = False
        self.waited = False

    def poll(self):
        return self.return_code

    def terminate(self):
        self.terminated = True
        self.return_code = 0

    def kill(self):
        self.killed = True
        self.return_code = -9

    def wait(self, timeout=None):
        self.waited = True
        return self.return_code


class CpuRuntimeTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        (self.root / "runtime").mkdir()
        (self.root / "models").mkdir()
        binary = self.root / "runtime" / ("llama-server.exe" if os.name == "nt" else "llama-server")
        binary.write_bytes(b"fixture-not-executable")
        if os.name != "nt":
            binary.chmod(0o755)
        self.binary = binary

    def model(self, name, size):
        path = self.root / "models" / name
        with path.open("wb") as file:
            file.truncate(size)
        return path

    @staticmethod
    def measured(available):
        return {"status": "measured", "available_gb": available}

    def frozen_external_drive_layout(self):
        data_root = self.root / "external-drive"
        models = data_root / "models"
        models.mkdir(parents=True)
        model = models / "tiny.gguf"
        model.write_bytes(b"fixture-model")

        app_root = data_root / "apps" / "linux-x86_64" / "AI_Brain"
        runtime_dir = app_root / "runtime"
        (runtime_dir / "lib").mkdir(parents=True)
        (runtime_dir / "bin").mkdir()
        (app_root / "_internal").mkdir()
        executable = app_root / ("AI_Brain.exe" if os.name == "nt" else "AI_Brain")
        executable.write_bytes(b"fixture-app")

        server = runtime_dir / (
            "llama-server.exe" if os.name == "nt" else "llama-server"
        )
        server.write_bytes(b"fixture-server")
        if os.name != "nt":
            server.chmod(0o755)
        return data_root, app_root, executable, server, model

    def test_frozen_plan_resolves_server_beside_native_app(self):
        data_root, _app_root, executable, server, model = (
            self.frozen_external_drive_layout()
        )
        with (
            patch.object(cpu.sys, "frozen", True, create=True),
            patch.object(cpu.sys, "executable", str(executable)),
            patch.dict(os.environ, {"AI_BRAIN_RUNTIME_ROOT": ""}),
        ):
            plan = cpu.plan_cpu_runtime(data_root, self.measured(3.0))

        self.assertEqual("candidate_selected", plan["status"])
        self.assertEqual("runtime/" + server.name, plan["binary"])
        self.assertEqual(model.name, plan["selected_model"]["file"])

    def test_frozen_start_uses_app_runtime_and_shared_model_roots(self):
        data_root, app_root, executable, server, model = (
            self.frozen_external_drive_layout()
        )
        process = FakeProcess()
        calls = []

        def fake_popen(command, **kwargs):
            calls.append((command, kwargs))
            return process

        alias = cpu.cpu_model_alias(model.name)
        with (
            patch.object(cpu.sys, "frozen", True, create=True),
            patch.object(cpu.sys, "executable", str(executable)),
            patch.dict(os.environ, {"AI_BRAIN_RUNTIME_ROOT": ""}),
            patch.object(cpu.socket, "create_connection", side_effect=OSError),
        ):
            manager = cpu.CpuModelRuntime(
                data_root,
                memory_reader=lambda: self.measured(3.0),
                popen=fake_popen,
                model_list_reader=lambda: [alias],
                sleep=lambda _: None,
                startup_timeout=1,
            )
            profile_path = manager.start_if_available()

        self.assertIsNotNone(profile_path)
        self.assertEqual("cpu_server_ready", manager.status["status"])
        command, kwargs = calls[0]
        self.assertEqual(str(server), command[0])
        self.assertEqual(str(model), command[command.index("--model") + 1])
        self.assertEqual(str(data_root.resolve()), kwargs["cwd"])
        loader_variable = (
            "PATH"
            if os.name == "nt"
            else "DYLD_LIBRARY_PATH" if sys.platform == "darwin" else "LD_LIBRARY_PATH"
        )
        self.assertEqual(
            str(app_root / "runtime"),
            kwargs["env"][loader_variable].split(os.pathsep)[0],
        )
        self.assertTrue(manager.status["native_engine_started"])
        manager.stop()
        self.assertFalse(profile_path.exists())

    def test_runtime_root_override_is_honored_and_missing_override_fails_closed(self):
        data_root, app_root, _executable, server, model = (
            self.frozen_external_drive_layout()
        )
        with patch.dict(os.environ, {"AI_BRAIN_RUNTIME_ROOT": str(app_root)}):
            plan = cpu.plan_cpu_runtime(data_root, self.measured(3.0))
        self.assertEqual("candidate_selected", plan["status"])
        self.assertEqual("runtime/" + server.name, plan["binary"])
        self.assertEqual(model.name, plan["selected_model"]["file"])

        missing = self.root / "missing-app-runtime"
        with patch.dict(os.environ, {"AI_BRAIN_RUNTIME_ROOT": str(missing)}):
            failed = cpu.plan_cpu_runtime(data_root, self.measured(3.0))
        self.assertEqual("memory_fallback", failed["status"])
        self.assertEqual(
            "cpu_runtime_root_unavailable:FileNotFoundError", failed["reason"]
        )

    def test_symlinked_frozen_runtime_directory_is_not_used(self):
        if os.name == "nt":
            self.skipTest("directory symlink semantics vary on Windows")
        data_root, _app_root, executable, _server, _model = (
            self.frozen_external_drive_layout()
        )
        app_runtime = executable.parent / "runtime"
        outside = self.root / "outside-runtime"
        outside.mkdir()
        (outside / "llama-server").write_bytes(b"fixture-server")
        (outside / "llama-server").chmod(0o755)
        shutil.rmtree(app_runtime)
        try:
            app_runtime.symlink_to(outside, target_is_directory=True)
        except (NotImplementedError, OSError) as exc:
            self.skipTest(f"directory symlinks are unavailable: {exc}")
        with (
            patch.object(cpu.sys, "frozen", True, create=True),
            patch.object(cpu.sys, "executable", str(executable)),
            patch.dict(os.environ, {"AI_BRAIN_RUNTIME_ROOT": ""}),
        ):
            plan = cpu.plan_cpu_runtime(data_root, self.measured(3.0))
        self.assertEqual("memory_fallback", plan["status"])
        self.assertEqual("cpu_llama_server_missing", plan["reason"])

    def test_estimate_rejects_invalid_inputs_and_rounds_up(self):
        self.assertIsNone(cpu.estimate_required_available_gib(0))
        self.assertIsNone(cpu.estimate_required_available_gib(True))
        self.assertIsNone(cpu.estimate_required_available_gib(100, 256))
        self.assertEqual(1.75, cpu.estimate_required_available_gib(1))
        self.assertGreater(
            cpu.estimate_required_available_gib(1024**3, 4096),
            cpu.estimate_required_available_gib(1024**3),
        )

    def test_cpu_threads_respect_affinity_and_upper_bound(self):
        if not hasattr(cpu.os, "sched_getaffinity"):
            self.skipTest("CPU affinity API unavailable")
        with patch.object(cpu.os, "cpu_count", return_value=16), \
             patch.object(cpu.os, "sched_getaffinity", return_value={0, 1}):
            self.assertEqual(2, cpu._cpu_thread_count())
        with patch.object(cpu.os, "cpu_count", return_value=32), \
             patch.object(cpu.os, "sched_getaffinity", return_value=set(range(20))):
            self.assertEqual(8, cpu._cpu_thread_count())

    def test_unknown_or_malformed_memory_falls_back(self):
        model = self.model("tiny.gguf", 1024)
        for memory in (
            {"status": "unknown", "available_gb": 99},
            {"status": "measured", "available_gb": None},
            {"status": "measured", "available_gb": True},
            {"status": "measured", "available_gb": float("nan")},
            {"status": "measured", "available_gb": -1},
        ):
            with self.subTest(memory=memory):
                result = cpu.choose_cpu_model([model], memory)
                self.assertEqual("memory_fallback", result["status"])
                self.assertEqual("memory_unknown", result["reason"])
                self.assertIsNone(result["selected_model"])

    def test_selects_largest_model_that_fits_and_ignores_other_formats(self):
        small = self.model("small.gguf", 1024)
        large = self.model("large.gguf", 2 * 1024**2)
        self.model("large.sbrain", 4 * 1024**2)
        result = cpu.choose_cpu_model(
            [small, large, self.root / "models" / "large.sbrain"], self.measured(2.0)
        )
        self.assertEqual("candidate_selected", result["status"])
        self.assertEqual("large.gguf", result["selected_model"]["file"])
        self.assertFalse(result["runtime_verified"])
        self.assertIn("--n-gpu-layers 0", result["cpu_only_enforced_by"])

    def test_no_model_fit_falls_back(self):
        model = self.model("large.gguf", 1024)
        result = cpu.choose_cpu_model([model], self.measured(1.0))
        self.assertEqual("memory_fallback", result["status"])
        self.assertEqual("memory_below_model_floor", result["reason"])
        self.assertIsNone(result["selected_model"])

    def test_symlink_model_is_not_selected(self):
        target = self.model("target.gguf", 1024)
        link = self.root / "models" / "alias.gguf"
        try:
            link.symlink_to(target)
        except (OSError, NotImplementedError):
            self.skipTest("symlink creation unavailable")
        result = cpu.choose_cpu_model([link], self.measured(5.0))
        self.assertEqual("no_local_gguf_model", result["reason"])

    def test_plan_requires_binary_and_preserves_explicit_profile(self):
        model = self.model("tiny.gguf", 1024)
        self.binary.unlink()
        plan = cpu.plan_cpu_runtime(self.root, self.measured(5.0))
        self.assertEqual("cpu_llama_server_missing", plan["reason"])
        self.assertIsNone(plan["selected_model"])

        if os.name != "nt":
            self.binary.write_bytes(b"fixture")
            self.binary.chmod(0o755)
        else:
            self.binary.write_bytes(b"fixture")
        profile = self.root / "state" / "runtime_profile.json"
        profile.parent.mkdir()
        profile.write_text("not even valid policy", encoding="utf-8")
        plan = cpu.plan_cpu_runtime(self.root, self.measured(5.0))
        self.assertEqual("explicit_profile_preserved", plan["status"])
        self.assertIsNone(plan["selected_model"])
        self.assertTrue(model.is_file())

    def test_start_enforces_cpu_and_temporary_profile_is_post_load_reserve(self):
        model = self.model("tiny model.gguf", 1024)
        process = FakeProcess()
        calls = []

        def fake_popen(command, **kwargs):
            calls.append((command, kwargs))
            return process

        alias = cpu.cpu_model_alias(model.name)
        manager = cpu.CpuModelRuntime(
            self.root,
            memory_reader=lambda: self.measured(3.0),
            popen=fake_popen,
            model_list_reader=lambda: [alias],
            sleep=lambda _: None,
            startup_timeout=1,
        )
        with patch.object(cpu.socket, "create_connection", side_effect=OSError):
            profile_path = manager.start_if_available()
        self.assertIsNotNone(profile_path)
        self.assertTrue(profile_path.is_file())
        profile = json.loads(profile_path.read_text(encoding="utf-8"))
        self.assertEqual("llama_cpp", profile["engine_id"])
        self.assertEqual(alias, profile["model"])
        self.assertEqual(cpu.RAM_FIXED_HEADROOM_GIB, profile["min_available_gib"])
        self.assertEqual("cpu_server_ready", manager.status["status"])
        self.assertEqual(3.0, manager.status["post_load_available_gib"])
        self.assertEqual(cpu.RAM_FIXED_HEADROOM_GIB, manager.status["post_load_reserve_gib"])
        self.assertTrue(manager.status["native_engine_started"])
        self.assertFalse(manager.status["model_request_sent"])
        self.assertFalse(manager.status["inference_verified"])
        command, kwargs = calls[0]
        self.assertIn("--n-gpu-layers", command)
        self.assertEqual("0", command[command.index("--n-gpu-layers") + 1])
        self.assertIn("--alias", command)
        self.assertIn("--model", command)
        self.assertEqual(str(self.root), kwargs["cwd"])
        self.assertEqual(cpu.subprocess.DEVNULL, kwargs["stdout"])

        manager.stop()
        self.assertTrue(process.terminated)
        self.assertTrue(process.waited)
        self.assertFalse(profile_path.exists())
        self.assertFalse(manager.status["native_engine_started"])

    def test_unknown_ram_does_not_spawn(self):
        self.model("tiny.gguf", 1024)
        popen = Mock()
        manager = cpu.CpuModelRuntime(
            self.root,
            memory_reader=lambda: {"status": "unknown", "available_gb": None},
            popen=popen,
        )
        self.assertIsNone(manager.start_if_available())
        popen.assert_not_called()
        self.assertEqual("memory_unknown", manager.status["reason"])

    def test_missing_or_insufficient_model_does_not_spawn(self):
        popen = Mock()
        manager = cpu.CpuModelRuntime(
            self.root, memory_reader=lambda: self.measured(1.0), popen=popen
        )
        self.assertIsNone(manager.start_if_available())
        popen.assert_not_called()
        self.assertEqual("no_local_gguf_model", manager.status["reason"])

        self.model("tiny.gguf", 1024)
        self.assertIsNone(manager.start_if_available())
        popen.assert_not_called()
        self.assertEqual("memory_below_model_floor", manager.status["reason"])

    def test_port_conflict_is_not_adopted_or_stopped(self):
        model = self.model("tiny.gguf", 1024)
        popen = Mock()
        class Occupied:
            def __enter__(self):
                return self
            def __exit__(self, *args):
                return False
        manager = cpu.CpuModelRuntime(
            self.root, memory_reader=lambda: self.measured(3.0), popen=popen
        )
        with patch.object(cpu.socket, "create_connection", return_value=Occupied()):
            self.assertIsNone(manager.start_if_available())
        popen.assert_not_called()
        self.assertEqual("cpu_server_port_in_use", manager.status["reason"])
        self.assertTrue(model.exists())

    def test_post_load_memory_below_reserve_stops_server_before_profile(self):
        self.model("tiny.gguf", 1024)
        process = FakeProcess()
        observations = iter((self.measured(3.0), self.measured(1.0)))
        alias = cpu.cpu_model_alias("tiny.gguf")
        manager = cpu.CpuModelRuntime(
            self.root,
            memory_reader=lambda: next(observations),
            popen=lambda *args, **kwargs: process,
            model_list_reader=lambda: [alias],
            sleep=lambda _: None,
            startup_timeout=1,
        )
        with patch.object(cpu.socket, "create_connection", side_effect=OSError):
            self.assertIsNone(manager.start_if_available())
        self.assertEqual("post_load_memory_below_reserve", manager.status["reason"])
        self.assertEqual(1.0, manager.status["post_load_available_gib"])
        self.assertTrue(process.terminated)
        self.assertIsNone(manager.profile_path)

    def test_post_load_unknown_memory_stops_server_before_profile(self):
        self.model("tiny.gguf", 1024)
        process = FakeProcess()
        observations = iter((self.measured(3.0), {"status": "unknown", "available_gb": None}))
        alias = cpu.cpu_model_alias("tiny.gguf")
        manager = cpu.CpuModelRuntime(
            self.root,
            memory_reader=lambda: next(observations),
            popen=lambda *args, **kwargs: process,
            model_list_reader=lambda: [alias],
            sleep=lambda _: None,
            startup_timeout=1,
        )
        with patch.object(cpu.socket, "create_connection", side_effect=OSError):
            self.assertIsNone(manager.start_if_available())
        self.assertEqual("post_load_memory_unknown", manager.status["reason"])
        self.assertTrue(process.terminated)
        self.assertIsNone(manager.profile_path)

    def test_unexpected_endpoint_model_list_falls_back_and_stops_child(self):
        self.model("tiny.gguf", 1024)
        process = FakeProcess()
        manager = cpu.CpuModelRuntime(
            self.root,
            memory_reader=lambda: self.measured(3.0),
            popen=lambda *args, **kwargs: process,
            model_list_reader=lambda: ["not-the-selected-alias"],
            sleep=lambda _: None,
            startup_timeout=1,
        )
        with patch.object(cpu.socket, "create_connection", side_effect=OSError):
            self.assertIsNone(manager.start_if_available())
        self.assertEqual("unexpected_cpu_server_model_list", manager.status["reason"])
        self.assertTrue(process.terminated)

    def test_popen_failure_falls_back(self):
        self.model("tiny.gguf", 1024)
        manager = cpu.CpuModelRuntime(
            self.root,
            memory_reader=lambda: self.measured(3.0),
            popen=lambda *args, **kwargs: (_ for _ in ()).throw(OSError("fixture")),
        )
        with patch.object(cpu.socket, "create_connection", side_effect=OSError):
            self.assertIsNone(manager.start_if_available())
        self.assertEqual("cpu_server_start_failed:OSError", manager.status["reason"])

    def test_readiness_timeout_falls_back_and_stops_child(self):
        self.model("tiny.gguf", 1024)
        process = FakeProcess()
        now = [0.0]

        def sleep(seconds):
            now[0] += seconds

        manager = cpu.CpuModelRuntime(
            self.root,
            memory_reader=lambda: self.measured(3.0),
            popen=lambda *args, **kwargs: process,
            model_list_reader=lambda: (_ for _ in ()).throw(OSError("not ready")),
            sleep=sleep,
            clock=lambda: now[0],
            startup_timeout=0.5,
        )
        with patch.object(cpu.socket, "create_connection", side_effect=OSError):
            self.assertIsNone(manager.start_if_available())
        self.assertEqual("cpu_server_start_timeout", manager.status["reason"])
        self.assertTrue(process.terminated)

    def test_explicit_profile_never_starts_managed_engine(self):
        self.model("tiny.gguf", 1024)
        profile = self.root / "state" / "runtime_profile.json"
        profile.parent.mkdir()
        profile.write_text("{}", encoding="utf-8")
        popen = Mock()
        manager = cpu.CpuModelRuntime(
            self.root, memory_reader=lambda: self.measured(5.0), popen=popen
        )
        self.assertIsNone(manager.start_if_available())
        popen.assert_not_called()
        self.assertEqual("explicit_profile_preserved", manager.status["status"])

    def test_broken_explicit_profile_symlink_blocks_managed_start(self):
        profile = self.root / "state" / "runtime_profile.json"
        profile.parent.mkdir()
        try:
            profile.symlink_to(self.root / "missing-profile.json")
        except (OSError, NotImplementedError):
            self.skipTest("symlink creation unavailable")
        self.assertTrue(cpu.has_explicit_runtime_profile(self.root))
        self.assertEqual(
            "explicit_profile_preserved",
            cpu.plan_cpu_runtime(self.root, self.measured(5.0))["status"],
        )
        popen = Mock()
        manager = cpu.CpuModelRuntime(
            self.root, memory_reader=lambda: self.measured(5.0), popen=popen
        )
        self.assertIsNone(manager.start_if_available())
        popen.assert_not_called()


if __name__ == "__main__":
    unittest.main()
