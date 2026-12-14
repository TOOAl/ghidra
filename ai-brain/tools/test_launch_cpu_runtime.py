#!/usr/bin/env python3
"""Launcher integration contract for managed CPU startup and memory fallback."""
from __future__ import annotations

import sys
import tempfile
import threading
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import launch_brain  # noqa: E402


class LaunchCpuRuntimeTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)

    def test_explicit_profile_prevents_manager_creation(self):
        profile = self.root / "state" / "runtime_profile.json"
        profile.parent.mkdir()
        profile.write_text("{}", encoding="utf-8")
        expected = {"status": "explicit_profile_preserved", "native_engine_started": False}
        with patch("brain_engine.cpu_runtime.plan_cpu_runtime", return_value=expected), \
             patch("brain_engine.cpu_runtime.CpuModelRuntime") as manager_type:
            manager, runtime_profile, status = launch_brain._prepare_cpu_runtime(self.root)
        manager_type.assert_not_called()
        self.assertIsNone(manager)
        self.assertIsNone(runtime_profile)
        self.assertEqual(expected, status)

    def test_broken_profile_symlink_prevents_manager_creation(self):
        profile = self.root / "state" / "runtime_profile.json"
        profile.parent.mkdir()
        try:
            profile.symlink_to(self.root / "missing-profile.json")
        except (OSError, NotImplementedError):
            self.skipTest("symlink creation unavailable")
        expected = {"status": "explicit_profile_preserved", "native_engine_started": False}
        with patch("brain_engine.cpu_runtime.plan_cpu_runtime", return_value=expected), \
             patch("brain_engine.cpu_runtime.CpuModelRuntime") as manager_type:
            manager, runtime_profile, status = launch_brain._prepare_cpu_runtime(self.root)
        manager_type.assert_not_called()
        self.assertIsNone(manager)
        self.assertIsNone(runtime_profile)
        self.assertEqual(expected, status)

    def test_ready_manager_profile_is_returned_for_bridge(self):
        profile = self.root / "runtime" / "session-profile.json"
        profile.parent.mkdir()
        profile.write_text("{}", encoding="utf-8")
        instance = Mock()
        instance.start_if_available.return_value = profile
        instance.status = {
            "status": "cpu_server_ready",
            "native_engine_started": True,
            "model_request_sent": False,
            "inference_verified": False,
        }
        with patch("brain_engine.cpu_runtime.CpuModelRuntime", return_value=instance) as manager_type:
            manager, runtime_profile, status = launch_brain._prepare_cpu_runtime(self.root)
        manager_type.assert_called_once_with(self.root)
        self.assertIs(instance, manager)
        self.assertEqual(profile, runtime_profile)
        self.assertEqual("cpu_server_ready", status["status"])
        self.assertFalse(status["inference_verified"])

    def test_manager_failure_is_reported_as_memory_mode(self):
        instance = Mock()
        instance.start_if_available.side_effect = OSError("fixture")
        with patch("brain_engine.cpu_runtime.CpuModelRuntime", return_value=instance):
            manager, runtime_profile, status = launch_brain._prepare_cpu_runtime(self.root)
        instance.stop.assert_called_once_with()
        self.assertIsNone(manager)
        self.assertIsNone(runtime_profile)
        self.assertEqual("memory_fallback", status["status"])
        self.assertEqual("cpu_runtime_initialization_failed:OSError", status["reason"])
        self.assertFalse(status["native_engine_started"])
        self.assertFalse(status["model_request_sent"])
        self.assertFalse(status["inference_verified"])

    def test_constructor_failure_is_reported_as_memory_mode(self):
        with patch("brain_engine.cpu_runtime.CpuModelRuntime", side_effect=RuntimeError("fixture")):
            manager, runtime_profile, status = launch_brain._prepare_cpu_runtime(self.root)
        self.assertIsNone(manager)
        self.assertIsNone(runtime_profile)
        self.assertEqual("memory_fallback", status["status"])
        self.assertEqual("cpu_runtime_initialization_failed:RuntimeError", status["reason"])

    def test_runtime_resource_block_stops_owned_process_and_updates_status(self):
        state = object.__new__(launch_brain.BrainState)
        manager = Mock()
        manager.status = {"status": "stopped", "native_engine_started": False}
        state.root = self.root
        state._cpu_runtime_lock = threading.Lock()
        state.cpu_runtime_manager = manager
        state.cpu_runtime_status = {"status": "cpu_server_ready"}
        state.slm = SimpleNamespace(profile_path=Path("/temporary/profile.json"))

        state._stop_managed_cpu_runtime("memory_below_profile_floor")

        manager.stop.assert_called_once_with()
        self.assertIsNone(state.cpu_runtime_manager)
        self.assertEqual(
            self.root / "state" / "runtime_profile.json", state.slm.profile_path
        )
        self.assertEqual("memory_fallback", state.cpu_runtime_status["status"])
        self.assertEqual(
            "managed_cpu_runtime_blocked:memory_below_profile_floor",
            state.cpu_runtime_status["reason"],
        )
        self.assertFalse(state.cpu_runtime_status["native_engine_started"])


if __name__ == "__main__":
    unittest.main()
