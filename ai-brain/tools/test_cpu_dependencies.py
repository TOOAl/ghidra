#!/usr/bin/env python3
"""Offline-only tests for the optional per-platform CPU dependency bootstrap."""
from __future__ import annotations

import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from brain_engine import cpu_dependencies as deps  # noqa: E402


class FakeEnvironmentBuilder:
    def create(self, env_dir):
        python_dir = Path(env_dir) / "bin"
        python_dir.mkdir(parents=True)
        (python_dir / "python").write_text("fixture interpreter", encoding="utf-8")


class CpuDependencyTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        (self.root / "requirements-cpu.txt").write_text(
            (ROOT / "requirements-cpu.txt").read_text(encoding="utf-8"), encoding="utf-8"
        )
        (self.root / "runtime" / "wheelhouse" / "cpu").mkdir(parents=True)

    def test_offline_command_never_uses_an_index(self):
        command = deps.cpu_pip_command(self.root, python_executable="/env/python", system="Linux")
        self.assertEqual("/env/python", command[0])
        self.assertIn("--no-index", command)
        self.assertIn("--only-binary=:all:", command)
        self.assertIn(str(self.root / "runtime" / "wheelhouse" / "cpu"), command)
        self.assertIn(str(self.root / "requirements-cpu.txt"), command)
        self.assertNotIn("--index-url", command)
        self.assertNotIn(str(self.root / "requirements.txt"), command)

    def test_missing_offline_wheelhouse_fails_before_install(self):
        (self.root / "runtime" / "wheelhouse" / "cpu").rmdir()
        with self.assertRaisesRegex(FileNotFoundError, "offline CPU wheelhouse"):
            deps.cpu_pip_command(self.root, system="Linux")

    def test_network_command_pins_linux_to_cpu_index(self):
        command = deps.cpu_pip_command(
            self.root, allow_network=True, python_executable="/env/python", system="Linux"
        )
        self.assertIn(deps.CPU_TORCH_INDEX, command)
        self.assertIn(deps.PYPI_INDEX, command)
        self.assertNotIn("--no-index", command)

    def test_windows_network_command_uses_cpu_index(self):
        command = deps.cpu_pip_command(self.root, allow_network=True, system="Windows")
        self.assertIn(deps.CPU_TORCH_INDEX, command)
        self.assertIn(deps.PYPI_INDEX, command)

    def test_macos_network_command_does_not_require_gpu_index(self):
        command = deps.cpu_pip_command(self.root, allow_network=True, system="Darwin")
        self.assertIn(deps.PYPI_INDEX, command)
        self.assertNotIn(deps.CPU_TORCH_INDEX, command)

    def test_unsupported_os_is_refused(self):
        with self.assertRaisesRegex(ValueError, "unsupported_operating_system"):
            deps.cpu_pip_command(self.root, system="FixtureOS")

    def test_python_version_window_is_explicit(self):
        with self.assertRaisesRegex(ValueError, "Python_3_11_through_3_15"):
            deps._check_python_version((3, 10, 15))
        with self.assertRaisesRegex(ValueError, "Python_3_11_through_3_15"):
            deps._check_python_version((3, 16, 0))
        deps._check_python_version((3, 11, 0))
        deps._check_python_version((3, 15, 0))

    def test_environment_path_is_scoped_by_platform_arch_and_python(self):
        path = deps.cpu_environment_dir(
            self.root, (3, 12), system="Windows", machine="AMD64"
        )
        self.assertEqual(
            self.root / "runtime" / "venvs" / "windows-amd64-py3.12", path
        )
        path.mkdir(parents=True)
        (path / "Scripts").mkdir()
        python = path / "Scripts" / "python.exe"
        python.write_text("fixture", encoding="utf-8")
        self.assertEqual(
            python, deps.cpu_environment_python(self.root, system="Windows", machine="AMD64")
        )

    def test_environment_lookup_chooses_newest_python(self):
        older = deps.cpu_environment_dir(self.root, (3, 11), "Linux", "x86_64")
        newer = deps.cpu_environment_dir(self.root, (3, 12), "Linux", "x86_64")
        for env in (older, newer):
            (env / "bin").mkdir(parents=True)
            (env / "bin" / "python").write_text("fixture", encoding="utf-8")
        self.assertEqual(
            newer / "bin" / "python",
            deps.cpu_environment_python(self.root, "Linux", "x86_64"),
        )

    def test_cpu_verification_checks_no_cuda_build(self):
        observed = []

        def runner(command, **kwargs):
            observed.append((command, kwargs))
            return subprocess.CompletedProcess(command, 0)

        self.assertTrue(deps.verify_cpu_environment(Path("/venv/python"), runner))
        self.assertIn("torch.version.cuda is None", observed[0][0][-1])
        self.assertIn("torch.cuda.is_available()", observed[0][0][-1])
        self.assertIn("torch.tensor([1]).device.type == 'cpu'", observed[0][0][-1])

    def test_offline_missing_wheelhouse_does_not_create_venv(self):
        (self.root / "runtime" / "wheelhouse" / "cpu").rmdir()
        with patch.object(deps.platform, "system", return_value="Linux"):
            with self.assertRaisesRegex(FileNotFoundError, "offline CPU wheelhouse"):
                deps.prepare_cpu_environment(self.root, allow_network=False)
        self.assertFalse((self.root / "runtime" / "venvs").exists())

    def test_preparation_uses_isolated_venv_and_verifies_cpu_wheels(self):
        calls = []

        def runner(command, **kwargs):
            calls.append((command, kwargs))
            return subprocess.CompletedProcess(command, 0)

        with patch.object(deps.platform, "system", return_value="Linux"):
            code, python = deps.prepare_cpu_environment(
                self.root,
                allow_network=False,
                runner=runner,
                environment_builder=FakeEnvironmentBuilder(),
            )
        self.assertEqual(0, code)
        self.assertEqual(
            self.root / "runtime" / "venvs" / f"linux-{deps.platform.machine().lower()}-py{sys.version_info.major}.{sys.version_info.minor}" / "bin" / "python",
            python,
        )
        self.assertEqual(2, len(calls))
        self.assertEqual("install", calls[0][0][3])
        self.assertEqual("--no-index", calls[0][0][calls[0][0].index("--no-index")])
        self.assertIn("torch.version.cuda is None", calls[1][0][-1])

    def test_failed_install_removes_only_new_environment(self):
        def runner(command, **kwargs):
            return subprocess.CompletedProcess(command, 1)

        with patch.object(deps.platform, "system", return_value="Linux"):
            with self.assertRaisesRegex(RuntimeError, "CPU dependency installation"):
                deps.prepare_cpu_environment(
                    self.root,
                    runner=runner,
                    environment_builder=FakeEnvironmentBuilder(),
                )
        env = deps.cpu_environment_dir(self.root)
        self.assertFalse(env.exists())

    def test_existing_unverified_environment_is_not_overwritten(self):
        env = deps.cpu_environment_dir(self.root)
        (env / "bin").mkdir(parents=True)
        python = env / "bin" / "python"
        python.write_text("do not overwrite", encoding="utf-8")

        def runner(command, **kwargs):
            return subprocess.CompletedProcess(command, 1)

        with patch.object(deps.platform, "system", return_value="Linux"):
            with self.assertRaisesRegex(FileExistsError, "was not changed"):
                deps.prepare_cpu_environment(self.root, runner=runner)
        self.assertEqual("do not overwrite", python.read_text(encoding="utf-8"))

    def test_broken_environment_symlink_is_not_followed_or_removed(self):
        env = deps.cpu_environment_dir(self.root)
        env.parent.mkdir(parents=True, exist_ok=True)
        target = self.root / "external-environment"
        try:
            env.symlink_to(target, target_is_directory=True)
        except (OSError, NotImplementedError):
            self.skipTest("symlink creation unavailable")

        class UnexpectedBuilder:
            called = False

            def create(self, env_dir):
                self.called = True

        builder = UnexpectedBuilder()
        with patch.object(deps.platform, "system", return_value="Linux"):
            with self.assertRaisesRegex(FileExistsError, "CPU environment path exists"):
                deps.prepare_cpu_environment(
                    self.root, environment_builder=builder
                )
        self.assertFalse(builder.called)
        self.assertTrue(env.is_symlink())
        self.assertFalse(target.exists())


if __name__ == "__main__":
    unittest.main()
