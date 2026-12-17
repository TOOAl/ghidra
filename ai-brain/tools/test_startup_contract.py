#!/usr/bin/env python3
"""Entry-point contracts for offline, in-process model startup and drive launchers."""
from __future__ import annotations

import contextlib
import hashlib
import io
import json
import os
import shutil
import subprocess
import sys
import tarfile
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import run_brain  # noqa: E402 - add the project root before importing the entry point


class StartupTests(unittest.TestCase):
    @staticmethod
    def report(candidate=False):
        return {
            "request_candidate": candidate,
            "cpu_start_candidate": False,
            "cpu_runtime_plan": {"status": "memory_fallback"},
            "execution_mode": "in_process",
            "separate_model_server_required": False,
            "network_required": False,
            "native_engine_started": False,
            "model_request_sent": False,
            "inference_verified": False,
            "probes": [],
        }

    def test_blocked_local_preflight_returns_two_without_starting_ui(self):
        with (
            patch.object(run_brain, "runtime_report", return_value=self.report()),
            patch.object(run_brain.subprocess, "call") as call,
            contextlib.redirect_stdout(io.StringIO()) as out,
        ):
            self.assertEqual(2, run_brain.main(["--check-runtime"]))
        call.assert_not_called()
        payload = json.loads(out.getvalue())
        self.assertFalse(payload["native_engine_started"])
        self.assertFalse(payload["model_request_sent"])

    def test_model_candidate_preflight_does_not_start_model_or_ui(self):
        with (
            patch.object(run_brain, "runtime_report", return_value=self.report(True)),
            patch.object(run_brain.subprocess, "call") as call,
            contextlib.redirect_stdout(io.StringIO()),
        ):
            self.assertEqual(0, run_brain.main(["--check-runtime"]))
        call.assert_not_called()

    def test_runtime_report_uses_local_files_without_server_probes(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            with (
                patch(
                    "brain_engine.slm_bridge._http_get_json",
                    side_effect=AssertionError("normal startup must not probe a server"),
                ),
                patch.dict(os.environ, {"OLLAMA_MODELS": "/user/model-store"}),
            ):
                report = run_brain.runtime_report(root)
                self.assertEqual("/user/model-store", os.environ["OLLAMA_MODELS"])

        self.assertEqual(str(root), report["root"])
        self.assertEqual("in_process", report["execution_mode"])
        self.assertFalse(report["separate_model_server_required"])
        self.assertFalse(report["network_required"])
        self.assertFalse(report["native_engine_started"])
        self.assertFalse(report["model_request_sent"])
        self.assertFalse(report["inference_verified"])
        self.assertEqual([], report["probes"])
        self.assertEqual("memory_fallback", report["cpu_runtime_plan"]["status"])

    def test_check_runtime_does_not_create_model_server_environment_defaults(self):
        with (
            patch.object(run_brain, "runtime_report", return_value=self.report()),
            patch.dict(os.environ, {}, clear=False),
            contextlib.redirect_stdout(io.StringIO()),
        ):
            os.environ.pop("OLLAMA_MODELS", None)
            self.assertEqual(2, run_brain.main(["--check-runtime"]))
            self.assertNotIn("OLLAMA_MODELS", os.environ)

    def test_source_startup_runs_shared_ui_without_shell_command(self):
        with (
            patch.object(run_brain, "runtime_report", return_value=self.report()),
            patch.object(run_brain.subprocess, "call", return_value=7) as call,
            contextlib.redirect_stdout(io.StringIO()),
        ):
            self.assertEqual(7, run_brain.main(["--host", "127.0.0.1", "--port", "8766"]))
        args = call.call_args.args[0]
        self.assertEqual(sys.executable, args[0])
        self.assertEqual("launch_brain.py", Path(args[1]).name)
        self.assertEqual(["--host", "127.0.0.1", "--port", "8766"], args[2:])
        self.assertNotIn("shell", call.call_args.kwargs)

    def test_invalid_port_stops_before_local_discovery(self):
        with patch.object(run_brain, "runtime_report") as probe, contextlib.redirect_stderr(io.StringIO()):
            with self.assertRaises(SystemExit):
                run_brain.main(["--port", "0"])
        probe.assert_not_called()

    def test_public_launchers_prefer_frozen_native_apps_and_never_require_a_model_server(self):
        posix = (ROOT / "start_mac_linux.sh").read_text(encoding="utf-8")
        windows = (ROOT / "start_windows.bat").read_text(encoding="utf-8")
        posix_alias = (ROOT / "start_brain.sh").read_text(encoding="utf-8")
        windows_alias = (ROOT / "start_brain.bat").read_text(encoding="utf-8")

        self.assertIn('OFFLINE_APP_DIR="$SCRIPT_DIR/apps/$PLATFORM_TAG/AI_Brain"', posix)
        self.assertIn('OFFLINE_APP="$OFFLINE_APP_DIR/AI_Brain"', posix)
        self.assertLess(posix.index("OFFLINE_APP="), posix.index("PY_EXE=\"\""))
        self.assertIn('set "OFFLINE_APP_DIR=%~dp0apps\\windows-x86_64\\AI_Brain"', windows)
        self.assertIn('set "OFFLINE_APP=%OFFLINE_APP_DIR%\\AI_Brain.exe"', windows)
        self.assertEqual(2, windows.count("call :start_browser_monitor"))
        self.assertIn(":start_browser_monitor", windows)
        browser_monitor = windows.split(":start_browser_monitor", 1)[1]
        self.assertIn('start "" /b powershell.exe', browser_monitor)
        self.assertIn("$health = 'http://127.0.0.1:8765/api/evo/heartbeat'", browser_monitor)
        self.assertIn("$url = 'http://127.0.0.1:8765/'", browser_monitor)
        self.assertNotIn("https://", browser_monitor)
        self.assertIn("Invoke-RestMethod -Uri $health", browser_monitor)
        self.assertIn("$ready.pool_size", browser_monitor)
        self.assertIn("$ready.stop_requested", browser_monitor)
        self.assertLess(browser_monitor.index("Invoke-RestMethod"), browser_monitor.index("Start-Process $url"))
        self.assertIn("Start-Sleep -Milliseconds 500", browser_monitor)
        self.assertIn("AI_BRAIN_DISABLE_AUTO_BROWSER", browser_monitor)
        frozen_launch = windows.split("\n:run_frozen_app\n", 1)[1].split(
            "\n:try_cpu_environment\n", 1
        )[0]
        self.assertIn("call :start_browser_monitor", frozen_launch)
        source_launch = windows.split("\n:source_runtime\n", 1)[1]
        self.assertLess(
            source_launch.index("call :start_browser_monitor"),
            source_launch.index('"%PY_EXE%"'),
        )
        self.assertIn(":run_frozen_app", windows)
        self.assertLess(windows.index("OFFLINE_APP="), windows.index(":source_runtime"))
        self.assertNotIn("OLLAMA_MODELS", posix)
        self.assertNotIn("OLLAMA_MODELS", windows)
        self.assertNotIn("llama-server", posix.lower())
        self.assertNotIn("llama-server", windows.lower())
        self.assertIn('export AI_BRAIN_DATA_ROOT="$SCRIPT_DIR"', posix)
        self.assertIn('set "AI_BRAIN_DATA_ROOT=%~dp0"', windows)
        self.assertIn('exec sh "$OFFLINE_LAUNCHER" "$@"', posix)
        self.assertIn('call "%OFFLINE_APP_DIR%\\start_brain.bat" %*', windows)
        self.assertIn("start_mac_linux.sh", posix_alias)
        self.assertIn('"$@"', posix_alias)
        self.assertIn("start_windows.bat", windows_alias)
        self.assertIn("%*", windows_alias)
        self.assertIn("exit /b %errorlevel%", windows_alias)
        self.assertNotIn("pause", windows.lower())

    @unittest.skipUnless(os.name != "nt" and shutil.which("sh"), "POSIX shell required")
    def test_primary_posix_entry_works_from_space_path_and_preserves_exit(self):
        with tempfile.TemporaryDirectory(prefix="brain startup ") as tmp:
            root = Path(tmp)
            for name in ("start_brain.sh", "start_mac_linux.sh"):
                shutil.copyfile(ROOT / name, root / name)
            fake = root / "python3"
            fake.write_text(
                '#!/bin/sh\n'
                'if [ "$1" = "-c" ]; then exit 0; fi\n'
                'printf "%s\\n" "$@"\n'
                "exit 23\n"
            )
            fake.chmod(0o755)
            env = {**os.environ, "PATH": str(root) + os.pathsep + os.environ["PATH"]}
            result = subprocess.run(
                ["sh", str(root / "start_brain.sh"), "--check-runtime"],
                env=env,
                cwd="/",
                capture_output=True,
                text=True,
                timeout=10,
            )
            self.assertEqual(23, result.returncode)
            self.assertEqual(
                [str(root / "run_brain.py"), "--host", "127.0.0.1", "--port", "8765", "--check-runtime"],
                result.stdout.splitlines(),
            )

    @unittest.skipUnless(os.name != "nt" and shutil.which("sh"), "POSIX shell required")
    def test_external_drive_entry_uses_platform_launcher_and_preserves_shared_root(self):
        with tempfile.TemporaryDirectory(prefix="brain drive app ") as tmp:
            drive = Path(tmp)
            shutil.copyfile(ROOT / "start_mac_linux.sh", drive / "start_mac_linux.sh")
            app = drive / "apps" / "linux-x86_64" / "AI_Brain"
            app.mkdir(parents=True)
            executable = app / "AI_Brain"
            executable.write_text(
                "#!/bin/sh\nexit 0\n", encoding="utf-8"
            )
            executable.chmod(0o755)
            launcher = app / "start_brain.sh"
            launcher.write_text(
                """printf '%s\\n' "${AI_BRAIN_DATA_ROOT-}" "${BRAIN_TOOLCHAIN_DIR-}" "${JAVA_HOME-}" "${PYTHONHOME-}" "${GHIDRA_INSTALL_DIR-}" "$@" > "$LAUNCHER_LOG"
exit 17
""",
                encoding="utf-8",
            )
            uname_dir = drive / "fake-bin"
            uname_dir.mkdir()
            fake_uname = uname_dir / "uname"
            fake_uname.write_text(
                """#!/bin/sh
case "$1" in
    -s) echo Linux ;;
    -m) echo x86_64 ;;
esac
""",
                encoding="utf-8",
            )
            fake_uname.chmod(0o755)
            data_root = drive / "shared data root"
            toolchain_root = drive / "runtime tools"
            log = drive / "launcher.log"
            env = {
                **os.environ,
                "PATH": str(uname_dir) + os.pathsep + os.environ["PATH"],
                "AI_BRAIN_DATA_ROOT": str(data_root),
                "BRAIN_TOOLCHAIN_DIR": str(toolchain_root),
                "JAVA_HOME": "/host/java",
                "PYTHONHOME": "/host/python",
                "GHIDRA_INSTALL_DIR": "/host/ghidra",
                "LAUNCHER_LOG": str(log),
            }

            result = subprocess.run(
                ["sh", str(drive / "start_mac_linux.sh"), "--check-runtime", "two words"],
                env=env,
                cwd="/",
                capture_output=True,
                text=True,
                timeout=10,
            )

            self.assertEqual(17, result.returncode, result.stderr)
            self.assertEqual(
                [str(data_root), str(toolchain_root), "", "", "", "--check-runtime", "two words"],
                log.read_text(encoding="utf-8").splitlines(),
            )

    @unittest.skipUnless(os.name != "nt" and shutil.which("sh"), "POSIX shell required")
    def test_primary_posix_entry_prefers_bundled_python(self):
        with tempfile.TemporaryDirectory(prefix="brain bundled ") as tmp:
            root = Path(tmp)
            for name in ("start_brain.sh", "start_mac_linux.sh"):
                shutil.copyfile(ROOT / name, root / name)
            runtime = root / "runtime" / "python" / "bin"
            runtime.mkdir(parents=True)
            bundled = runtime / "python3"
            bundled.write_text(
                '#!/bin/sh\n'
                'if [ "$1" = "-c" ]; then exit 0; fi\n'
                'printf "%s\\n" "$@" > "$ARG_LOG"\n'
                "exit 29\n"
            )
            bundled.chmod(0o755)
            host_bin = root / "host-bin"
            host_bin.mkdir()
            host_marker = root / "host-python-called"
            for name in ("python3", "python"):
                host = host_bin / name
                host.write_text(
                    '#!/bin/sh\n'
                    'printf "host python used\\n" >> "$HOST_MARKER"\n'
                    "exit 41\n"
                )
                host.chmod(0o755)
            env = {
                **os.environ,
                "PATH": str(host_bin) + os.pathsep + os.environ["PATH"],
                "ARG_LOG": str(root / "args.txt"),
                "HOST_MARKER": str(host_marker),
            }
            result = subprocess.run(
                ["sh", str(root / "start_brain.sh"), "--check-runtime"],
                env=env,
                cwd="/",
                capture_output=True,
                text=True,
                timeout=10,
            )
            self.assertEqual(29, result.returncode, result.stderr)
            self.assertEqual(
                [str(root / "run_brain.py"), "--host", "127.0.0.1", "--port", "8765", "--check-runtime"],
                (root / "args.txt").read_text(encoding="utf-8").splitlines(),
            )
            self.assertFalse(host_marker.exists())

    @unittest.skipUnless(os.name != "nt" and shutil.which("sh"), "POSIX shell required")
    def test_exfat_posix_payload_missing_archive_fails_closed(self):
        with tempfile.TemporaryDirectory(prefix="brain exfat missing ") as tmp:
            root = Path(tmp) / "external drive"
            (root / "native_payloads").mkdir(parents=True)
            shutil.copyfile(ROOT / "start_mac_linux.sh", root / "start_mac_linux.sh")
            uname_dir = Path(tmp) / "fake-bin"
            uname_dir.mkdir()
            fake_uname = uname_dir / "uname"
            fake_uname.write_text(
                """#!/bin/sh
case "$1" in
    -s) echo Linux ;;
    -m) echo x86_64 ;;
esac
""",
                encoding="utf-8",
            )
            fake_uname.chmod(0o755)
            result = subprocess.run(
                ["sh", str(root / "start_mac_linux.sh")],
                env={**os.environ, "PATH": str(uname_dir) + os.pathsep + os.environ["PATH"]},
                cwd="/",
                capture_output=True,
                text=True,
                timeout=10,
            )
            self.assertEqual(2, result.returncode)
            self.assertIn("no native payload", result.stderr)

    @unittest.skipUnless(os.name != "nt" and shutil.which("sh"), "POSIX shell required")
    def test_exfat_posix_payload_is_verified_and_extracted_to_local_cache(self):
        with tempfile.TemporaryDirectory(prefix="brain exfat ") as tmp:
            root = Path(tmp) / "external drive"
            payload_root = root / "native_payloads"
            payload_root.mkdir(parents=True)
            staging = Path(tmp) / "staging"
            target = "linux-x86_64"
            app = staging / "apps" / target / "AI_Brain"
            runtime = staging / "runtime" / "ghidra" / target
            app.mkdir(parents=True)
            runtime.mkdir(parents=True)
            executable = app / "AI_Brain"
            executable.write_text("""#!/bin/sh
exit 0
""", encoding="utf-8")
            executable.chmod(0o755)
            launcher = app / "start_brain.sh"
            launcher.write_text(
                """printf '%s|' "$AI_BRAIN_DATA_ROOT" "$BRAIN_TOOLCHAIN_DIR" \\
    "$JAVA_HOME" "$@" > "$LAUNCHER_LOG"
exit 17
""",
                encoding="utf-8",
            )
            launcher.chmod(0o755)
            (runtime / "GHIDRA_RUNTIME_MANIFEST.json").write_text(
                json.dumps({"target": target}), encoding="utf-8"
            )
            worker = runtime / "worker"
            worker.write_text("worker", encoding="utf-8")
            worker.chmod(0o755)
            try:
                (runtime / "worker-alias").symlink_to("worker")
            except (NotImplementedError, OSError) as exc:
                self.skipTest(f"symlinks are unavailable: {exc}")

            archive_path = payload_root / f"{target}.tar.gz"
            with tarfile.open(archive_path, mode="w:gz") as archive:
                archive.add(app, arcname=f"apps/{target}/AI_Brain", recursive=True)
                archive.add(runtime, arcname=f"runtime/ghidra/{target}", recursive=True)
            digest = hashlib.sha256(archive_path.read_bytes()).hexdigest()
            Path(str(archive_path) + ".sha256").write_text(
                f"{digest}  {archive_path.name}" + chr(10), encoding="ascii"
            )
            shutil.copyfile(ROOT / "start_mac_linux.sh", root / "start_mac_linux.sh")

            uname_dir = Path(tmp) / "fake-bin"
            uname_dir.mkdir()
            fake_uname = uname_dir / "uname"
            fake_uname.write_text(
                """#!/bin/sh
case "$1" in
    -s) echo Linux ;;
    -m) echo x86_64 ;;
esac
""",
                encoding="utf-8",
            )
            fake_uname.chmod(0o755)
            cache = Path(tmp) / "computer-local-cache"
            log = Path(tmp) / "launcher.log"
            env = {
                **os.environ,
                "PATH": str(uname_dir) + os.pathsep + os.environ["PATH"],
                "AI_BRAIN_DATA_ROOT": str(root),
                "AI_BRAIN_NATIVE_CACHE": str(cache),
                "BRAIN_TOOLCHAIN_DIR": "",
                "LAUNCHER_LOG": str(log),
                "JAVA_HOME": "/host/java",
            }
            result = subprocess.run(
                [
                    "sh",
                    str(root / "start_mac_linux.sh"),
                    "--check-runtime",
                    "two words",
                ],
                env=env,
                cwd="/",
                capture_output=True,
                text=True,
                timeout=10,
            )

            cache_root = cache / "AI_Brain_Portable" / target / digest
            self.assertEqual(17, result.returncode, result.stderr)
            self.assertEqual(
                "|".join(
                    [
                        str(root),
                        str(cache_root / "runtime" / "ghidra" / target),
                        "",
                        "--check-runtime",
                        "two words",
                        "",
                    ]
                ),
                log.read_text(encoding="utf-8"),
            )
            self.assertEqual(
                digest,
                (cache_root / ".ai-brain-payload-sha256")
                .read_text(encoding="ascii")
                .strip(),
            )
            self.assertTrue(
                (cache_root / "runtime" / "ghidra" / target / "worker-alias")
                .is_symlink()
            )
            self.assertTrue(
                os.access(
                    cache_root / "apps" / target / "AI_Brain" / "AI_Brain",
                    os.X_OK,
                )
            )


if __name__ == "__main__":
    unittest.main()
