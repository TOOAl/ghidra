#!/usr/bin/env python3
"""Shared entry point tests, not real UI/model/Windows execution tests."""
import contextlib
import io
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import run_brain


class StartupTests(unittest.TestCase):
    def report(self, candidate=False):
        return {'request_candidate': candidate, 'native_engine_started': False,
                'model_request_sent': False, 'inference_verified': False}

    def test_blocked_preflight_exit2_no_ui(self):
        with patch.object(run_brain, 'runtime_report', return_value=self.report()), patch.object(run_brain.subprocess, 'call') as call, contextlib.redirect_stdout(io.StringIO()) as out:
            self.assertEqual(2, run_brain.main(['--check-runtime']))
        call.assert_not_called()
        self.assertFalse(json.loads(out.getvalue())['model_request_sent'])

    def test_candidate_preflight_no_ui(self):
        with patch.object(run_brain, 'runtime_report', return_value=self.report(True)), patch.object(run_brain.subprocess, 'call') as call, contextlib.redirect_stdout(io.StringIO()):
            self.assertEqual(0, run_brain.main(['--check-runtime']))
        call.assert_not_called()

    def test_blocked_model_does_not_block_memory_ui(self):
        with patch.object(run_brain, 'runtime_report', return_value=self.report()), patch.object(run_brain.subprocess, 'call', return_value=7) as call, contextlib.redirect_stdout(io.StringIO()):
            self.assertEqual(7, run_brain.main(['--host', '0.0.0.0', '--port', '8766']))
        args = call.call_args.args[0]
        self.assertEqual(sys.executable, args[0])
        self.assertEqual('launch_brain.py', Path(args[1]).name)
        self.assertEqual(['--host', '0.0.0.0', '--port', '8766'], args[2:])
        self.assertNotIn('shell', call.call_args.kwargs)

    def test_invalid_port_stops_before_discovery(self):
        with patch.object(run_brain, 'runtime_report') as probe, contextlib.redirect_stderr(io.StringIO()):
            with self.assertRaises(SystemExit):
                run_brain.main(['--port', '0'])
        probe.assert_not_called()

    def test_report_explicitly_disclaims_model_start(self):
        fake = {'online': False, 'selection': {'reason': 'profile_missing'}, 'probes': []}
        with patch.object(run_brain, 'PortableSLMBridge') as cls:
            cls.return_value.detect_active_engine.return_value = fake
            r = run_brain.runtime_report(Path('/fixture root'))
        self.assertFalse(r['native_engine_started'])
        self.assertFalse(r['model_request_sent'])
        self.assertEqual('profile_missing', r['selection']['reason'])
        self.assertTrue(r['profile_path'].endswith('state/runtime_profile.json'))

    def test_script_sources_no_implicit_engine_start(self):
        posix = (ROOT / 'start_mac_linux.sh').read_text()
        windows = (ROOT / 'start_windows.bat').read_text()
        self.assertNotIn('FIRST_GGUF=', posix)
        self.assertNotIn('for %%F', windows)
        self.assertNotIn('llama-server.exe', windows)
        self.assertIn('run_brain.py', posix)
        self.assertIn('run_brain.py', windows)
        self.assertIn('exit /b %errorlevel%', windows)
        self.assertNotIn('pause', windows)

    @unittest.skipUnless(shutil.which('sh'), 'POSIX shell required')
    def test_posix_from_space_path_forwards_args_and_exit(self):
        with tempfile.TemporaryDirectory(prefix='brain startup ') as tmp:
            root = Path(tmp)
            script = root / 'start_mac_linux.sh'
            shutil.copyfile(ROOT / 'start_mac_linux.sh', script)
            fake = root / 'python3'
            fake.write_text('#!/bin/sh\nprintf "%s\\n" "$@"\nexit 23\n')
            fake.chmod(0o755)
            env = {**os.environ, 'PATH': str(root) + os.pathsep + os.environ['PATH']}
            r = subprocess.run(['sh', str(script), '--check-runtime'], env=env, cwd='/', capture_output=True, text=True, timeout=10)
            self.assertEqual(23, r.returncode)
            self.assertEqual([str(root / 'run_brain.py'), '--check-runtime'], r.stdout.splitlines())


if __name__ == '__main__':
    unittest.main()
