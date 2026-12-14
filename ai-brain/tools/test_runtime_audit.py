#!/usr/bin/env python3
"""Destructive runtime/contradiction tests; all state confined to temp roots."""
import json
import os
import shutil
import socket
import sqlite3
import subprocess
import sys
import tempfile
import threading
import time
import unittest
import urllib.request
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from brain_engine.evolution_heartbeat import EvolutionHeartbeat
from brain_engine.runtime_audit import ProcessLease, RuntimeAudit
from brain_engine.slm_bridge import PortableSLMBridge


class RuntimeTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        self.audit = RuntimeAudit(self.root / 'state')

    def test_success_persists_across_reopen(self):
        self.assertEqual(42, self.audit.wrap('brain.test', lambda: 42)())
        self.assertEqual({'succeeded': 1}, RuntimeAudit(self.root / 'state').snapshot()['run_counts'])

    def test_exception_is_failed_and_propagates(self):
        def fail():
            raise ValueError('fixture failure')
        with self.assertRaisesRegex(ValueError, 'fixture failure'):
            self.audit.wrap('learning.test', fail)()
        snap = self.audit.snapshot()
        self.assertEqual({'failed': 1}, snap['run_counts'])
        self.assertIn('fixture failure', snap['recent_runs'][0]['detail'])

    def test_returned_error_not_success(self):
        for via, expected in [('llm-error', 'failed'), ('llm-rejected', 'rejected'),
                              ('grounded-fallback', 'fallback')]:
            self.audit.wrap('inference.test', lambda: {'via': via})()
            self.assertEqual(expected, self.audit.snapshot()['recent_runs'][0]['status'])

    def test_crash_receipt_recovered_without_auto_resume(self):
        code = ('from pathlib import Path; from brain_engine.runtime_audit import RuntimeAudit; '
                f'a=RuntimeAudit(Path({str(self.root / "state")!r})); a.begin("learning.crash"); '
                'import os; os._exit(7)')
        cp = subprocess.run([sys.executable, '-c', code], cwd=Path(__file__).resolve().parent.parent)
        self.assertEqual(7, cp.returncode)
        self.assertEqual({'running': 1}, self.audit.snapshot()['run_counts'])
        self.audit.recover_interrupted()
        self.assertEqual({'interrupted': 1}, self.audit.snapshot()['run_counts'])

    def test_terminal_receipt_cannot_be_rewritten(self):
        rid = self.audit.begin('test')
        self.audit.finish(rid, 'failed')
        with self.assertRaises(ValueError):
            self.audit.finish(rid, 'succeeded')

    def test_no_work_when_receipt_cannot_be_saved(self):
        calls = []
        with patch.object(self.audit, 'begin', side_effect=sqlite3.OperationalError('disk full')):
            with self.assertRaises(sqlite3.OperationalError):
                self.audit.wrap('learning', lambda: calls.append(True))()
        self.assertEqual([], calls)

    def test_finish_write_failure_is_visible(self):
        with patch.object(self.audit, 'finish', side_effect=sqlite3.OperationalError('disk full')):
            with self.assertRaises(sqlite3.OperationalError):
                self.audit.wrap('test', lambda: 1)()
        self.assertEqual({'running': 1}, self.audit.snapshot()['run_counts'])

    def test_concurrent_learning_refused_and_lock_released(self):
        entered, release = threading.Event(), threading.Event()
        def work():
            entered.set()
            release.wait(5)
        wrapped = self.audit.wrap('learning', work, exclusive=True)
        worker = threading.Thread(target=wrapped)
        worker.start()
        try:
            self.assertTrue(entered.wait(2))
            with self.assertRaisesRegex(RuntimeError, 'already active'):
                wrapped()
        finally:
            release.set()
            worker.join(5)
        self.assertFalse(worker.is_alive())
        wrapped()
        self.assertEqual({'succeeded': 2}, self.audit.snapshot()['run_counts'])

    def test_shutdown_drain_reports_busy_and_refuses_new_work(self):
        entered, release = threading.Event(), threading.Event()
        def work():
            entered.set()
            release.wait(3)
        worker = threading.Thread(target=self.audit.wrap('test', work))
        worker.start()
        try:
            self.assertTrue(entered.wait(1))
            self.assertFalse(self.audit.drain(timeout=0.01))
            with self.assertRaisesRegex(RuntimeError, 'stopping'):
                self.audit.wrap('test', lambda: None)()
        finally:
            release.set()
            worker.join(3)
        self.assertTrue(self.audit.drain(timeout=1))

    def test_evidence_required(self):
        with self.assertRaises(ValueError):
            self.audit.observe('same build', 'width', 64, '')
        with self.assertRaises(ValueError):
            self.audit.observe('same build', 'width', float('nan'), 'fixture')

    def test_conflict_preserves_both_evidences(self):
        self.audit.observe('build-A', 'width', 32, 'measurement A')
        self.audit.observe('build-A', 'width', 64, 'measurement B')
        snap = RuntimeAudit(self.root / 'state').snapshot()
        self.assertEqual(1, snap['conflict_groups_total'])
        c = snap['conflicts'][0]
        self.assertEqual('needs_review', c['status'])
        self.assertEqual({'measurement A', 'measurement B'}, {r['evidence'] for r in c['claims']})

    def test_different_context_not_conflict_and_json_order_irrelevant(self):
        self.audit.observe('build-A', 'x', {'a': 1, 'b': 2}, 'first')
        self.audit.observe('build-A', 'x', {'b': 2, 'a': 1}, 'second')
        self.audit.observe('build-B', 'x', 0, 'other context')
        self.assertEqual(0, self.audit.snapshot()['conflict_groups_total'])

    def test_corrupt_database_not_silently_reset(self):
        self.audit.path.write_bytes(b'broken database')
        with self.assertRaises(sqlite3.DatabaseError):
            RuntimeAudit(self.root / 'state')
        self.assertEqual(b'broken database', self.audit.path.read_bytes())

    def test_single_server_lease_and_release(self):
        path = self.root / 'state' / 'brain.lock'
        with ProcessLease(path):
            with self.assertRaises(RuntimeError):
                ProcessLease(path)
        with ProcessLease(path):
            pass

    def heartbeat(self):
        return EvolutionHeartbeat(SimpleNamespace(root=self.root, state={}), None, None)

    def test_heartbeat_start_idempotent_and_stop_joins(self):
        h = self.heartbeat()
        h.start()
        first = h._thread
        h.start()
        self.assertIs(first, h._thread)
        self.assertTrue(h.stop(timeout=2))
        self.assertFalse(h.status()['running'])

    def test_journal_corruption_is_not_new_brain(self):
        path = self.root / 'state' / 'evolution_journal.json'
        path.write_text('{bad')
        with self.assertRaisesRegex(RuntimeError, 'Unreadable evolution journal'):
            self.heartbeat()
        self.assertEqual('{bad', path.read_text())

    def test_atomic_journal_failure_keeps_previous_bytes(self):
        h = self.heartbeat()
        h._save()
        before = h.journal_path.read_bytes()
        h.meta['new'] = True
        with patch('brain_engine.evolution_heartbeat.os.replace', side_effect=OSError('disk full')):
            with self.assertRaises(OSError):
                h._save()
        self.assertEqual(before, h.journal_path.read_bytes())
        self.assertEqual([], list(h.journal_path.parent.glob('journal_*')))

    def test_online_chat_error_is_explicit_fallback(self):
        bridge = PortableSLMBridge(self.root / 'models')
        with patch.object(bridge, 'detect_active_engine', return_value={
                'online': True, 'kind': 'ollama', 'base_url': 'unused', 'active_model': 'fixture'}), \
                patch('brain_engine.slm_bridge._http_post_json', side_effect=TimeoutError):
            result = self.audit.wrap('inference.chat', bridge.answer_with_memories)('test', {})
        self.assertIn('TimeoutError', result['fallback_reason'])
        self.assertEqual({'fallback': 1}, self.audit.snapshot()['run_counts'])


    @unittest.skipIf(os.name == 'nt', 'SIGTERM graceful shutdown probe is POSIX-specific')
    def test_real_server_api_and_sigterm(self):
        source = Path(__file__).resolve().parent.parent
        habitat = self.root / 'portable brain'
        # Exercise the source checkout without copying developer caches, nested
        # dataset repositories, or model artifacts into the constrained temp volume.
        shutil.copytree(source, habitat, ignore=shutil.ignore_patterns(
            '__pycache__', '.git', '.toolchain', '.cache', '.mypy_cache', '.ruff_cache',
            '.pytest_cache', 'vendor', 'alternative_datasets', 'state', 'models',
            'runtime', 'specimens'))
        (habitat / 'vault' / 'observer_fixture.md').write_text(
            'Model supports GPU.\nModel does not support GPU.\n', encoding='utf-8')
        with socket.socket() as sock:
            sock.bind(('127.0.0.1', 0))
            port = sock.getsockname()[1]
        code = ('import sys; from pathlib import Path; import launch_brain as L; '
                f'L.BRAIN_ROOT=Path({str(habitat)!r}); '
                f'sys.argv=["brain","--host","127.0.0.1","--port","{port}"]; L.main()')
        with (self.root / 'server.log').open('w+') as log:
            proc = subprocess.Popen([sys.executable, '-c', code], cwd=habitat,
                                    stdout=log, stderr=log)
            try:
                url = f'http://127.0.0.1:{port}/api/runtime-audit'
                deadline = time.monotonic() + 15
                while True:
                    try:
                        with urllib.request.urlopen(url, timeout=1) as response:
                            snap = json.load(response)
                        break
                    except OSError:
                        if proc.poll() is not None or time.monotonic() > deadline:
                            log.seek(0)
                            self.fail(log.read())
                        time.sleep(0.05)
                self.assertGreaterEqual(snap['run_counts'].get('running', 0), 1)
                self.assertGreaterEqual(snap['reports']['documents']['conflict_groups_total'], 1)
                for value in (32, 64):
                    data = json.dumps({'scope': 'same fixture', 'key': 'width',
                                       'value': value, 'evidence': f'measured {value}'}).encode()
                    req = urllib.request.Request(url + '/claims', data=data,
                                                 headers={'Content-Type': 'application/json'})
                    with urllib.request.urlopen(req, timeout=2) as response:
                        posted = json.load(response)
                self.assertEqual(1, posted['audit']['conflict_groups_total'])
                proc.terminate()
                proc.wait(timeout=10)
                log.seek(0)
                self.assertEqual(0, proc.returncode, log.read())
                saved = RuntimeAudit(habitat / 'state').snapshot()
                self.assertEqual(1, saved['conflict_groups_total'])
                self.assertFalse(any(r['status'] == 'running' for r in saved['recent_runs']))
                self.assertTrue(any(r['kind'] == 'brain.server' and r['status'] == 'succeeded'
                                    for r in saved['recent_runs']))
            finally:
                if proc.poll() is None:
                    proc.kill()
                    proc.wait(timeout=5)


if __name__ == '__main__':
    unittest.main()
