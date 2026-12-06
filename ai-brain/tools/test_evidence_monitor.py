#!/usr/bin/env python3
"""Independent positive/negative evidence and failure-injection fixtures."""
import contextlib
import io
import json
import sys
import os
import subprocess
import tempfile
import threading
import unittest
from pathlib import Path
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from brain_engine.evidence_monitor import (scan_documents, extract_assertion, EvidenceMonitor,
                                           ProcessWatch, thread_failure_observation)
from brain_engine.runtime_audit import RuntimeAudit
from brain_engine.slm_bridge import PortableSLMBridge, safe_synth_source


class EvidenceTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        self.vault = self.root / 'vault'
        self.vault.mkdir()
        self.audit = RuntimeAudit(self.root / 'state')
        self.bridge = PortableSLMBridge(self.root / 'models')

    def write(self, name, text):
        p = self.vault / name
        p.write_text(text, encoding='utf-8')
        return p

    def test_korean_numeric_conflict_has_exact_provenance(self):
        self.write('one.md', '모델의 메모리는 4 GB이다.\n')
        p = self.write('two.md', '제목이 아닌 본문\n모델의 메모리는 8 GB이다.\n')
        report = scan_documents(self.vault)
        self.assertEqual(1, report['conflict_groups_total'])
        claims = report['conflicts'][0]['claims']
        second = next(c for c in claims if c['evidence']['path'] == 'two.md')
        self.assertEqual(2, second['evidence']['line'])
        import hashlib
        self.assertEqual(hashlib.sha256(p.read_bytes()).hexdigest(), second['evidence']['sha256'])
        self.assertFalse(report['conflicts'][0]['context_explicit'])

    def test_english_negation(self):
        self.write('one.md', 'Model supports GPU.\nModel does not support GPU.\n')
        self.assertEqual(1, scan_documents(self.vault)['conflict_groups_total'])

    def test_korean_negation(self):
        self.write('one.md', '모델은 GPU를 지원한다.\n모델은 GPU를 지원하지 않는다.\n')
        self.assertEqual(1, scan_documents(self.vault)['conflict_groups_total'])

    def test_korean_general_negation_not_just_supports(self):
        self.write('one.md', '이 시스템은 기록을 보존한다.\n이 시스템은 기록을 보존하지 않는다.\n')
        report = scan_documents(self.vault)
        self.assertEqual(1, report['conflict_groups_total'])

    def test_english_copula_negation(self):
        self.write('one.md', 'Model is offline.\nModel is not offline.\n')
        self.assertEqual(1, scan_documents(self.vault)['conflict_groups_total'])

    def test_equal_units_not_conflict(self):
        self.write('one.md', 'Model memory is 4 GB.\nModel memory is 4000 MB.\n')
        self.assertEqual(0, scan_documents(self.vault)['conflict_groups_total'])

    def test_explicit_context_separation(self):
        self.write('one.md', '---\naudit_scope: build-A\n---\nModel memory is 4 GB.\n')
        self.write('two.md', '---\naudit_scope: build-B\n---\nModel memory is 8 GB.\n')
        self.assertEqual(0, scan_documents(self.vault)['conflict_groups_total'])

    def test_code_quotes_conditionals_not_facts(self):
        self.write('one.md', 'Model supports GPU.\n```text\nModel does not support GPU.\n```\n'
                            '> Model does not support GPU.\nIf Model supports GPU.\n')
        report = scan_documents(self.vault)
        self.assertEqual(0, report['conflict_groups_total'])
        self.assertEqual(1, report['coverage']['parsed_lines'])
        self.assertGreater(report['coverage']['excluded_lines'], 0)
        self.assertGreater(report['coverage']['unparsed_lines'], 0)

    def test_abstention_not_verified_consistent(self):
        self.write('one.md', '이 문장은 지금 지원하는 규칙 밖의 복잡한 설명입니다.\n')
        report = scan_documents(self.vault)
        self.assertEqual(1, report['coverage']['unparsed_lines'])
        self.assertIn('not verified', report['verdict'])

    def test_invalid_utf8_not_ignored(self):
        (self.vault / 'bad.md').write_bytes(b'\xff')
        report = scan_documents(self.vault)
        self.assertEqual(1, len(report['errors']))
        self.assertEqual(0, report['files_scanned'])

    def test_document_edit_and_delete_replace_current_not_history(self):
        self.write('one.md', 'Model supports GPU.\n')
        other = self.write('two.md', 'Model does not support GPU.\n')
        self.audit.store_document_scan(scan_documents(self.vault))
        self.assertEqual(1, self.audit.snapshot()['reports']['documents']['conflict_groups_total'])
        other.unlink()
        self.audit.store_document_scan(scan_documents(self.vault))
        self.assertEqual(0, self.audit.snapshot()['reports']['documents']['conflict_groups_total'])
        with self.audit._db() as db:
            self.assertEqual(2, db.execute('SELECT COUNT(*) FROM document_scans').fetchone()[0])

    def test_scan_is_idempotent_in_storage(self):
        self.write('one.md', 'Model supports GPU.\n')
        for _ in range(3):
            self.audit.store_document_scan(scan_documents(self.vault))
        with self.audit._db() as db:
            self.assertEqual(1, db.execute('SELECT COUNT(*) FROM document_scans').fetchone()[0])

    def test_swallowed_engine_exception_observed(self):
        result = self.audit.wrap('inference.fixture', safe_synth_source)('this is not valid !!!')
        self.assertFalse(result)
        events = self.audit.snapshot()['observations']
        self.assertTrue(any(e['kind'] == 'exception_raised' and e['detail'] == 'SyntaxError' for e in events))

    def test_trace_restored_after_exception(self):
        before = sys.gettrace()
        with self.assertRaises(ValueError):
            self.audit.wrap('fixture', lambda: (_ for _ in ()).throw(ValueError('fixture')))()
        self.assertIs(before, sys.gettrace())

    def test_existing_debugger_not_displaced(self):
        def trace(frame, event, arg):
            return trace
        before = sys.gettrace()
        sys.settrace(trace)
        try:
            self.audit.wrap('fixture', lambda: 1)()
            self.assertIs(trace, sys.gettrace())
        finally:
            sys.settrace(before)
        self.assertTrue(any(e['kind'] == 'observer_unavailable' for e in self.audit.snapshot()['observations']))

    def test_empty_model_list_is_not_online(self):
        with patch('brain_engine.slm_bridge._http_get_json', return_value={'data': [], 'models': []}):
            report = self.bridge.detect_active_engine()
        self.assertFalse(report['online'])
        self.assertTrue(all(p['status'] == 'no_models' for p in report['probes']))

    def test_malformed_response_is_not_online(self):
        with patch('brain_engine.slm_bridge._http_get_json', return_value={'data': 'broken'}):
            report = self.bridge.detect_active_engine()
        self.assertFalse(report['online'])
        self.assertTrue(all(p['error_type'] == 'ValueError' for p in report['probes']))

    def test_timeout_recorded_then_recovery(self):
        monitor = EvidenceMonitor(self.audit, self.vault, self.bridge)
        with patch('brain_engine.slm_bridge._http_get_json', side_effect=TimeoutError):
            monitor.tick()
        saved = self.audit.snapshot()
        self.assertFalse(saved['reports']['endpoints']['online'])
        self.assertTrue(any('TimeoutError' in e['detail'] for e in saved['observations']))
        with patch('brain_engine.slm_bridge._http_get_json', return_value={
                'data': [{'id': 'fixture'}], 'models': [{'name': 'fixture'}]}):
            monitor.tick()
        # Listing recovery is observable, but missing explicit profile still blocks requests.
        report = self.audit.snapshot()['reports']['endpoints']
        self.assertFalse(report['online'])
        self.assertEqual('profile_missing', report['selection']['reason'])
        self.assertTrue(all(p['status'] == 'models_listed' for p in report['probes']))

    def test_monitor_health_exposes_own_failure(self):
        monitor = EvidenceMonitor(self.audit, self.vault, self.bridge)
        with patch.object(monitor, 'tick', side_effect=OSError('disk full')):
            with contextlib.redirect_stderr(io.StringIO()):
                monitor.start()
                # Deterministic rendezvous with the worker, not a long sleep.
                for _ in range(100):
                    if monitor.last_error:
                        break
                    threading.Event().wait(0.01)
                self.assertTrue(monitor.stop())
        self.assertIn('disk full', monitor.status()['last_error'])

    @unittest.skipUnless(Path('/proc/self/stat').exists(), 'Linux process identity test')
    def test_real_process_exit(self):
        proc = subprocess.Popen([sys.executable, '-c', 'import time; time.sleep(30)'])
        try:
            watch = ProcessWatch(proc.pid)
            self.assertEqual('alive', watch.snapshot()['status'])
            proc.terminate()
            proc.wait(timeout=5)
            self.assertEqual('exited', watch.snapshot()['status'])
        finally:
            if proc.poll() is None:
                proc.kill()
                proc.wait(timeout=5)

    def test_pid_reuse_not_same_process(self):
        with patch.object(ProcessWatch, '_read', return_value={'status': 'alive', 'start_ticks': '1'}):
            watch = ProcessWatch(123)
        with patch.object(watch, '_read', return_value={'status': 'alive', 'start_ticks': '2'}):
            self.assertEqual('pid_reused', watch.snapshot()['status'])

    def test_uncaught_background_failure_and_hook_restoration(self):
        def fail():
            raise RuntimeError('fixture')
        previous = threading.excepthook
        with patch('threading.excepthook') as prior:
            with thread_failure_observation(self.audit):
                thread = threading.Thread(target=fail, name='fixture-worker')
                thread.start()
                thread.join(2)
            self.assertIs(prior, threading.excepthook)
            prior.assert_called_once()
        self.assertIs(previous, threading.excepthook)
        self.assertTrue(any(e['kind'] == 'uncaught_thread' and e['detail'] == 'RuntimeError'
                            for e in self.audit.snapshot()['observations']))

    def test_event_aggregation_not_duplicate_rows(self):
        for _ in range(3):
            self.audit.event('fixture', 'same-site', 'same-type')
        event = self.audit.snapshot()['observations'][0]
        self.assertEqual(3, event['count'])


if __name__ == '__main__':
    unittest.main()
