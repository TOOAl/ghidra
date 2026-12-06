"""Automatic, conservative document candidates and observable exception boundaries.

No document text is executed. Unsupported prose is counted, never deemed consistent.
"""
from __future__ import annotations

import hashlib
import json
import os
import re
import sys
import threading
import time
from collections import Counter
from contextlib import contextmanager
from pathlib import Path


def extract_assertion(text):
    """Return normalized (subject, property, value), or abstain.

    Deliberately whole-line rules: conditionals, quotations, temporal qualifiers
    and arbitrary prose must not become unconditional facts.
    """
    text = text.strip().lstrip('-* ').rstrip('.。').strip()
    if re.search(r'[?？"“”]|\b(if|may|might|could|previously|formerly)\b|만약|경우|이전|과거|가능|아마', text, re.I):
        return None
    m = re.fullmatch(r'(.+?)의\s+(.+?)(?:은|는|이|가)\s+([0-9]+(?:\.[0-9]+)?)\s*(KB|MB|GB|TB|비트|bits?)(?:이다|입니다)?', text, re.I)
    if m:
        subject, prop, value, unit = m.groups()
        return subject.strip().casefold(), prop.strip().casefold(), _quantity(value, unit)
    m = re.fullmatch(r'(.+?)\s+is\s+([0-9]+(?:\.[0-9]+)?)\s*(KB|MB|GB|TB|bits?)', text, re.I)
    if m:
        subject, value, unit = m.groups()
        return subject.strip().casefold(), 'quantity', _quantity(value, unit)
    m = re.fullmatch(r'(.+?)(?:은|는|이|가)\s+(.+?)(?:을|를)\s+(지원한다|지원하지 않는다)', text)
    if m:
        subject, obj, verb = m.groups()
        return subject.strip().casefold(), 'supports:' + obj.strip().casefold(), verb == '지원한다'
    m = re.fullmatch(r'(.+?)\s+(supports|does not support)\s+(.+)', text, re.I)
    if m:
        subject, verb, obj = m.groups()
        return subject.strip().casefold(), 'supports:' + obj.strip().casefold(), verb.lower() == 'supports'
    # Identical proposition with an explicit Korean do/not-do suffix. No synonym
    # or antonym inference: these are review candidates, not semantic verdicts.
    m = re.fullmatch(r'(.+?)(하지 않는다|하지 않습니다|하지 않아요|한다|합니다|해요)', text)
    if m:
        stem, ending = m.groups()
        if len(stem.strip()) >= 3:
            return 'proposition', stem.strip().casefold(), not ending.startswith('하지')
    m = re.fullmatch(r'(.+?)\s+is\s+(not\s+)?(.+)', text, re.I)
    if m:
        subject, negated, predicate = m.groups()
        return subject.strip().casefold(), 'is:' + predicate.strip().casefold(), not bool(negated)
    return None


def _quantity(value, unit):
    # Preserve exact decimal arithmetic; GB is decimal, never silently GiB.
    from decimal import Decimal
    unit = unit.lower()
    if unit in {'bit', 'bits', '비트'}:
        return {'bits': str(Decimal(value).normalize())}
    return {'bytes': str((Decimal(value) * (1000 ** {'kb': 1, 'mb': 2, 'gb': 3, 'tb': 4}[unit])).normalize())}


def scan_documents(vault: Path):
    claims, coverage, errors = [], Counter({"nonempty_lines": 0, "parsed_lines": 0,
                                             "unparsed_lines": 0, "excluded_lines": 0}), []
    budget_exhausted = False
    fingerprints = []
    unparsed_examples = []
    files = sorted(vault.rglob('*.md')) if vault.exists() else []
    for path in files[:2000]:
        if budget_exhausted:
            break
        rel = path.relative_to(vault).as_posix()
        if path.is_symlink():
            errors.append({'path': rel, 'reason': 'symlink skipped'})
            continue
        if path.stat().st_size > 2_000_000:
            errors.append({'path': rel, 'reason': 'file exceeds 2MB scan budget'})
            continue
        try:
            raw = path.read_bytes()
            text = raw.decode('utf-8', errors='strict')
        except (OSError, UnicodeError) as exc:
            errors.append({'path': rel, 'reason': type(exc).__name__})
            continue
        digest = hashlib.sha256(raw).hexdigest()
        fingerprints.append((rel, digest))
        scope = 'unspecified'
        front = False
        fenced = False
        for number, line in enumerate(text.splitlines(), 1):
            stripped = line.strip()
            if number == 1 and stripped == '---':
                front = True
                continue
            if front:
                if stripped == '---':
                    front = False
                elif stripped.startswith('audit_scope:'):
                    scope = stripped.split(':', 1)[1].strip().strip('\"\'') or 'unspecified'
                continue
            if stripped.startswith(('```', '~~~')):
                fenced = not fenced
                continue
            if not stripped:
                continue
            if coverage['nonempty_lines'] >= 100000 or len(claims) >= 10000:
                budget_exhausted = True
                errors.append({'path': rel, 'line': number, 'reason': 'scan line/claim budget exceeded'})
                break
            coverage['nonempty_lines'] += 1
            if fenced or stripped.startswith(('#', '>', '|')):
                coverage['excluded_lines'] += 1
                continue
            assertion = extract_assertion(stripped)
            if assertion is None:
                coverage['unparsed_lines'] += 1
                if len(unparsed_examples) < 50:
                    unparsed_examples.append({'path': rel, 'line': number, 'sha256': digest,
                                              'text': stripped[:500], 'status': 'not_interpreted'})
                continue
            coverage['parsed_lines'] += 1
            subject, key, value = assertion
            claims.append({'scope': scope, 'subject': subject, 'key': key, 'value': value,
                           'evidence': {'path': rel, 'line': number, 'sha256': digest,
                                        'text': stripped[:1000]}})
    groups = {}
    for claim in claims:
        groups.setdefault((claim['scope'], claim['subject'], claim['key']), []).append(claim)
    conflicts = []
    for (scope, subject, key), rows in sorted(groups.items()):
        if len({json.dumps(r['value'], sort_keys=True) for r in rows}) > 1:
            conflicts.append({'scope': scope, 'subject': subject, 'key': key,
                              'status': 'candidate_not_verdict', 'claims': rows[:50],
                              'claims_total': len(rows), 'context_explicit': scope != 'unspecified'})
    return {'fingerprint': hashlib.sha256(json.dumps({'rules': 1, 'sources': fingerprints, 'errors': errors}).encode()).hexdigest(),
            'files_total': len(files), 'files_scanned': len(fingerprints),
            'files_over_budget': max(0, len(files) - 2000), 'budget_exhausted': budget_exhausted,
            'coverage': dict(coverage), 'unparsed_examples': unparsed_examples,
            'errors': errors, 'conflict_groups_total': len(conflicts), 'conflicts': conflicts[:50],
            'verdict': 'candidates_only; unparsed text is not verified', 'scanned_at': time.time()}


_local = threading.local()
_ENGINE = str(Path(__file__).resolve().parent) + os.sep
_LAUNCHER = str(Path(__file__).resolve().parent.parent / 'launch_brain.py')
_EXCLUDED = {str(Path(__file__).resolve()), str(Path(__file__).with_name('runtime_audit.py'))}


@contextmanager
def exception_observation(audit):
    """Observe raised events even if later swallowed; never call them all errors.

    Scoped per thread and per tracked operation. Do not displace debuggers.
    Aggregate in memory and flush at operation end; kill -9 can lose this batch.
    """
    if getattr(_local, 'observing', False):
        yield
        return
    if sys.gettrace() is not None:
        audit.event('observer_unavailable', 'exception_trace', 'existing debugger/trace', 1)
        yield
        return
    counts = Counter()
    overflow = 0
    def trace(frame, event, arg):
        nonlocal overflow
        filename = frame.f_code.co_filename
        relevant = (filename.startswith(_ENGINE) or filename == _LAUNCHER) and filename not in _EXCLUDED
        if event == 'call':
            if not relevant:
                return None
            frame.f_trace_lines = False
            return trace
        if event == 'exception' and relevant:
            typ = arg[0]
            # Normal iterator control flow has a distinct, explicitly excluded category.
            if issubclass(typ, (StopIteration, StopAsyncIteration, GeneratorExit)):
                return trace
            key = (Path(filename).name + ':' + str(frame.f_lineno), typ.__name__)
            if key in counts or len(counts) < 256:
                counts[key] += 1
            else:
                overflow += 1
        return trace
    _local.observing = True
    sys.settrace(trace)
    try:
        yield
    finally:
        sys.settrace(None)
        _local.observing = False
        for (site, typ), count in counts.items():
            audit.event('exception_raised', site, typ, count)
        if overflow:
            audit.event('observation_overflow', 'exception_trace', 'unique-site budget exceeded', overflow)


class ProcessWatch:
    """Read-only Linux identity watch: PID plus kernel start ticks, never kill.

    Other platforms report unverified rather than pretending HTTP proves a PID.
    """
    def __init__(self, pid):
        self.pid = int(pid)
        if self.pid <= 0:
            raise ValueError('Positive PID required')
        first = self._read()
        self.token = first.get('start_ticks')
        self.initial = first

    def _read(self):
        proc = Path('/proc')
        if not proc.is_dir():
            return {'status': 'unverified', 'reason': 'kernel process identity unavailable'}
        try:
            raw = (proc / str(self.pid) / 'stat').read_text()
            fields = raw[raw.rindex(')') + 2:].split()
            return {'status': 'exited' if fields[0] == 'Z' else 'alive', 'start_ticks': fields[19]}
        except FileNotFoundError:
            return {'status': 'exited'}
        except (OSError, ValueError, IndexError) as exc:
            return {'status': 'unverified', 'reason': type(exc).__name__}

    def snapshot(self):
        current = self._read()
        if self.token is not None and current.get('start_ticks') is not None:
            if current['start_ticks'] != self.token:
                current['status'] = 'pid_reused'
        elif current['status'] == 'alive':
            current['status'] = 'unverified'
            current['reason'] = 'No initial identity token'
        return {'pid': self.pid, **current}


@contextmanager
def thread_failure_observation(audit):
    previous = threading.excepthook
    def hook(args):
        try:
            audit.event('uncaught_thread', args.thread.name, args.exc_type.__name__)
        finally:
            previous(args)
    threading.excepthook = hook
    try:
        yield
    finally:
        threading.excepthook = previous


class EvidenceMonitor:
    """Periodic vault scan plus bounded HTTP health probes, not a PID supervisor."""
    def __init__(self, audit, vault, bridge, interval=30):
        self.audit, self.vault, self.bridge = audit, vault, bridge
        self.interval = max(1, interval)
        self.stop_event = threading.Event()
        self.thread = None
        self.last_error = ''
        self.last_tick = None
        self._lock = threading.Lock()
        pid = os.environ.get('BRAIN_SLM_PID')
        self.process_watch = ProcessWatch(pid) if pid else None

    def tick(self):
        if self.process_watch is not None:
            process = self.process_watch.snapshot()
            self.audit.store_report('inference_process', process)
            self.audit.event('process_probe', str(process['pid']), process['status'])
        report = scan_documents(self.vault)
        self.audit.store_document_scan(report)
        engine = self.bridge.detect_active_engine()
        self.audit.store_report('endpoints', engine)
        for probe in engine.get('probes', []):
            self.audit.event('endpoint_probe', probe['engine_id'], probe['status'] + ':' + probe.get('error_type', ''), 1)
        self.last_tick = time.time()
        self.last_error = ''

    def _loop(self):
        while not self.stop_event.is_set():
            try:
                self.tick()
            except Exception as exc:
                self.last_error = f'{type(exc).__name__}: {exc}'
                # If durable monitoring itself fails, leave a visible status and stderr.
                print('Evidence monitor degraded: ' + self.last_error, file=sys.stderr, flush=True)
            self.stop_event.wait(self.interval)

    def start(self):
        with self._lock:
            if self.thread and self.thread.is_alive():
                return
            self.stop_event.clear()
            self.thread = threading.Thread(target=self._loop, name='evidence-monitor', daemon=True)
            self.thread.start()

    def stop(self, timeout=10):
        with self._lock:
            self.stop_event.set()
            if self.thread:
                self.thread.join(timeout)
            return not (self.thread and self.thread.is_alive())

    def status(self):
        return {'running': bool(self.thread and self.thread.is_alive()), 'last_tick': self.last_tick,
                'last_error': self.last_error, 'interval_sec': self.interval,
                'process_identity': self.process_watch.snapshot() if self.process_watch else
                {'status': 'unregistered', 'reason': 'HTTP does not establish process identity'}}
