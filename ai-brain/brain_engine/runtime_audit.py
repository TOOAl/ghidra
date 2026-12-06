"""Durable execution receipts and scoped, evidence-linked conflicting claims.

Not a truth oracle: only unequal structured values for identical (scope, key)
are candidates. No arbitrary prose contradiction detection or automatic repair.
SQLite writes fail visibly; callers must not advertise success without a receipt.
"""
from __future__ import annotations

import functools
import json
import os
import sqlite3
import threading
import time
import uuid
from pathlib import Path


class ProcessLease:
    """OS-held single-server lease, released even after process death.

    Advisory locks require a filesystem that implements them. Unsupported locks
    fail closed. Keep the lease file: unlinking it would allow split ownership.
    """
    def __init__(self, path: Path):
        path.parent.mkdir(parents=True, exist_ok=True)
        self.file = path.open('a+b')
        self.file.seek(0, 2)
        if self.file.tell() == 0:
            self.file.write(b'0')
            self.file.flush()
        self.file.seek(0)
        try:
            if os.name == 'nt':
                import msvcrt
                msvcrt.locking(self.file.fileno(), msvcrt.LK_NBLCK, 1)
            else:
                import fcntl
                fcntl.flock(self.file.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BaseException:
            self.file.close()
            raise RuntimeError('Brain server lease unavailable; another server may be running')

    def close(self):
        self.file.close()

    def __enter__(self):
        return self

    def __exit__(self, *args):
        self.close()


class RuntimeAudit:
    def __init__(self, state_dir: Path):
        state_dir.mkdir(parents=True, exist_ok=True)
        self.path = state_dir / 'runtime_audit.db'
        self._training_lock = threading.RLock()
        self._condition = threading.Condition()
        self._active = 0
        self._closing = False
        with self._db() as db:
            db.executescript('''
                CREATE TABLE IF NOT EXISTS runs (
                    id TEXT PRIMARY KEY, kind TEXT NOT NULL,
                    started REAL NOT NULL, ended REAL,
                    status TEXT NOT NULL, detail TEXT NOT NULL DEFAULT '');
                CREATE TABLE IF NOT EXISTS claims (
                    id TEXT PRIMARY KEY, scope TEXT NOT NULL, key TEXT NOT NULL,
                    value TEXT NOT NULL, evidence TEXT NOT NULL, created REAL NOT NULL);
                CREATE INDEX IF NOT EXISTS claim_scope ON claims(scope, key);
                CREATE TABLE IF NOT EXISTS events (
                    kind TEXT NOT NULL, site TEXT NOT NULL, detail TEXT NOT NULL,
                    count INTEGER NOT NULL, first REAL NOT NULL, last REAL NOT NULL,
                    PRIMARY KEY(kind,site,detail));
                CREATE TABLE IF NOT EXISTS reports (name TEXT PRIMARY KEY, payload TEXT NOT NULL);
                CREATE TABLE IF NOT EXISTS document_scans (
                    fingerprint TEXT PRIMARY KEY, payload TEXT NOT NULL);

            ''')

    def _db(self):
        db = sqlite3.connect(self.path, timeout=10)
        db.row_factory = sqlite3.Row
        db.execute('PRAGMA synchronous=FULL')
        # sqlite connection context commits, but does not close the connection.
        return _Transaction(db)

    def recover_interrupted(self):
        """Only call while holding the exclusive server lease, before workers start."""
        with self._db() as db:
            db.execute("UPDATE runs SET status='interrupted', ended=?, detail=? "
                       "WHERE status='running'", (time.time(), 'Previous server stopped without completion'))

    def begin(self, kind):
        rid = uuid.uuid4().hex
        with self._db() as db:
            db.execute('INSERT INTO runs(id,kind,started,status) VALUES(?,?,?,?)',
                       (rid, kind, time.time(), 'running'))
        return rid

    def finish(self, rid, status, detail=''):
        if status not in {'succeeded', 'failed', 'fallback', 'rejected'}:
            raise ValueError('Invalid terminal status')
        with self._db() as db:
            cur = db.execute('UPDATE runs SET status=?,ended=?,detail=? WHERE id=? AND status=?',
                             (status, time.time(), detail[:2000], rid, 'running'))
            if cur.rowcount != 1:
                raise ValueError('Run missing or already terminal')

    def wrap(self, kind, fn, *, exclusive=False):
        @functools.wraps(fn)
        def tracked(*args, **kwargs):
            acquired = False
            if exclusive:
                acquired = self._training_lock.acquire(blocking=False)
                if not acquired:
                    raise RuntimeError('Training already active; concurrent mutation refused')
            admitted = False
            try:
                with self._condition:
                    if self._closing:
                        raise RuntimeError('Brain is stopping; new work refused')
                    self._active += 1
                    admitted = True
                rid = self.begin(kind)  # no work if durable receipt cannot be created
                try:
                    from brain_engine.evidence_monitor import exception_observation
                    with exception_observation(self):
                        result = fn(*args, **kwargs)
                except BaseException as exc:
                    self.finish(rid, 'failed', f'{type(exc).__name__}: {exc}')
                    raise
                status, detail = 'succeeded', ''
                if isinstance(result, dict):
                    via = result.get('via')
                    if via == 'llm-error' or result.get('status') == 'failed':
                        status = 'failed'
                    elif via == 'llm-rejected':
                        status = 'rejected'
                    elif via == 'grounded-fallback' or result.get('fallback_reason'):
                        status = 'fallback'
                    elif kind.startswith('inference') and not result.get('engine', {}).get('online', True):
                        status = 'fallback'
                    detail = str(result.get('reason') or result.get('fallback_reason') or '')
                self.finish(rid, status, detail)
                return result
            finally:
                if admitted:
                    with self._condition:
                        self._active -= 1
                        self._condition.notify_all()
                if acquired:
                    self._training_lock.release()
        return tracked

    def drain(self, timeout=30):
        """Close admission and wait for registered work, never claim cancellation."""
        with self._condition:
            self._closing = True
            return self._condition.wait_for(lambda: self._active == 0, timeout=timeout)

    def event(self, kind, site, detail, count=1):
        now = time.time()
        with self._db() as db:
            db.execute('INSERT INTO events VALUES(?,?,?,?,?,?) '
                       'ON CONFLICT(kind,site,detail) DO UPDATE SET count=count+excluded.count,last=excluded.last',
                       (kind, site[:1000], detail[:2000], count, now, now))

    def store_report(self, name, report):
        payload = json.dumps(report, ensure_ascii=False, allow_nan=False)
        with self._db() as db:
            db.execute('INSERT INTO reports VALUES(?,?) ON CONFLICT(name) DO UPDATE SET payload=excluded.payload',
                       (name, payload))

    def store_document_scan(self, report):
        payload = json.dumps(report, ensure_ascii=False, allow_nan=False)
        with self._db() as db:
            db.execute('INSERT OR IGNORE INTO document_scans VALUES(?,?)', (report['fingerprint'], payload))
            db.execute('INSERT INTO reports VALUES(?,?) ON CONFLICT(name) DO UPDATE SET payload=excluded.payload',
                       ('documents', payload))

    def observe(self, scope, key, value, evidence):
        for text in (scope, key, evidence):
            if not isinstance(text, str) or not text.strip() or len(text) > 2000:
                raise ValueError('scope, key, evidence must be nonempty strings <= 2000 characters')
        encoded = json.dumps(value, sort_keys=True, ensure_ascii=False, allow_nan=False)
        if len(encoded) > 16000:
            raise ValueError('Claim value too large')
        cid = uuid.uuid4().hex
        with self._db() as db:
            db.execute('INSERT INTO claims VALUES(?,?,?,?,?,?)',
                       (cid, scope, key, encoded, evidence, time.time()))
        return cid

    def snapshot(self):
        with self._db() as db:
            counts = dict(db.execute('SELECT status,COUNT(*) FROM runs GROUP BY status').fetchall())
            reports = {r['name']: json.loads(r['payload']) for r in db.execute('SELECT * FROM reports')}
            event_groups = db.execute('SELECT COUNT(*) FROM events').fetchone()[0]
            events = [dict(r) for r in db.execute('SELECT * FROM events ORDER BY last DESC LIMIT 50')]

            runs = [dict(r) for r in db.execute('SELECT * FROM runs ORDER BY started DESC LIMIT 50')]
            # Bounded response, not silent truncation: total candidate groups is explicit.
            total = db.execute('SELECT COUNT(*) FROM (SELECT scope,key FROM claims GROUP BY scope,key '
                               'HAVING COUNT(DISTINCT value)>1)').fetchone()[0]
            groups = db.execute('SELECT scope,key FROM claims GROUP BY scope,key '
                                'HAVING COUNT(DISTINCT value)>1 ORDER BY scope,key LIMIT 50').fetchall()
            conflicts = []
            for scope, key in groups:
                rows = db.execute('SELECT * FROM claims WHERE scope=? AND key=? ORDER BY created LIMIT 50',
                                  (scope, key)).fetchall()
                count = db.execute('SELECT COUNT(*) FROM claims WHERE scope=? AND key=?', (scope, key)).fetchone()[0]
                conflicts.append({'scope': scope, 'key': key, 'claims': [dict(r) for r in rows],
                                  'claim_count': count, 'status': 'needs_review'})
        return {'run_counts': counts, 'recent_runs': runs, 'conflicts': conflicts,
                'observations': events, 'observation_groups_total': event_groups, 'reports': reports,
                'conflict_groups_total': total,
                'scope': 'structured unequal values only; not automatic truth determination'}


class _Transaction:
    def __init__(self, db):
        self.db = db

    def __enter__(self):
        return self.db

    def __exit__(self, typ, value, tb):
        try:
            if typ is None:
                self.db.commit()
            else:
                self.db.rollback()
        finally:
            self.db.close()
