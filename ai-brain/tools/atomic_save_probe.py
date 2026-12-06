#!/usr/bin/env python3
"""Phase 2 isolated fixture transaction. NOT an operational save service.

Trusted, single-writer directory only. Fixed document.txt; no locks or rollback.
Journals are retained. Inspection never changes files or declares crash success.
"""
import hashlib
import json
import os
from pathlib import Path
import stat
import tempfile
import uuid

from save_outcome_probe import MAX_EXPECTED_BYTES, verify_file


def digest(data):
    return hashlib.sha256(data).hexdigest()


def trusted_root(root):
    root = Path(root).absolute()
    if any(p.is_symlink() for p in [root, *root.parents]) or not root.is_dir():
        raise ValueError('trusted existing non-symlink directory required')
    return root


def file_hash(path):
    try:
        if not stat.S_ISREG(path.lstat().st_mode):
            raise ValueError('regular file required')
        with path.open('rb') as stream:
            data = stream.read(MAX_EXPECTED_BYTES + 1)
        if len(data) > MAX_EXPECTED_BYTES:
            raise ValueError('fixture file too large')
        return digest(data)
    except FileNotFoundError:
        return None


def sync_directory(root):
    if os.name != 'posix':
        raise OSError('directory sync not implemented on this platform')
    fd = os.open(root, os.O_RDONLY | getattr(os, 'O_DIRECTORY', 0))
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def save_fixture(root, expected, hook=None):
    """Crash hook is test-only; all test writes must stay in fresh temp roots."""
    if not isinstance(expected, bytes):
        raise TypeError('expected UTF-8 bytes required')
    expected.decode('utf-8')
    if len(expected) > MAX_EXPECTED_BYTES:
        raise ValueError('fixture too large')
    root = trusted_root(root)
    target = root / 'document.txt'
    before = file_hash(target)
    operation = uuid.uuid4().hex
    stage = root / ('.stage-' + operation)
    journal = root / ('journal-' + operation + '.jsonl')
    receipt = {'operation_id': operation, 'journal': journal.name,
               'state': 'started', 'replace_returned': False,
               'durability': 'not_proven', 'model_evaluation': False}
    sequence = 0

    def record(event, **fields):
        nonlocal sequence
        entry = {'schema': 1, 'sequence': sequence, 'event': event,
                 'operation_id': operation, **fields}
        # Reopen after each append; fsync each event. Append failure blocks progress.
        with journal.open('ab') as stream:
            payload = (json.dumps(entry, sort_keys=True) + '\n').encode('utf-8')
            if stream.write(payload) != len(payload):
                raise OSError('short journal write')
            stream.flush()
            os.fsync(stream.fileno())
        sequence += 1
        if hook:
            hook(event)

    # Exclusive creation makes collision an explicit failure, not an overwrite.
    with journal.open('xb'):
        pass
    try:
        record('started', target=target.name, stage=stage.name,
               before_sha256=before, expected_sha256=digest(expected))
        sync_directory(root)
        with stage.open('xb') as stream:
            count = stream.write(expected)
            if count != len(expected):
                raise OSError('short write')
            stream.flush()
            os.fsync(stream.fileno())
        if verify_file(stage, expected)['outcome'] != 'matched':
            raise OSError('stage verification did not match')
        record('staged')
        # Single-writer assumption only: this check does not prevent races.
        if file_hash(target) != before:
            raise OSError('destination changed since start')
        record('commit_intent')
        os.replace(stage, target)
        receipt['replace_returned'] = True
        record('replaced')
        sync_directory(root)
        if verify_file(target, expected)['outcome'] != 'matched':
            raise OSError('destination verification did not match')
        record('verified')
        record('completed')
        receipt['state'] = 'completed_in_observed_run'
    except Exception as exc:
        receipt['state'] = 'needs_attention'
        receipt['error_type'] = type(exc).__name__
        try:
            record('error', error_type=type(exc).__name__)
        except Exception as journal_exc:
            receipt['journal_error_type'] = type(journal_exc).__name__
    # No cleanup/rollback of evidence or automatic retry.
    return receipt


def unique_json_object(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError('duplicate journal field: ' + key)
        result[key] = value
    return result


def hex_string(value, length):
    return (isinstance(value, str) and len(value) == length and
            all(c in '0123456789abcdef' for c in value))


def inspect_fixture(root, journal_name):
    """Read-only evidence summary, not a repair or durable recovery claim."""
    root = trusted_root(root)
    if (Path(journal_name).name != journal_name or
            not journal_name.startswith('journal-') or not journal_name.endswith('.jsonl')):
        raise ValueError('local journal name required')
    journal = root / journal_name
    if not stat.S_ISREG(journal.lstat().st_mode):
        raise ValueError('regular journal required')
    events = []
    metadata_issues = []
    malformed = False
    with journal.open('rb') as stream:
        raw = stream.read(65537)
    if len(raw) > 65536:
        raise ValueError('journal too large')
    malformed = bool(raw and not raw.endswith(b'\n'))
    for line in raw.splitlines():
        try:
            entry = json.loads(line, object_pairs_hook=unique_json_object)
            if (not isinstance(entry, dict) or type(entry.get('sequence')) is not int or
                    entry['sequence'] != len(events)):
                raise ValueError('invalid event sequence')
            if type(entry.get('schema')) is not int or entry['schema'] != 1:
                raise ValueError('invalid journal schema')
            if not isinstance(entry.get('event'), str):
                raise ValueError('missing event')
            events.append(entry)
        except (ValueError, UnicodeError) as exc:
            malformed = True
            metadata_issues.append(str(exc))
            break
    first = events[0] if events and events[0]['event'] == 'started' else None
    if first:
        op = first.get('operation_id')
        if not hex_string(op, 32) or journal.name != 'journal-' + str(op) + '.jsonl':
            metadata_issues.append('invalid operation identity or journal name')
        if not hex_string(first.get('expected_sha256'), 64):
            metadata_issues.append('invalid expected hash')
        if ('before_sha256' not in first or
                (first['before_sha256'] is not None and not hex_string(first['before_sha256'], 64))):
            metadata_issues.append('missing or invalid prior hash')
        if first.get('target') != 'document.txt' or first.get('stage') != '.stage-' + str(op):
            metadata_issues.append('unexpected target or stage')
        if any(e.get('operation_id') != op for e in events):
            metadata_issues.append('inconsistent operation identities')
        if metadata_issues:
            malformed = True
            first = None
    try:
        current = file_hash(root / 'document.txt')
        observed = ('unknown' if not first else
                    'expected' if current == first.get('expected_sha256') else
                    'prior' if first and current == first.get('before_sha256') else
                    'missing' if current is None else 'other')
    except (OSError, ValueError):
        observed = 'unknown'
    complete = bool(first and not malformed and
                    [e['event'] for e in events] ==
                    ['started', 'staged', 'commit_intent', 'replaced', 'verified', 'completed'])
    return {'journal': journal.name,
            'operation_id': first.get('operation_id') if first else None,
            'last_event': events[-1]['event'] if events else None,
            'malformed': malformed, 'metadata_issues': metadata_issues,
            'target_observation': observed,
            'state': ('recorded_complete_and_current_match' if complete and observed == 'expected'
                      else 'needs_review'),
            'durability': 'not_proven', 'automatic_repair': False,
            'model_evaluation': False}


def run_demo():
    with tempfile.TemporaryDirectory(prefix='m11-atomic-') as directory:
        root = Path(directory)
        (root / 'document.txt').write_bytes(b'original\n')
        receipt = save_fixture(root, '새 문서\n'.encode('utf-8'))
        inspection = inspect_fixture(root, receipt['journal'])
        journal_events = [json.loads(line) for line in
                          (root / receipt['journal']).read_text().splitlines()]
    return {'scope': 'temporary_fixture_only', 'receipt': receipt,
            'inspection': inspection, 'journal_events': journal_events,
            'temporary_files_removed': True}


if __name__ == '__main__':
    print(json.dumps(run_demo(), ensure_ascii=False, indent=2))
