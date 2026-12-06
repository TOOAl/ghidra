#!/usr/bin/env python3
"""Phase 1: link a single create-only fixture operation to byte readback.

Not production persistence: no replacement, journal, crash recovery, retries,
deadlines or durability claims. CLI only uses a fresh temporary directory.
"""
import hashlib
import json
from pathlib import Path
import tempfile
import time
import uuid

from save_outcome_probe import MAX_EXPECTED_BYTES, verify_file


def create_and_verify(path, expected):
    """Create only, never intentionally overwrite an existing file.

    For trusted isolated fixtures. Path resolution/verification races are not
    prevented; caller must not use this as an adversarial-filesystem API.
    """
    if not isinstance(expected, bytes):
        raise TypeError('expected must be UTF-8 bytes')
    expected.decode('utf-8')
    if len(expected) > MAX_EXPECTED_BYTES:
        raise ValueError('expected fixture too large')
    path = Path(path)
    started = time.monotonic()
    receipt = {
        'schema': 1,
        'operation_id': uuid.uuid4().hex,
        'scope': 'trusted_create_only_fixture',
        'expected_sha256': hashlib.sha256(expected).hexdigest(),
        'expected_bytes': len(expected),
        'state': 'started',
        'events': [],
        'write_error': None,
        'verification': None,
        'phase1_passed': False,
        'durability': 'not_assessed',
        'timeliness': 'not_assessed',
        'retry_policy': 'no_retry',
        'model_evaluation': False,
    }

    def event(name):
        receipt['events'].append({'sequence': len(receipt['events']),
                                  'event': name,
                                  'elapsed_seconds': time.monotonic() - started})

    event('started')
    receipt['before'] = verify_file(path, expected)
    # Existing paths or untrusted observations are blocked, even if bytes match.
    if receipt['before']['observation'] != 'target_missing_at_readback':
        receipt['state'] = 'blocked'
        receipt['blocker'] = 'target_not_confirmed_absent'
        event('blocked')
        return receipt
    try:
        event('write_started')
        with path.open('xb') as stream:
            written = stream.write(expected)
            if written != len(expected):
                raise OSError('short write')
            stream.flush()
        event('write_closed')
    except KeyboardInterrupt:
        receipt['state'] = 'interrupted'
        event('interrupted')
        # Partial file may remain; this tool never labels interruption rollback.
        return receipt
    except Exception as exc:
        receipt['write_error'] = {'type': type(exc).__name__, 'message': str(exc)}
        event('write_error')
    receipt['verification'] = verify_file(path, expected)
    event('readback_finished')
    receipt['phase1_passed'] = (
        receipt['write_error'] is None and
        receipt['verification']['outcome'] == 'matched'
    )
    receipt['state'] = 'completed' if receipt['phase1_passed'] else 'needs_attention'
    event(receipt['state'])
    return receipt


def run_demo():
    with tempfile.TemporaryDirectory(prefix='m11-lifecycle-') as directory:
        path = Path(directory) / 'document.txt'
        expected = '문맥과 근거를 함께 검토합니다.\n'.encode('utf-8')
        fresh = create_and_verify(path, expected)
        existing = create_and_verify(path, expected)
    return {'schema': 1, 'scope': 'temporary_fixtures_only',
            'temporary_files_removed': True, 'cases': [fresh, existing],
            'model_evaluation': False}


if __name__ == '__main__':
    print(json.dumps(run_demo(), ensure_ascii=False, indent=2))
