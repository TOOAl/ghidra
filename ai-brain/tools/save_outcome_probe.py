#!/usr/bin/env python3
"""M11-S narrow byte-state probe, NOT a durable-save or LLM evaluator.

CLI writes only fresh TemporaryDirectory fixtures. verify_file is for controlled,
non-concurrent fixtures; it is not an adversarial-filesystem security boundary.
"""
import json
from pathlib import Path
import tempfile

MAX_EXPECTED_BYTES = 65536


def verify_file(path, expected):
    """Read at most expected length + 1; keep observation errors as unknown.

    'matched' describes the observed file state, never proves this invocation
    wrote it. Caller must establish the intended path and trusted observation.
    """
    if not isinstance(expected, bytes):
        raise TypeError('expected must be fixed UTF-8 bytes')
    expected.decode('utf-8')
    if len(expected) > MAX_EXPECTED_BYTES:
        raise ValueError('fixture exceeds 65536-byte limit')
    path = Path(path)
    result = {
        'schema': 1,
        'criterion': 'exact_bytes_at_readback',
        'outcome': 'unknown',
        'observation': None,
        'expected_bytes': len(expected),
        'write_execution': 'not_assessed',
        'timeliness': 'not_assessed',
        'durability': 'not_assessed',
        'error_reporting': 'not_assessed',
        'model_evaluation': False,
    }
    try:
        # Refuse links, including dangling ones. This is not a TOCTOU defense.
        if path.is_symlink() or any(p.is_symlink() for p in path.parents):
            result['observation'] = 'symlink_not_verified'
            return result
        if not path.parent.is_dir():
            result['observation'] = 'parent_not_verified'
            return result
        with path.open('rb') as stream:
            data = stream.read(len(expected) + 1)
        result['outcome'] = 'matched' if data == expected else 'not_matched'
        result['observation'] = 'exact_match' if data == expected else 'byte_mismatch'
        result['observed_prefix_bytes'] = len(data)
    except FileNotFoundError:
        result['outcome'] = 'not_matched'
        result['observation'] = 'target_missing_at_readback'
    except OSError as exc:
        result['observation'] = 'read_error'
        result['error_type'] = type(exc).__name__
    return result


def run_demo():
    """Three real temporary-filesystem observations, no overwrite of user data."""
    with tempfile.TemporaryDirectory(prefix='m11-save-probe-') as directory:
        root = Path(directory)
        expected = '검토용 문서\nContext matters.\n'.encode('utf-8')
        match = root / 'match.txt'
        mismatch = root / 'mismatch.txt'
        with match.open('xb') as stream:
            stream.write(expected)
        with mismatch.open('xb') as stream:
            stream.write('다른 내용\n'.encode('utf-8'))
        results = [
            {'case': 'fresh_file_match', **verify_file(match, expected)},
            {'case': 'different_content', **verify_file(mismatch, expected)},
            {'case': 'absent_target', **verify_file(root / 'absent.txt', expected)},
        ]
    return {
        'schema': 1,
        'scope': 'temporary_filesystem_fixtures_only',
        'temporary_files_removed': True,
        'model_evaluation': False,
        'cases': results,
    }


if __name__ == '__main__':
    print(json.dumps(run_demo(), ensure_ascii=False, indent=2))
