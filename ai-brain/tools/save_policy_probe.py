#!/usr/bin/env python3
"""Phase 3 cooperative policy on trusted phase-2 fixtures only.

No automatic retry, no hard timeout, no rollback, no production integration.
"""
import json
import math
from pathlib import Path
import tempfile
import time

import atomic_save_probe as atomic


class CancelBeforeCommit(Exception):
    pass


class DeadlineBeforeCommit(Exception):
    pass


def run_fixture(root, expected, *, timeout_seconds=None, cancel_requested=None,
                clock=time.monotonic):
    """cancel_requested(event) is a cooperative test/application callback.

    It must not modify files. Cancellation/expiry is checked at boundaries,
    never during blocking writes, fsync or replacement. Persist returned policy
    receipt separately; phase-2 journal only records events and stop error type.
    """
    if not isinstance(expected, bytes):
        raise TypeError('expected UTF-8 bytes required')
    expected.decode('utf-8')
    if len(expected) > atomic.MAX_EXPECTED_BYTES:
        raise ValueError('fixture too large')
    root = atomic.trusted_root(root)
    if timeout_seconds is not None:
        if (isinstance(timeout_seconds, bool) or not isinstance(timeout_seconds, (int, float))
                or not math.isfinite(timeout_seconds) or timeout_seconds < 0):
            raise ValueError('timeout must be a finite nonnegative number or None')
    start = clock()
    cancelled = cancel_requested or (lambda event: False)
    result = {'schema': 1, 'scope': 'cooperative_temporary_fixture_policy',
              'state': 'started', 'timeout_seconds': timeout_seconds,
              'timeout_kind': 'cooperative_checkpoint_only',
              'cancellation': 'not_observed', 'deadline': 'not_observed',
              'max_automatic_retries': 0, 'automatic_retries': 0,
              'retry_decision': 'not_evaluated', 'checkpoints': [],
              'operation': None, 'model_evaluation': False}
    stopped = None

    def checkpoint(event, before_commit):
        nonlocal stopped
        elapsed = clock() - start
        expired = timeout_seconds is not None and elapsed >= timeout_seconds
        requested = bool(cancelled(event))
        result['checkpoints'].append({'event': event, 'elapsed_seconds': elapsed,
                                      'cancel_requested': requested, 'expired': expired})
        if requested:
            result['cancellation'] = ('observed_before_commit' if before_commit
                                      else 'observed_after_commit_not_rolled_back')
        if expired:
            result['deadline'] = ('expired_before_commit' if before_commit
                                  else 'expired_after_commit')
        if before_commit:
            if requested:
                stopped = 'cancelled_before_commit'
                raise CancelBeforeCommit()
            if expired:
                stopped = 'deadline_expired_before_commit'
                raise DeadlineBeforeCommit()

    try:
        checkpoint('before_start', True)
    except (CancelBeforeCommit, DeadlineBeforeCommit):
        result['state'] = stopped
        result['retry_decision'] = 'new_explicit_request_required'
        return result

    def hook(event):
        if event in ('started', 'staged', 'commit_intent'):
            checkpoint(event, True)
        elif event in ('replaced', 'verified', 'completed'):
            checkpoint(event, False)
        # Never interrupt error journaling or request rollback after replacement.

    receipt = atomic.save_fixture(root, expected, hook)
    result['operation'] = receipt
    if stopped and not receipt['replace_returned']:
        # Stop exception is raised synchronously before os.replace is called.
        # A journal write failure still prevents a clean stop declaration.
        if receipt.get('journal_error_type'):
            result['state'] = 'needs_attention'
        else:
            result['state'] = stopped
        result['retry_decision'] = 'new_explicit_request_required'
    elif receipt['state'] == 'completed_in_observed_run':
        result['state'] = ('completed_after_deadline'
                           if result['deadline'] == 'expired_after_commit'
                           else 'completed_in_observed_run')
        result['retry_decision'] = 'do_not_repeat_completed_operation'
    else:
        result['state'] = 'needs_attention'
        result['retry_decision'] = 'inspect_before_any_new_attempt'
    return result


def run_demo():
    cases = []
    for name, cancel in [('cancel_before_commit', lambda e: e == 'commit_intent'),
                         ('cancel_after_commit', lambda e: e == 'replaced')]:
        with tempfile.TemporaryDirectory(prefix='m11-policy-') as directory:
            root = Path(directory)
            (root / 'document.txt').write_bytes(b'original')
            result = run_fixture(root, b'new', cancel_requested=cancel)
            result['case'] = name
            result['observed_target'] = (root / 'document.txt').read_text()
            cases.append(result)
    return {'scope': 'temporary_fixtures_only', 'cases': cases,
            'temporary_files_removed': True, 'model_evaluation': False}


if __name__ == '__main__':
    print(json.dumps(run_demo(), ensure_ascii=False, indent=2))
