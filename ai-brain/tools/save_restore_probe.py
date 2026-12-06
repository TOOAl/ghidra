#!/usr/bin/env python3
"""Phase 4: small isolated transfer fixture, NOT a full brain backup/restore.

Run only on trusted single-writer directories. Python byte files only; no native
runtime/model. CLI creates and cleans its own temporary roots.
"""
import hashlib
import json
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile

import save_policy_probe as policy

TOOLS = ('save_outcome_probe.py', 'atomic_save_probe.py', 'save_policy_probe.py')


def inventory(root):
    root = Path(root).absolute()
    if not root.is_dir() or any(p.is_symlink() for p in [root, *root.parents]):
        raise ValueError('trusted non-symlink directory required')
    files = {}
    for path in sorted(root.rglob('*')):
        if path.is_symlink():
            raise ValueError('links rejected')
        if path.is_dir():
            continue
        if not path.is_file():
            raise ValueError('regular files only')
        with path.open('rb') as stream:
            data = stream.read(1048577)
        if len(data) > 1048576:
            raise ValueError('file exceeds fixture budget')
        files[path.relative_to(root).as_posix()] = hashlib.sha256(data).hexdigest()
        if len(files) > 64:
            raise ValueError('fixture exceeds file budget')
    return files


def verify(root, expected):
    actual = inventory(root)
    return {'matched': actual == expected,
            'missing': sorted(set(expected) - set(actual)),
            'extra': sorted(set(actual) - set(expected)),
            'changed': sorted(k for k in set(actual) & set(expected)
                              if actual[k] != expected[k])}


def build_fixture(root):
    root = Path(root)
    root.mkdir(exist_ok=False)
    (root / 'tools').mkdir()
    state = root / 'state'
    state.mkdir()
    for name in TOOLS:
        shutil.copyfile(Path(__file__).parent / name, root / 'tools' / name)
    (state / 'document.txt').write_bytes(b'original')
    receipt = policy.run_fixture(state, '복원 검사 대상\n'.encode('utf-8'))
    if receipt['state'] != 'completed_in_observed_run':
        raise RuntimeError('source fixture did not complete')
    (state / 'policy_receipt.json').write_text(json.dumps(receipt, ensure_ascii=False), encoding='utf-8')
    return inventory(root)


def restore_fixture(source, destination, expected):
    source = Path(source).absolute()
    destination = Path(destination).absolute()
    if (destination.is_relative_to(source) or source.is_relative_to(destination) or
            destination.exists() or destination.is_symlink()):
        raise ValueError('new, separate destination required')
    if not destination.parent.is_dir() or any(p.is_symlink() for p in destination.parents):
        raise ValueError('trusted existing destination parent required')
    if not verify(source, expected)['matched']:
        raise ValueError('source changed before copy')
    shutil.copytree(source, destination)
    result = verify(destination, expected)
    if not result['matched']:
        raise ValueError('destination does not match source snapshot')
    return result


def inspect_at_destination(destination, expected):
    # Do not import or run transferred code unless the trusted snapshot matches.
    destination = Path(destination).absolute()
    integrity = verify(destination, expected)
    if not integrity['matched']:
        return {'state': 'blocked', 'integrity': integrity, 'executed': False}
    script = '''import json,sys
from pathlib import Path
root=Path(sys.argv[1])
sys.path.insert(0,str(root/'tools'))
import atomic_save_probe as atomic
import save_policy_probe as policy
receipt=json.loads((root/'state/policy_receipt.json').read_text(encoding='utf-8'))
operation=receipt['operation']
inspection=atomic.inspect_fixture(root/'state',operation['journal'])
issues=[]
if receipt.get('schema') != 1 or operation.get('schema', 1) != 1:
    issues.append('unsupported_receipt_schema')
if receipt.get('state') != 'completed_in_observed_run':
    issues.append('stored_policy_not_cleanly_completed')
if receipt.get('deadline') != 'not_observed':
    issues.append('stored_deadline_warning_or_unknown')
if receipt.get('cancellation') != 'not_observed':
    issues.append('stored_cancellation_warning_or_unknown')
if not operation.get('operation_id') or operation.get('operation_id') != inspection.get('operation_id'):
    issues.append('operation_id_mismatch_or_unknown')
if (operation.get('state') != 'completed_in_observed_run' or
    operation.get('replace_returned') is not True or
    'error_type' in operation or 'journal_error_type' in operation):
    issues.append('stored_operation_error_or_incomplete')
clean=not issues and inspection['state']=='recorded_complete_and_current_match'
print(json.dumps({'inspection':inspection,
                  'stored_policy_check':{'issues':issues,'state':receipt.get('state'),
                      'deadline':receipt.get('deadline'),'cancellation':receipt.get('cancellation')},
                  'isolated_policy_smoke':policy.run_demo() if clean else None},ensure_ascii=False))
'''
    child = subprocess.run([sys.executable, '-B', '-c', script, str(destination)],
                           cwd=destination, capture_output=True, text=True,
                           encoding='utf-8', timeout=20)
    # -B avoids writing pycache into the transferred snapshot.
    post = verify(destination, expected)
    try:
        report = json.loads(child.stdout) if child.returncode == 0 else None
        checks_ok = bool(report and
                         report['inspection']['state'] == 'recorded_complete_and_current_match' and
                         not report['stored_policy_check']['issues'] and
                         [c['state'] for c in report['isolated_policy_smoke']['cases']] ==
                         ['cancelled_before_commit', 'completed_in_observed_run'])
    except (ValueError, KeyError, TypeError):
        report, checks_ok = None, False
    return {'state': 'fixture_checks_passed' if checks_ok and post['matched'] else 'needs_attention',
            'executed': True, 'returncode': child.returncode, 'integrity': integrity,
            'post_integrity': post, 'report': report, 'stderr': child.stderr,
            'host_python': sys.version.split()[0], 'same_host_only': True,
            'model_evaluation': False}


def run_demo():
    with tempfile.TemporaryDirectory(prefix='m11-restore-') as directory:
        root = Path(directory)
        source, dest = root / '원본', root / '복원 위치 with spaces'
        expected = build_fixture(source)
        restored = restore_fixture(source, dest, expected)
        execution = inspect_at_destination(dest, expected)
        source_unchanged = verify(source, expected)['matched']
    return {'scope': 'small_temporary_fixture_same_host', 'manifest': expected,
            'restore': restored, 'destination_execution': execution,
            'source_unchanged': source_unchanged, 'temporary_files_removed': True,
            'real_external_drive_test': False, 'cross_os_test': False}


if __name__ == '__main__':
    result = run_demo()
    print(json.dumps(result, ensure_ascii=False, indent=2))
    raise SystemExit(0 if result['destination_execution']['state'] == 'fixture_checks_passed'
                     and result['source_unchanged'] else 2)
