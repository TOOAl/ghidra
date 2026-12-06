#!/usr/bin/env python3
"""New observer gates must catch deliberately reintroduced defects.

Only isolated copies are mutated; the working tree and its bytecode are untouched.
A traceback/crash does not count as an expected assertion failure.
"""
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

BRAIN = Path(__file__).resolve().parent.parent
MUTATIONS = [
    ('negation collapsed', 'brain_engine/evidence_monitor.py',
     "verb.lower() == 'supports'", 'True', 'test_english_negation'),
    ('swallowed exceptions invisible', 'brain_engine/evidence_monitor.py',
     "audit.event('exception_raised', site, typ, count)", 'pass', 'test_swallowed_engine_exception_observed'),
    ('empty model list called online', 'brain_engine/slm_bridge.py',
     'if models and active is None:', "if active is None:\n                    models = models or ['phantom']", 'test_empty_model_list_is_not_online'),
    ('PID reuse ignored', 'brain_engine/evidence_monitor.py',
     "current['status'] = 'pid_reused'", "current['status'] = 'alive'", 'test_pid_reuse_not_same_process'),
    ('context erased', 'brain_engine/evidence_monitor.py',
     "groups.setdefault((claim['scope'], claim['subject'], claim['key']), []).append(claim)",
     "groups.setdefault(('unspecified', claim['subject'], claim['key']), []).append(claim)",
     'test_explicit_context_separation'),
]


def run(root, test=None):
    env = dict(os.environ, PYTHONPYCACHEPREFIX=str(root / 'isolated-pyc'))
    args = [sys.executable, '-m', 'unittest', 'test_evidence_monitor' +
            ('.EvidenceTests.' + test if test else '')]
    return subprocess.run(args, cwd=root / 'tools', env=env, text=True,
                          capture_output=True, timeout=60)


def main():
    failures = []
    with tempfile.TemporaryDirectory(prefix='evidence_mut_') as tmp:
        base = Path(tmp)
        for index, (name, target, old, new, test) in enumerate(MUTATIONS):
            root = base / str(index)
            shutil.copytree(BRAIN / 'brain_engine', root / 'brain_engine',
                            ignore=shutil.ignore_patterns('__pycache__'))
            (root / 'tools').mkdir()
            shutil.copy2(BRAIN / 'tools/test_evidence_monitor.py', root / 'tools/test_evidence_monitor.py')
            baseline = run(root, test)
            if baseline.returncode:
                failures.append(name + ': baseline failed')
                print(baseline.stdout + baseline.stderr)
                continue
            path = root / target
            text = path.read_text(encoding='utf-8')
            if text.count(old) != 1:
                failures.append(name + ': anchor drift')
                continue
            path.write_text(text.replace(old, new, 1), encoding='utf-8')
            # A distinct cache is essential even for same-length, same-second mutations.
            shutil.rmtree(root / 'isolated-pyc', ignore_errors=True)
            result = run(root, test)
            output = result.stdout + result.stderr
            caught = result.returncode != 0 and ('FAIL: ' + test) in output and 'ERROR:' not in output
            print(('CAUGHT ' if caught else 'MISSED/CRASHED ') + name)
            if not caught:
                failures.append(name)
                print(output)
    if failures:
        print('FAILED:', ', '.join(failures))
        return 1
    print(f'PASS: {len(MUTATIONS)}/{len(MUTATIONS)} defects caught by expected assertions')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
