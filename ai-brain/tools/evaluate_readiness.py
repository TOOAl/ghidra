#!/usr/bin/env python3
"""Offline, reproducible pilot baseline and measured resource inventory.

Never downloads models or trains them. Labels remain provisional until reviewed.
Hardware observations describe this host/container, not the eventual USB host.
"""
from __future__ import annotations

import argparse
from collections import Counter
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import platform
import shutil
import subprocess
import sys
import time

BRAIN = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(BRAIN))
from brain_engine.evidence_monitor import extract_assertion, scan_documents

LABELS = {'contradiction', 'compatible', 'context_difference', 'needs_context'}


def read_text(path):
    try:
        return path.read_text().strip()
    except OSError:
        return None


def cgroup_limits(base=Path('/sys/fs/cgroup'), membership=Path('/proc/self/cgroup')):
    paths = []
    text = read_text(membership) or ''
    for line in text.splitlines():
        if line.startswith('0::'):
            relative = line.split('::', 1)[1].lstrip('/')
            if '..' not in Path(relative).parts:
                current = base / relative
                while True:
                    paths.append(current)
                    if current == base:
                        break
                    current = current.parent
    if base not in paths:
        paths.append(base)
    memory, remaining, cpu = [], [], []
    for path in paths:
        limit, used = read_text(path / 'memory.max'), read_text(path / 'memory.current')
        if limit and limit.isdigit():
            memory.append(int(limit))
            if used and used.isdigit():
                remaining.append(max(0, int(limit) - int(used)))
        quota = read_text(path / 'cpu.max')
        if quota:
            parts = quota.split()
            if len(parts) == 2 and all(p.isdigit() for p in parts) and int(parts[1]) > 0:
                cpu.append(int(parts[0]) / int(parts[1]))
    return {'memory_limit_bytes': min(memory) if memory else None,
            'memory_headroom_bytes': min(remaining) if remaining else None,
            'cpu_quota_cores': min(cpu) if cpu else None,
            'note': 'None means unobserved/unlimited in visible cgroup-v2 hierarchy; not zero.'}


def resource_inventory(root):
    mem = {}
    text = read_text(Path('/proc/meminfo')) or ''
    for line in text.splitlines():
        parts = line.replace(':', '').split()
        if len(parts) >= 2 and parts[1].isdigit():
            mem[parts[0]] = int(parts[1]) * 1024
    limits = cgroup_limits()
    observed_available = [x for x in (mem.get('MemAvailable'), limits['memory_headroom_bytes']) if x is not None]
    affinity = len(os.sched_getaffinity(0)) if hasattr(os, 'sched_getaffinity') else None
    disk = shutil.disk_usage(root)
    gpu = {'status': 'unverified', 'reason': 'nvidia-smi unavailable; this does not prove no GPU'}
    executable = shutil.which('nvidia-smi')
    if executable:
        try:
            cp = subprocess.run([executable, '--query-gpu=name,memory.total,memory.free',
                                 '--format=csv,noheader,nounits'], capture_output=True, text=True, timeout=5)
            gpu = {'status': 'observed' if cp.returncode == 0 else 'probe_failed',
                   'csv_name_totalMiB_freeMiB': cp.stdout.strip() if cp.returncode == 0 else None}
        except (OSError, subprocess.TimeoutExpired) as exc:
            gpu = {'status': 'probe_failed', 'reason': type(exc).__name__}
    models = []
    model_dir = root / 'models'
    if model_dir.exists():
        for path in sorted(model_dir.rglob('*')):
            if path.is_file() and not path.is_symlink() and path.suffix.lower() in {
                    '.gguf', '.sbrain', '.safetensors', '.bin'}:
                models.append({'path': path.relative_to(root).as_posix(), 'bytes': path.stat().st_size,
                               'format': path.suffix, 'ability_verified': False})
    return {'system': platform.system(), 'architecture': platform.machine(),
            'python': platform.python_version(), 'logical_cpu_count': os.cpu_count(),
            'cpu_affinity_count': affinity, 'cgroup_v2': limits,
            'host_memory_total_bytes': mem.get('MemTotal'),
            'observed_memory_headroom_upper_bound_bytes': min(observed_available) if observed_available else None,
            'disk_free_bytes': disk.free, 'gpu': gpu, 'models': models,
            'runtime_directory_present': (root / 'runtime').is_dir(),
            'warning': 'A snapshot, not a safe model-size budget or training feasibility proof.'}


def load_cases(path, vault):
    data = json.loads(path.read_text(encoding='utf-8'))
    if data.get('schema') != 1 or not isinstance(data.get('cases'), list) or not data['cases']:
        raise ValueError('Invalid or empty dataset')
    ids = set()
    for case in data['cases']:
        if case['id'] in ids or case['expected'] not in LABELS:
            raise ValueError('Duplicate ID or invalid label')
        ids.add(case['id'])
        if not all(isinstance(case[k], str) and case[k].strip() for k in ('a', 'b', 'rationale')):
            raise ValueError('Empty text or rationale')
        review = case['review']
        if review['status'] not in {'pending_human', 'human_reviewed'}:
            raise ValueError('Invalid review status')
        if review['status'] == 'human_reviewed' and not review.get('reviewer'):
            raise ValueError('Reviewed case needs a reviewer identifier')
        source = case['source']
        rel = Path(source['path'])
        if rel.is_absolute() or '..' in rel.parts:
            raise ValueError('Unsafe source path')
        src = vault / rel
        if not src.resolve().is_relative_to(vault.resolve()):
            raise ValueError('Source escapes vault')
        raw = src.read_bytes()
        if hashlib.sha256(raw).hexdigest() != source['sha256']:
            raise ValueError('Source drift: ' + source['path'])
        lines = raw.decode('utf-8').splitlines()
        number = source['line']
        if not isinstance(number, int) or number < 1 or number > len(lines) or lines[number - 1] != source['excerpt']:
            raise ValueError('Source excerpt mismatch')
    return data['cases']


def predict_rule(case):
    left, right = case.get('context_a'), case.get('context_b')
    if left and right and left != right:
        return 'context_difference'
    a, b = extract_assertion(case['a']), extract_assertion(case['b'])
    if not a or not b or a[:2] != b[:2]:
        return 'needs_context'
    if a[2] == b[2]:
        return 'compatible'
    # Different values alone do not establish a common time/condition.
    return 'contradiction' if left and left == right else 'needs_context'


def metrics(rows):
    confusion = Counter((r['expected'], r['predicted']) for r in rows)
    true_positive = confusion['contradiction', 'contradiction']
    false_positive = sum(n for (e, p), n in confusion.items() if p == 'contradiction' and e != p)
    false_negative = sum(n for (e, p), n in confusion.items() if e == 'contradiction' and e != p)
    return {'cases': len(rows), 'exact_label_agreement':
            sum(r['expected'] == r['predicted'] for r in rows) / len(rows) if rows else None,
            'contradiction_precision': true_positive / (true_positive + false_positive) if true_positive + false_positive else None,
            'contradiction_recall': true_positive / (true_positive + false_negative) if true_positive + false_negative else None,
            'false_contradictions': false_positive, 'missed_or_deferred_contradictions': false_negative,
            'needs_context_predictions': sum(r['predicted'] == 'needs_context' for r in rows),
            'confusion': [{'expected': e, 'predicted': p, 'count': n} for (e, p), n in sorted(confusion.items())]}


def evaluate(dataset, root=BRAIN, probe=False):
    cases = load_cases(dataset, root / 'vault')
    started = time.perf_counter()
    rows = [{'id': c['id'], 'kind': c['kind'], 'family': c['family'], 'expected': c['expected'],
             'predicted': predict_rule(c), 'human_reviewed': c['review']['status'] == 'human_reviewed'} for c in cases]
    elapsed = time.perf_counter() - started
    scan_started = time.perf_counter()
    scan = scan_documents(root / 'vault')
    scan_elapsed = time.perf_counter() - scan_started
    reviewed = [r for r in rows if r['human_reviewed']]
    report = {'schema': 1, 'measured_at': datetime.now(timezone.utc).isoformat(),
              'dataset_sha256': hashlib.sha256(dataset.read_bytes()).hexdigest(),
              'extractor_sha256': hashlib.sha256((root / 'brain_engine/evidence_monitor.py').read_bytes()).hexdigest(),
              'resources': resource_inventory(root),
              'corpus': {k: scan[k] for k in ('files_total', 'files_scanned', 'coverage', 'errors', 'conflict_groups_total')},
              'rule_seconds_total': elapsed, 'corpus_scan_seconds': scan_elapsed,
              'draft_metrics_by_kind': {kind: metrics([r for r in rows if r['kind'] == kind]) for kind in sorted({r['kind'] for r in rows})},
              'human_reviewed_cases': len(reviewed), 'pending_human_cases': len(rows) - len(reviewed),
              'human_validated_metrics': metrics(reviewed) if reviewed else None,
              'case_results': rows, 'local_model_benchmark': {'status': 'not_run'},
              'decision': 'Do not select or train a model from provisional pilot scores. Human review and target-host measurements required.'}
    if probe:
        from brain_engine.slm_bridge import PortableSLMBridge
        # Bypass constructor: inventory/probe must not create a models directory.
        bridge = object.__new__(PortableSLMBridge)
        bridge.models_dir = root / 'models'
        report['local_endpoint_inventory'] = bridge.detect_active_engine()
        report['local_model_benchmark']['reason'] = 'Readiness probe only; no generation or model download'
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--dataset', type=Path, default=BRAIN / 'evaluation/contradiction_pilot.json')
    parser.add_argument('--output', type=Path, default=BRAIN / 'state/evaluation/readiness.json')
    parser.add_argument('--probe-local', action='store_true', help='Probe configured loopback endpoints; no generation')
    args = parser.parse_args()
    report = evaluate(args.dataset, probe=args.probe_local)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
    print(json.dumps({k: report[k] for k in ('human_reviewed_cases', 'pending_human_cases', 'draft_metrics_by_kind', 'decision')}, ensure_ascii=False, indent=2))
    print('Report:', args.output)


if __name__ == '__main__':
    main()
