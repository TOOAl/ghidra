#!/usr/bin/env python3
"""Shared OS entry point. Never starts a native model engine implicitly.

--check-runtime performs discovery only; --probe-runtime requires explicit policy.
Normal startup still allows memory mode.
Engine/model requests remain governed by state/runtime_profile.json in the bridge.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import subprocess
import sys

from brain_engine.slm_bridge import PortableSLMBridge

ROOT = Path(__file__).resolve().parent


def runtime_report(root: Path) -> dict:
    engine = PortableSLMBridge(root / 'models').detect_active_engine()
    return {
        'schema': 1,
        'root': str(root.resolve()),
        'profile_path': str(root / 'state' / 'runtime_profile.json'),
        'engine_start_policy': 'external_explicit_start_only',
        'native_engine_started': False,
        'model_request_sent': False,
        'request_candidate': engine['online'],
        'selection': engine.get('selection'),
        'automatic_plan': engine.get('automatic_plan'),
        'probes': engine.get('probes', []),
        'inference_verified': False,
        'note': 'Discovery only. Memory mode remains available when model requests are blocked.',
    }


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--host', default='127.0.0.1')
    parser.add_argument('--port', type=int, default=8765)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument('--check-runtime', action='store_true')
    mode.add_argument('--probe-runtime', action='store_true', help='Opt-in loaded Ollama probe; requires state/runtime_probe_policy.json')
    args = parser.parse_args(argv)
    if not 1 <= args.port <= 65535:
        parser.error('port must be between 1 and 65535')
    report = runtime_report(ROOT)
    if args.probe_runtime:
        from brain_engine.runtime_validation import validate_loaded_candidate
        try:
            policy = json.loads((ROOT / 'state' / 'runtime_probe_policy.json').read_text(encoding='utf-8'))
        except Exception:
            policy = None
        validation = validate_loaded_candidate(report.get('automatic_plan') or {}, policy)
        report['validation'] = validation
        report['model_request_sent'] = validation['model_request_sent']
        print(json.dumps(report, ensure_ascii=False, indent=2), flush=True)
        return 0 if validation['status'] == 'response_observed' else 2
    print(json.dumps(report, ensure_ascii=False, indent=2), flush=True)
    if args.check_runtime:
        return 0 if report['request_candidate'] else 2
    # No shell command construction and no engine binary/GGUF auto-selection.
    # Exit status of the UI process is preserved; no detached native model child.
    return subprocess.call(
        [sys.executable, str(ROOT / 'launch_brain.py'), '--host', args.host, '--port', str(args.port)],
        cwd=ROOT,
    )


if __name__ == '__main__':
    raise SystemExit(main())
