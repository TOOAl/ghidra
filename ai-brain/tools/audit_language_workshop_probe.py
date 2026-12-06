#!/usr/bin/env python3
"""Print existing authored development probe error classifications; no training."""
import json
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from brain_engine.language_workshop import LanguageWorkshop
from brain_engine.language_workshop_probe_audit import audit_probe


def main():
    root = Path(__file__).resolve().parents[1]
    status = LanguageWorkshop(root).status()
    if status['status'] != 'complete' or not status.get('restored_receipt'):
        raise SystemExit('no validated, restored development receipt')
    folder = root/'state/language_understanding/workshop_runs'/status['id']
    report = json.loads((folder/'result.json').read_text())
    cases = json.loads((root/'evaluation/language_forge_counterfactual_dev_20261108.json').read_text())['cases']
    for arm in report['conditions']:
        print(json.dumps({'condition': {key: arm[key] for key in
                             ('state_weight','stop_state_encoder','project_conflict')},
                          'origin':'authored_exposed_development_not_independent',
                          'rows': audit_probe(cases, arm['probe']['predictions'])},ensure_ascii=False))


if __name__ == '__main__':
    main()
