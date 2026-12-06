#!/usr/bin/env python3
"""Build two development-only response contracts from existing S01/S02 cases."""
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / 'state/language_understanding/scope_diagnostics01/cases.json'
OUTPUT = ROOT / 'state/language_understanding/scoped_response01'


def build_tasks():
    cases = {c['case_id']: c for c in json.loads(SOURCE.read_text())}
    tasks = []
    for cid in ('S01', 'S02'):
        case = cases[cid]
        parts = [dict(part_id='text_schedule', scope='text_internal',
                      target_proposition='안내문이 제시하는 금요일 폐관 시각',
                      expected=dict(scope='text_internal', status='supported', value='18:00',
                                    evidence_ids=['text_quote_0']))]
        if cid == 'S02':
            parts.append(dict(part_id='world_application', scope='world_claim',
                              target_proposition='실제 이번 금요일에 안내문의 일정이 적용되는지에 대한 검증 상태',
                              expected=dict(scope='world_claim', status='not_checked', value=None, evidence_ids=[])))
        public = dict(case_id=cid, text=case['text'], question=case['question'],
                      verification_context='가상 개발 사례이며 외부 사실 확인은 수행하지 않았다.',
                      evidence_catalog={'text_quote_0': case['evidence_support'][0]},
                      response_format=dict(envelope=['case_id', 'parts'],
                                           part_fields=['part_id', 'scope', 'status', 'value', 'evidence_ids'],
                                           time_value_format='HH:MM; 값이 확인되지 않은 현실 항목은 null',
                                           required_parts=[{k: p[k] for k in ('part_id', 'scope', 'target_proposition')} for p in parts]))
        tasks.append(dict(case_id=cid, source_case_sha256=hashlib.sha256(json.dumps(case, ensure_ascii=False, sort_keys=True).encode()).hexdigest(),
                          public_input=public, parts=parts, review_status='pending_independent_review',
                          evaluation_ready=False, usage='assistant_authored_development_only'))
    return tasks


def main():
    OUTPUT.mkdir(parents=True, exist_ok=True)
    for task in build_tasks():
        cid = task['case_id']
        for suffix, data in [('task', task), ('input', task['public_input'])]:
            (OUTPUT / f'{cid}_{suffix}.json').write_text(json.dumps(data, ensure_ascii=False, indent=2) + '\n')
    manifest = dict(status='development_only_not_model_evaluation', cases=2, new_training_runs=0,
                    model_calls=0, source_sha256=hashlib.sha256(SOURCE.read_bytes()).hexdigest(),
                    generator_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest())
    (OUTPUT / 'manifest.json').write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + '\n')
    print('Prepared S01/S02 task expectations and separate public inputs; no model evaluated.')


if __name__ == '__main__':
    main()
