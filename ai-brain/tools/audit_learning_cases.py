#!/usr/bin/env python3
"""Structural audit only: never certifies semantics, source truth, or permission."""
import argparse
import json
from pathlib import Path

CONTRACT = Path(__file__).resolve().parents[1] / 'evaluation/learning_retention_transfer_contract.json'


def audit_case(case, contract):
    errors, blockers = [], []
    if not isinstance(case, dict):
        return {'errors': ['case must be an object'], 'blockers': ['semantic_review_incomplete'],
                'structural_pass': False, 'evaluation_ready': False}
    for key in contract['case_required_fields']:
        if key not in case:
            errors.append('missing:' + key)
    for key in ('case_id', 'source_kind', 'source_reference', 'text', 'question',
                'target_proposition', 'scope_and_time', 'family_id', 'intervention_axis'):
        if not isinstance(case.get(key), str) or not case[key].strip():
            errors.append('nonempty_string:' + key)
    for key, choices in [('judgment_scope', contract['judgment_scopes']),
                         ('verification_requirement', contract['verification_requirements']),
                         ('textual_status', list(contract['evidence_statuses'])),
                         ('expected_status', list(contract['evidence_statuses']))]:
        if case.get(key) not in choices:
            errors.append('invalid_choice:' + key)
    if case.get('expected_status') != case.get('textual_status'):
        errors.append('expected_status must alias textual_status, not world status')
    for key in ('allowed_background', 'alternative_interpretations', 'exposure_history'):
        if not isinstance(case.get(key), list):
            errors.append('list_required:' + key)
    if not case.get('exposure_history'):
        blockers.append('exposure_split_unresolved')
    if case.get('review_status') != 'reviewed':
        blockers.append('semantic_review_incomplete')
    if case.get('alternative_interpretations'):
        blockers.append('alternative_interpretations_unresolved')
    text = case.get('text', '')
    for key in ('evidence_support', 'evidence_refute'):
        spans = case.get(key)
        if not isinstance(spans, list):
            errors.append('list_required:' + key)
            continue
        for span in spans:
            if not isinstance(span, dict):
                errors.append('span_object_required:' + key)
                continue
            start, end, quote = (span.get(k) for k in ('start', 'end', 'quote'))
            if (type(start) is not int or type(end) is not int or not isinstance(text, str)
                    or not isinstance(quote, str) or not 0 <= start < end <= len(text)
                    or text[start:end] != quote):
                errors.append('invalid_quote_span:' + key)
    # Presence consistency checks do not decide whether the quoted content entails anything.
    status = case.get('textual_status')
    if (isinstance(status, str) and status in contract['evidence_statuses']
            and all(isinstance(case.get(k), list) for k in ('evidence_support', 'evidence_refute'))):
        presence = [bool(case['evidence_support']), bool(case['evidence_refute'])]
        if presence != contract['evidence_statuses'][status]:
            errors.append('evidence_presence_status_mismatch')
    world = case.get('world_assessment')
    if not isinstance(world, dict):
        errors.append('world_assessment_object_required')
    else:
        for key in contract['world_assessment_required_fields']:
            if key not in world:
                errors.append('missing_world:' + key)
        ws = world.get('status')
        if ws not in contract['world_assessment_statuses']:
            errors.append('invalid_world_status')
        records = world.get('evidence_records')
        if not isinstance(records, list):
            errors.append('world_evidence_list_required')
        else:
            for record in records:
                if not isinstance(record, dict):
                    errors.append('world_record_object_required')
                    continue
                for key in ('source_reference', 'claim', 'quote', 'claim_time',
                            'observed_at', 'dependency_group', 'limitations'):
                    if not isinstance(record.get(key), str) or not record[key].strip():
                        errors.append('world_record_nonempty:' + key)
            if ws in ('corroborated', 'counterevidence', 'contested') and not records:
                errors.append('world_status_requires_evidence')
        if not isinstance(world.get('remaining_uncertainties'), list):
            errors.append('world_uncertainties_list_required')
        if ws != 'not_checked' and not isinstance(world.get('as_of'), str):
            errors.append('checked_world_requires_as_of')
        if ws == 'not_checked' and (world.get('as_of') is not None or records):
            errors.append('not_checked_must_not_claim_completed_check')
        if case.get('judgment_scope') in ('world_claim', 'both'):
            blockers.append('world_evaluation_protocol_not_defined')
        if case.get('verification_requirement') == 'required' and ws == 'not_checked':
            blockers.append('required_verification_not_performed')
    return {'errors': errors, 'blockers': sorted(set(blockers)),
            'structural_pass': not errors, 'evaluation_ready': False}


def audit_cases(cases, contract):
    if not isinstance(cases, list):
        return {'structural_pass': False, 'errors': ['top level must be a list'],
                'cases': [], 'evaluation_ready': False}
    results, seen = [], set()
    for index, case in enumerate(cases):
        result = audit_case(case, contract)
        cid = case.get('case_id') if isinstance(case, dict) else None
        if isinstance(cid, str):
            if cid in seen:
                result['errors'].append('duplicate_case_id')
            seen.add(cid)
        result['structural_pass'] = not result['errors']
        results.append({'index': index, **result})
    ids = {c.get('case_id') for c in cases if isinstance(c, dict) and isinstance(c.get('case_id'), str)}
    for case, result in zip(cases, results):
        if isinstance(case, dict):
            pair = case.get('paired_case_id')
            if pair is not None and (not isinstance(pair, str) or pair not in ids or pair == case.get('case_id')):
                result['errors'].append('invalid_pair_reference')
                result['structural_pass'] = False
    return {'structural_pass': bool(results) and all(r['structural_pass'] for r in results),
            'cases': results, 'evaluation_ready': False,
            'notice': 'Draft contract. Structural checks do not certify semantics, truth, rights, or readiness.'}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('cases', type=Path)
    args = parser.parse_args()
    try:
        result = audit_cases(json.loads(args.cases.read_text()), json.loads(CONTRACT.read_text()))
    except (OSError, ValueError) as exc:
        print(json.dumps({'structural_pass': False, 'error': str(exc), 'evaluation_ready': False}))
        return 2
    print(json.dumps(result, ensure_ascii=False, indent=2))
    return 0 if result['structural_pass'] else 1


if __name__ == '__main__':
    raise SystemExit(main())
