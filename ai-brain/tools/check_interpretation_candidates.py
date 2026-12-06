#!/usr/bin/env python3
"""Question-local agreement on supplied interpretations; no parsing or fact checking."""
import copy
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUTPUT = ROOT / 'state/language_understanding/interpretation_candidates01'
VALID = {'supported', 'refuted', 'unknown', 'conflict'}


def candidates():
    # Open-world annotations: omission of a fact never means its negation.
    return [
        dict(candidate_id='instrument', attachment='seeing_event',
             explanation='with the telescope specifies the instrument used for seeing',
             claims=dict(saw_man='supported', speaker_used_telescope='supported',
                         man_had_telescope='unknown', man_owned_telescope='unknown')),
        dict(candidate_id='noun_modifier', attachment='man',
             explanation='with the telescope modifies the man',
             claims=dict(saw_man='supported', speaker_used_telescope='unknown',
                         man_had_telescope='supported', man_owned_telescope='unknown')),
    ]


def summarize(items, query):
    if len({c['candidate_id'] for c in items}) != len(items):
        raise ValueError('duplicate candidate id')
    rows = []
    for candidate in items:
        status = candidate['claims'].get(query, 'unknown')
        if status not in VALID:
            raise ValueError('invalid evidence status')
        rows.append(dict(candidate_id=candidate['candidate_id'], status=status))
    values = {row['status'] for row in rows}
    if not values:
        status = 'no_remaining_candidate'
    elif len(values) == 1:
        status = next(iter(values))
    else:
        status = 'interpretation_sensitive'
    return dict(query=query, within_candidate_status=status, candidate_statuses=rows,
                coverage='not_established', globally_certified=False,
                world_verification='not_checked')


def retain(items, constraints):
    """Constraints are externally supplied semantic selections, not parsed language."""
    if any(set(c) != {'attachment', 'source_reference'} or not c['source_reference'] for c in constraints):
        raise ValueError('Each supplied constraint needs an attachment and provenance')
    return [copy.deepcopy(c) for c in items if all(c['attachment'] == x['attachment'] for x in constraints)]


def build_result():
    base = candidates()
    scenarios = [
        ('base', [], 'No disambiguating context supplied.'),
        ('instrument_clarified', [dict(attachment='seeing_event', source_reference='synthetic:speaker_clarification_instrument')],
         'Hypothetical explicit clarification of intended attachment, authored not observed.'),
        ('modifier_clarified', [dict(attachment='man', source_reference='synthetic:speaker_clarification_modifier')],
         'Hypothetical explicit clarification of intended attachment, authored not observed.'),
        ('no_match', [dict(attachment='outside_supplied_candidates', source_reference='synthetic:coverage_failure_probe')],
         'Supplied selection has no matching candidate; do not infer that the world is inconsistent.'),
    ]
    result = []
    for sid, constraints, note in scenarios:
        remaining = retain(base, constraints)
        result.append(dict(scenario_id=sid, constraints=constraints, note=note,
                           remaining_candidate_ids=[c['candidate_id'] for c in remaining],
                           answers=[summarize(remaining, query) for query in base[0]['claims']]))
    return dict(status='synthetic_development_on_author_supplied_interpretations',
                text='I saw the man with the telescope.',
                source_kind='assistant_development_example_not_external_test_item',
                usage='Illustrative attachment ambiguity; no originality or empirical frequency claim.',
                candidates=base, scenarios=result, evaluation_ready=False,
                new_training_runs=0, model_calls=0,
                limits=['Two selected attachment readings are not certified exhaustive.',
                        'Readings are interpretations, not mutually exclusive world states.',
                        'Having a telescope is not owning it.',
                        'A missing assertion is unknown, not refuted.',
                        'All labels and disambiguation constraints are author supplied.',
                        'No_remaining_candidate may mean missing interpretations, erroneous annotation, or conflicting constraints.'])


def main():
    OUTPUT.mkdir(parents=True, exist_ok=True)
    result = build_result()
    result['source_sha256'] = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    (OUTPUT / 'results.json').write_text(json.dumps(result, ensure_ascii=False, indent=2) + '\n')
    for scenario in result['scenarios']:
        print(scenario['scenario_id'], {a['query']: a['within_candidate_status'] for a in scenario['answers']})


if __name__ == '__main__':
    main()
