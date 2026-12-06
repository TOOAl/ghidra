#!/usr/bin/env python3
"""Hypothetical question analysis on supplied readings, not autonomous questioning."""
import hashlib
import json
from pathlib import Path
from check_interpretation_candidates import candidates, summarize

ROOT = Path(__file__).resolve().parents[1]
OUTPUT = ROOT / 'state/language_understanding/clarification_branches01'
DEPENDENCY = ROOT / 'tools/check_interpretation_candidates.py'


def questions():
    return [
        dict(question_id='repeat_seen', kind='interpretation',
             text='이 문장에서 화자가 그 남자를 보았다는 내용을 말한 것인가?',
             supplied_answers={'instrument': 'yes', 'noun_modifier': 'yes'}),
        dict(question_id='attachment', kind='interpretation',
             text='with the telescope는 보는 데 쓴 도구를 뜻하나, 그 남자를 꾸미나? 둘 다·다른 뜻·불명확이면 그 점을 알려 달라.',
             supplied_answers={'instrument': 'seeing_instrument', 'noun_modifier': 'man_modifier'}),
        dict(question_id='ownership_evidence', kind='world_verification',
             text='현실의 망원경 소유자가 누구인지 뒷받침하는 근거가 있는가?',
             supplied_answers=None),
    ]


def analyze_question(items, target, question):
    baseline = summarize(items, target)['within_candidate_status']
    common = dict(question_id=question['question_id'], target=target, baseline_status=baseline,
                  question=question['text'], question_kind=question['kind'],
                  actual_question_sent=False, action_authorized=False,
                  global_guarantee=False, answer_probabilities=None)
    if question['kind'] == 'world_verification':
        return dict(**common, analysis_status='requires_separate_world_evidence_protocol',
                    branches=[], recommendation='do_not_treat_interpretation_filtering_as_fact_checking')
    if question['kind'] != 'interpretation':
        raise ValueError('unsupported question kind')
    supplied = question['supplied_answers']
    ids = [c['candidate_id'] for c in items]
    if (not isinstance(supplied, dict) or set(supplied) != set(ids)
            or any(not isinstance(a, str) or not a for a in supplied.values())):
        raise ValueError('Every supplied candidate needs one nonempty hypothetical answer')
    groups = {}
    for item in items:
        groups.setdefault(supplied[item['candidate_id']], []).append(item)
    branches = []
    for answer, remaining in groups.items():
        status = summarize(remaining, target)['within_candidate_status']
        branches.append(dict(hypothetical_answer=answer,
                             remaining_candidate_ids=[c['candidate_id'] for c in remaining],
                             target_status=status,
                             target_polarity_resolved=status in ('supported', 'refuted')))
    all_resolved = bool(branches) and all(b['target_polarity_resolved'] for b in branches)
    any_resolved = any(b['target_polarity_resolved'] for b in branches)
    if baseline in ('supported', 'refuted'):
        recommendation = 'no_clarification_needed_for_this_target_within_supplied_readings'
    elif not items:
        recommendation = 'repair_candidate_coverage_before_partitioning'
    elif any_resolved:
        recommendation = 'may_help_but_some_answers_can_leave_target_unresolved' if not all_resolved else 'resolves_target_in_all_listed_branches_only'
    else:
        recommendation = 'does_not_resolve_target_in_any_listed_branch'
    return dict(**common, analysis_status='hypothetical_partition_only', branches=branches,
                distinguishes_supplied_readings=len(groups) > 1,
                all_listed_branches_resolve_target=all_resolved,
                unmodeled_answer_handling='both_other_unclear_or_no_reply_requires_reassessment_not_forced_selection',
                recommendation=recommendation)


def build_result():
    items = candidates()
    return dict(status='author_supplied_question_branch_diagnostic',
                candidates=items, questions=questions(),
                analyses=[analyze_question(items, target, question)
                          for target in ('saw_man', 'speaker_used_telescope', 'man_owned_telescope')
                          for question in questions()],
                new_training_runs=0, model_calls=0, evaluation_ready=False,
                limits=['Candidate readings, question choices and branch answers are supplied by the author.',
                        'No natural-language question generation, answer understanding or probability estimation.',
                        'Distinguishing readings does not necessarily establish a target claim.',
                        'Clarifying intended meaning does not verify real-world truth.'])


def main():
    OUTPUT.mkdir(parents=True, exist_ok=True)
    result = build_result()
    result['source_sha256'] = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    result['candidate_code_sha256'] = hashlib.sha256(DEPENDENCY.read_bytes()).hexdigest()
    (OUTPUT / 'results.json').write_text(json.dumps(result, ensure_ascii=False, indent=2) + '\n')
    for row in result['analyses']:
        print(row['target'], row['question_id'], row['recommendation'])


if __name__ == '__main__':
    main()
