#!/usr/bin/env python3
import copy
import hashlib
import json
import unittest
from analyze_clarification_branches import OUTPUT, ROOT, DEPENDENCY, analyze_question, build_result, questions
from check_interpretation_candidates import candidates


class ClarificationTests(unittest.TestCase):
    def test_shared_target_does_not_require_repeated_question(self):
        result = analyze_question(candidates(), 'saw_man', questions()[0])
        self.assertFalse(result['distinguishes_supplied_readings'])
        self.assertEqual(result['recommendation'], 'no_clarification_needed_for_this_target_within_supplied_readings')

    def test_separating_readings_does_not_resolve_every_answer(self):
        result = analyze_question(candidates(), 'speaker_used_telescope', questions()[1])
        self.assertTrue(result['distinguishes_supplied_readings'])
        self.assertEqual([b['target_status'] for b in result['branches']], ['supported', 'unknown'])
        self.assertFalse(result['all_listed_branches_resolve_target'])
        self.assertFalse(result['global_guarantee'])
        self.assertIn('some_answers_can_leave_target_unresolved', result['recommendation'])

    def test_ownership_remains_unknown_despite_singleton_branches(self):
        result = analyze_question(candidates(), 'man_owned_telescope', questions()[1])
        self.assertTrue(all(len(b['remaining_candidate_ids']) == 1 for b in result['branches']))
        self.assertTrue(all(b['target_status'] == 'unknown' for b in result['branches']))
        self.assertEqual(result['recommendation'], 'does_not_resolve_target_in_any_listed_branch')

    def test_world_evidence_is_not_candidate_vote(self):
        result = analyze_question(candidates(), 'man_owned_telescope', questions()[2])
        self.assertEqual(result['branches'], [])
        self.assertEqual(result['analysis_status'], 'requires_separate_world_evidence_protocol')
        self.assertFalse(result['action_authorized'])
        self.assertFalse(result['actual_question_sent'])

    def test_missing_answers_and_unknown_question_kind_rejected(self):
        question = copy.deepcopy(questions()[1])
        question['supplied_answers'].pop('instrument')
        with self.assertRaises(ValueError):
            analyze_question(candidates(), 'saw_man', question)
        question['kind'] = 'unimplemented'
        with self.assertRaises(ValueError):
            analyze_question(candidates(), 'saw_man', question)

    def test_empty_candidate_set_not_vacuous_success(self):
        question = copy.deepcopy(questions()[1])
        question['supplied_answers'] = {}
        result = analyze_question([], 'saw_man', question)
        self.assertFalse(result['all_listed_branches_resolve_target'])
        self.assertEqual(result['recommendation'], 'repair_candidate_coverage_before_partitioning')

    def test_artifact_matches_build_and_hashes(self):
        saved = json.loads((OUTPUT / 'results.json').read_text())
        self.assertEqual(saved.pop('source_sha256'), hashlib.sha256((ROOT / 'tools/analyze_clarification_branches.py').read_bytes()).hexdigest())
        self.assertEqual(saved.pop('candidate_code_sha256'), hashlib.sha256(DEPENDENCY.read_bytes()).hexdigest())
        self.assertEqual(saved, build_result())
        self.assertFalse(saved['evaluation_ready'])
        self.assertEqual(len(saved['analyses']), 9)


if __name__ == '__main__':
    unittest.main()
