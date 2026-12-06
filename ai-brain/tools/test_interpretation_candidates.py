#!/usr/bin/env python3
import copy
import hashlib
import json
import unittest
from check_interpretation_candidates import ROOT, OUTPUT, build_result, candidates, retain, summarize


class CandidateTests(unittest.TestCase):
    def test_shared_fact_answerable_within_candidates(self):
        result = summarize(candidates(), 'saw_man')
        self.assertEqual(result['within_candidate_status'], 'supported')
        self.assertFalse(result['globally_certified'])
        self.assertEqual(result['coverage'], 'not_established')

    def test_attachment_question_local_uncertainty(self):
        self.assertEqual(summarize(candidates(), 'speaker_used_telescope')['within_candidate_status'], 'interpretation_sensitive')
        self.assertEqual(summarize(candidates(), 'man_had_telescope')['within_candidate_status'], 'interpretation_sensitive')
        self.assertEqual(summarize(candidates(), 'man_owned_telescope')['within_candidate_status'], 'unknown')

    def test_clarification_does_not_invent_negative_claims(self):
        result = retain(candidates(), [dict(attachment='seeing_event', source_reference='synthetic:test')])
        self.assertEqual(len(result), 1)
        self.assertEqual(summarize(result, 'speaker_used_telescope')['within_candidate_status'], 'supported')
        self.assertEqual(summarize(result, 'man_had_telescope')['within_candidate_status'], 'unknown')
        self.assertEqual(summarize(result, 'man_owned_telescope')['within_candidate_status'], 'unknown')

    def test_no_match_is_not_vacuous_agreement_or_world_conflict(self):
        result = retain(candidates(), [dict(attachment='absent', source_reference='synthetic:test')])
        answer = summarize(result, 'saw_man')
        self.assertEqual(answer['within_candidate_status'], 'no_remaining_candidate')
        self.assertFalse(answer['globally_certified'])

    def test_no_constraint_preserves_candidates_without_mutating(self):
        original = candidates()
        before = copy.deepcopy(original)
        self.assertEqual(retain(original, []), original)
        summarize(original, 'unmentioned_claim')
        self.assertEqual(original, before)
        self.assertEqual(summarize(original, 'unmentioned_claim')['within_candidate_status'], 'unknown')

    def test_bad_labels_duplicates_and_unattributed_constraints_rejected(self):
        with self.assertRaises(ValueError):
            summarize([candidates()[0], candidates()[0]], 'saw_man')
        bad = candidates()
        bad[0]['claims']['saw_man'] = 'certainly_true'
        with self.assertRaises(ValueError):
            summarize(bad, 'saw_man')
        with self.assertRaises(ValueError):
            retain(candidates(), [dict(attachment='man')])

    def test_saved_file_and_source_hash(self):
        saved = json.loads((OUTPUT / 'results.json').read_text())
        digest = saved.pop('source_sha256')
        self.assertEqual(digest, hashlib.sha256((ROOT / 'tools/check_interpretation_candidates.py').read_bytes()).hexdigest())
        self.assertEqual(saved, build_result())
        self.assertFalse(saved['evaluation_ready'])


if __name__ == '__main__':
    unittest.main()
