#!/usr/bin/env python3
import hashlib
import json
import unittest
from audit_learning_cases import CONTRACT, audit_cases
from prepare_scope_diagnostics import ROOT, build_cases


class ScopeDiagnosticTests(unittest.TestCase):
    def setUp(self):
        self.cases = build_cases()
        self.contract = json.loads(CONTRACT.read_text())

    def test_generation_matches_saved_cases(self):
        saved = json.loads((ROOT / 'state/language_understanding/scope_diagnostics01/cases.json').read_text())
        self.assertEqual(self.cases, saved)
        self.assertEqual(self.cases, build_cases())

    def test_all_structural_pass_but_none_ready(self):
        result = audit_cases(self.cases, self.contract)
        self.assertTrue(result['structural_pass'], result)
        self.assertFalse(result['evaluation_ready'])
        for case in result['cases']:
            self.assertIn('semantic_review_incomplete', case['blockers'])
            self.assertFalse(case['evaluation_ready'])

    def test_scope_pair_does_not_copy_world_confirmation(self):
        a, b = self.cases[:2]
        self.assertEqual(a['text'], b['text'])
        self.assertEqual(a['textual_status'], b['textual_status'])
        self.assertNotEqual(a['judgment_scope'], b['judgment_scope'])
        for case in (a, b):
            self.assertEqual(case['world_assessment']['status'], 'not_checked')
            self.assertEqual(case['world_assessment']['evidence_records'], [])
        result = audit_cases([b], self.contract)
        self.assertIn('required_verification_not_performed', result['cases'][0]['blockers'])

    def test_reciprocal_pairs_and_all_textual_states(self):
        indexed = {c['case_id']: c for c in self.cases}
        self.assertEqual(len(indexed), 8)
        for case in self.cases:
            self.assertEqual(indexed[case['paired_case_id']]['paired_case_id'], case['case_id'])
        self.assertEqual({c['textual_status'] for c in self.cases}, set(self.contract['evidence_statuses']))

    def test_hashes_and_provenance(self):
        folder = ROOT / 'state/language_understanding/scope_diagnostics01'
        manifest = json.loads((folder / 'manifest.json').read_text())
        self.assertEqual(manifest['cases_sha256'], hashlib.sha256((folder / 'cases.json').read_bytes()).hexdigest())
        self.assertEqual(manifest['generator_sha256'], hashlib.sha256((ROOT / 'tools/prepare_scope_diagnostics.py').read_bytes()).hexdigest())
        for case in self.cases:
            self.assertEqual(case['text_sha256'], hashlib.sha256(case['text'].encode()).hexdigest())
            self.assertEqual(case['source_kind'], 'assistant_synthetic_development')
            self.assertNotEqual(case['review_status'], 'reviewed')


if __name__ == '__main__':
    unittest.main()
