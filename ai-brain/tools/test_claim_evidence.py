#!/usr/bin/env python3
"""Evidence-link integrity tests, explicitly not semantic validation tests."""
import copy
from pathlib import Path
import tempfile
import unittest

import check_claim_evidence as gate


class ClaimEvidenceTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        self.source = self.root / 'source.txt'
        self.source.write_text('관측 비율은 감소했다. 원인은 미확정이다.', encoding='utf-8')
        self.manifest = {'schema': 1, 'draft_text': '원인은 미확정입니다.', 'claims': [{
            'claim_text': '원인은 미확정입니다.', 'source_path': 'source.txt',
            'source_sha256': gate.sha(self.source.read_bytes()), 'source_quote': '원인은 미확정이다.',
            'review': {'status': 'reviewed', 'support': 'Source uncertainty retained.',
                       'conditions': 'Observed data only.', 'limits': 'Not causal proof.'}}]}

    def test_links_checked_not_truth_or_delivery(self):
        result = gate.check(self.manifest, self.root)
        self.assertEqual('evidence_links_checked', result['status'])
        self.assertFalse(result['semantic_entailment_verified'])
        self.assertFalse(result['all_claims_covered_automatically'])
        self.assertEqual('not_observed', result['delivery_status'])

    def test_source_change_blocks(self):
        self.source.write_text('changed', encoding='utf-8')
        self.assertEqual('needs_review', gate.check(self.manifest, self.root)['status'])

    def test_fake_quote_blocks(self):
        self.manifest['claims'][0]['source_quote'] = '원인은 확정이다.'
        self.assertEqual('needs_review', gate.check(self.manifest, self.root)['status'])

    def test_claim_absent_from_draft_blocks(self):
        self.manifest['draft_text'] = '다른 답변'
        self.assertEqual('needs_review', gate.check(self.manifest, self.root)['status'])

    def test_empty_or_pending_review_blocks(self):
        for key, value in [('support', ''), ('conditions', ' '), ('limits', ''), ('status', 'pending')]:
            manifest = copy.deepcopy(self.manifest)
            manifest['claims'][0]['review'][key] = value
            self.assertEqual('needs_review', gate.check(manifest, self.root)['status'])

    def test_path_escape_rejected(self):
        self.manifest['claims'][0]['source_path'] = '../elsewhere'
        self.assertEqual('needs_review', gate.check(self.manifest, self.root)['status'])

    def test_symlink_rejected(self):
        link = self.root / 'link'
        link.symlink_to(self.source)
        self.manifest['claims'][0]['source_path'] = 'link'
        self.assertEqual('needs_review', gate.check(self.manifest, self.root)['status'])

    def test_oversize_source_rejected(self):
        self.source.write_bytes(b'x' * 1048577)
        self.assertEqual('needs_review', gate.check(self.manifest, self.root)['status'])

    def test_no_claims_rejected(self):
        self.manifest['claims'] = []
        with self.assertRaises(ValueError):
            gate.check(self.manifest, self.root)

    def test_declared_review_can_be_wrong_not_an_oracle(self):
        # Intentionally invalid entailment with a real quote and claimed review.
        # This test documents the tool's limitation rather than hiding it.
        self.manifest['draft_text'] = '원인은 확정입니다.'
        self.manifest['claims'][0]['claim_text'] = '원인은 확정입니다.'
        result = gate.check(self.manifest, self.root)
        self.assertEqual('evidence_links_checked', result['status'])
        self.assertFalse(result['semantic_entailment_verified'])


if __name__ == '__main__':
    unittest.main()
