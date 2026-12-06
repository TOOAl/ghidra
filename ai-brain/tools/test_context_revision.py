#!/usr/bin/env python3
"""Structural safeguards, NOT proof of semantic/translation correctness."""
import copy
import json
from pathlib import Path
import subprocess
import sys
import unittest

from build_context_revision import build, proposal_digest, render
from score_bilingual_context import content_digest, score

ROOT = Path(__file__).resolve().parent.parent


class RevisionTests(unittest.TestCase):
    def setUp(self):
        self.source_path = ROOT/'evaluation/bilingual_context_review.json'
        self.source_bytes = self.source_path.read_bytes()
        self.source = json.loads(self.source_bytes)
        self.path = ROOT/'evaluation/bilingual_context_revision_r1.json'
        self.data = json.loads(self.path.read_text())

    def test_parent_lineage_and_preserved_original_texts(self):
        parents = {c['id']: c for c in self.source['cases']}
        self.assertEqual(set(parents), {c['parent_id'] for c in self.data['cases']})
        self.assertEqual(12, len(self.data['cases']))
        self.assertEqual(12, len({c['id'] for c in self.data['cases']}))
        for c in self.data['cases']:
            p = parents[c['parent_id']]
            self.assertEqual(content_digest(p), c['parent_content_digest'])
            self.assertEqual(p['texts'], c['original_texts'])
            self.assertEqual(proposal_digest(c), c['content_digest'])

    def test_no_approval_or_training_inherited(self):
        for c in self.data['cases']:
            self.assertEqual('pending_human', c['review']['status'])
            self.assertIsNone(c['review']['reviewer'])
            self.assertIsNone(c['review']['label'])
            self.assertIsNone(c['review']['translation'])
            self.assertFalse(c['review']['inherited_approval'])
            self.assertFalse(c['training_allowed'])
            self.assertFalse(c['independent_holdout'])
            self.assertEqual('synthetic_no_external_evidence', c['verification']['status'])
            self.assertTrue(c['verification']['required_evidence'])

    def test_old_scorer_rejects_new_schema_before_any_score(self):
        with self.assertRaisesRegex(ValueError, 'Unsupported schema'):
            score(self.data, {'predictions': []})

    def test_decision_context_and_change_metadata_are_digest_bound(self):
        case = self.data['cases'][0]
        for key in ('candidate_relation','limits_and_unresolved', 'introduced_assumptions_or_changes'):
            changed = copy.deepcopy(case); changed[key] += ' EDIT'
            self.assertNotEqual(proposal_digest(changed), case['content_digest'])
        for language in ('ko','en'):
            changed = copy.deepcopy(case)
            changed['texts'][language]['context'] += ' EDIT'
            self.assertNotEqual(proposal_digest(changed), case['content_digest'])

    def test_render_and_builder_match_current_draft(self):
        fresh = build(self.source)
        self.assertEqual(fresh, self.data)
        text = (ROOT/'evaluation/BILINGUAL_REVISION_R1.md').read_text()
        self.assertEqual(render(self.data), text)
        for c in self.data['cases']:
            for lang in ('ko','en'):
                for part in ('a','b','context'):
                    self.assertIn(c['texts'][lang][part], text)
            self.assertIn(c['limits_and_unresolved'], text)

    def test_rerun_refuses_overwrite_and_leaves_originals_unchanged(self):
        files = [self.source_path, self.path, ROOT/'evaluation/BILINGUAL_REVISION_R1.md',
                 ROOT/'evaluation/BILINGUAL_REVIEW_COMPANION.md']
        before = [p.read_bytes() for p in files]
        for tool in ('build_context_revision.py', 'build_review_companion.py'):
            r = subprocess.run([sys.executable, str(ROOT/'tools'/tool)], capture_output=True, text=True)
            self.assertNotEqual(0, r.returncode)
            self.assertIn('Refusing to overwrite', r.stderr)
            self.assertEqual(before, [p.read_bytes() for p in files])


if __name__ == '__main__':
    unittest.main()
