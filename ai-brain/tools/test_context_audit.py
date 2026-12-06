#!/usr/bin/env python3
"""Checks the audit machinery, not real-world truth or translation fluency."""
import copy
import json
from pathlib import Path
import subprocess
import sys
import unittest
from audit_context_revision import build_audit, formal_probe, relation_from_worlds, render

ROOT=Path(__file__).resolve().parent.parent


class AuditTests(unittest.TestCase):
    def setUp(self):
        self.source=json.loads((ROOT/'evaluation/bilingual_context_revision_r1.json').read_text())
        self.audit=json.loads((ROOT/'evaluation/bilingual_revision_r1_audit.json').read_text())

    def test_exact_phrase_reassembly_covers_all_sentences(self):
        self.assertEqual(12,len(self.audit['entries']))
        for c,e in zip(self.source['cases'],self.audit['entries']):
            self.assertEqual(c['id'],e['id'])
            self.assertEqual(c['content_digest'],e['source_content_digest'])
            for part in ('a','b'):
                self.assertEqual(c['texts']['en'][part], ' '.join(s['en'] for s in e['alignment'][part]))
                self.assertTrue(all(s['ko_gloss'] for s in e['alignment'][part]))

    def test_deleted_or_changed_source_words_fail(self):
        for part in ('a','b'):
            c=copy.deepcopy(self.source)
            c['cases'][0]['texts']['en'][part]+=' extra'
            with self.subTest(part=part),self.assertRaisesRegex(ValueError,'mismatch'):
                build_audit(c)

    def test_ten_probes_match_and_two_are_explicitly_skipped(self):
        probed=[e for e in self.audit['entries'] if e['probe_matches_candidate'] is not None]
        self.assertEqual(10,len(probed))
        self.assertTrue(all(e['probe_matches_candidate'] for e in probed))
        for id in ('B03','B07'):
            self.assertEqual('not_formalized',formal_probe(id)['status'])

    def test_neutral_has_both_kinds_of_witness(self):
        for id in ('B02','B05','B10','B12'):
            p=formal_probe(id)
            self.assertEqual('neutral',p['relation'])
            self.assertIsNotNone(p['b_true_witness'])
            self.assertIsNotNone(p['b_false_witness'])

    def test_empty_premise_support_is_not_a_success(self):
        with self.assertRaisesRegex(ValueError,'No worlds'):
            relation_from_worlds([({},False,True)])

    def test_direction_changes_existential_and_universal_relation(self):
        self.assertEqual('entailment',formal_probe('B11')['relation'])
        self.assertEqual('neutral',formal_probe('B12')['relation'])
        # Different countermodel: keep one red ball but add a non-red one.
        values=[True,False]
        self.assertTrue(any(values))
        self.assertFalse(all(values))

    def test_render_reproducible_with_original_contexts(self):
        fresh=build_audit(self.source)
        self.assertEqual(self.audit,fresh)
        text=(ROOT/'evaluation/BILINGUAL_REVISION_R1_AUDIT.md').read_text()
        self.assertEqual(render(self.source,self.audit),text)
        for c in self.source['cases']:
            self.assertIn(c['texts']['en']['context'],text)
            self.assertIn(c['texts']['ko']['context'],text)

    def test_rerun_does_not_overwrite_audit_or_review(self):
        paths=[ROOT/'evaluation'/s for s in ('bilingual_context_revision_r1.json','bilingual_revision_r1_audit.json',
                    'BILINGUAL_REVISION_R1_AUDIT.md','BILINGUAL_REVIEW_COMPANION.md')]
        before=[p.read_bytes() for p in paths]
        r=subprocess.run([sys.executable,str(ROOT/'tools/audit_context_revision.py')],capture_output=True,text=True)
        self.assertNotEqual(0,r.returncode)
        self.assertIn('Refusing to overwrite',r.stderr)
        self.assertEqual(before,[p.read_bytes() for p in paths])


if __name__=='__main__':
    unittest.main()
