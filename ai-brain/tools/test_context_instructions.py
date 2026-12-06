#!/usr/bin/env python3
"""Mechanical coverage/version protections, not semantic or human review."""
import copy
import json
from pathlib import Path
import subprocess
import sys
import unittest
from audit_context_instructions import build, render
ROOT=Path(__file__).resolve().parent.parent


class ContextInstructionTests(unittest.TestCase):
    def setUp(self):
        self.source=json.loads((ROOT/'evaluation/bilingual_context_revision_r1.json').read_text())
        self.report=json.loads((ROOT/'evaluation/bilingual_context_instructions_audit.json').read_text())

    def test_twelve_contexts_are_reassembled_exactly(self):
        self.assertEqual(12,len(self.report['entries']))
        for c,e in zip(self.source['cases'],self.report['entries']):
            self.assertEqual(c['id'],e['id'])
            self.assertEqual(c['content_digest'],e['source_content_digest'])
            self.assertEqual(c['texts']['en']['context'],' '.join(s['en'] for s in e['segments']))
            self.assertTrue(all(s['ko_gloss'] for s in e['segments']))

    def test_changed_negation_or_words_rejected(self):
        changed=copy.deepcopy(self.source)
        changed['cases'][2]['texts']['en']['context']=changed['cases'][2]['texts']['en']['context'].replace('not supplied','supplied')
        with self.assertRaisesRegex(ValueError,'mismatch'): build(changed)

    def test_new_wording_issues_remain_proposals_not_approvals(self):
        entries={e['id']:e for e in self.report['entries']}
        for id in ('B04-r1','B06-r1'):
            self.assertTrue(entries[id]['risk']['proposal_en'])
            self.assertTrue(entries[id]['risk']['proposal_ko'])
        for c in self.source['cases']:
            self.assertEqual('pending_human',c['review']['status'])
            self.assertFalse(c['review']['inherited_approval'])

    def test_sources_and_reproducible_render(self):
        self.assertEqual(build(self.source),self.report)
        self.assertEqual(render(self.source,self.report),(ROOT/'evaluation/BILINGUAL_CONTEXT_INSTRUCTIONS_AUDIT.md').read_text())
        for s in self.report['sources']:
            expected = 'official_grammar_search_excerpt_only' if s['id']=='D02' else 'official_dictionary_search_excerpt_only'
            self.assertEqual(expected,s['review_level'])
            self.assertTrue(s['does_not_prove'])

    def test_no_overwrite_or_source_changes_on_rerun(self):
        names=('bilingual_context_revision_r1.json','BILINGUAL_REVISION_R1.md','BILINGUAL_REVIEW_COMPANION.md',
               'bilingual_context_instructions_audit.json','BILINGUAL_CONTEXT_INSTRUCTIONS_AUDIT.md')
        paths=[ROOT/'evaluation'/n for n in names];before=[p.read_bytes() for p in paths]
        r=subprocess.run([sys.executable,str(ROOT/'tools/audit_context_instructions.py')],capture_output=True,text=True)
        self.assertNotEqual(0,r.returncode);self.assertIn('Refusing to overwrite',r.stderr)
        self.assertEqual(before,[p.read_bytes() for p in paths])


if __name__=='__main__': unittest.main()
