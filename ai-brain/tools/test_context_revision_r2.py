#!/usr/bin/env python3
"""Version and scope safeguards for two r2 proposals; not meaning certification."""
import copy
import json
from pathlib import Path
import subprocess
import sys
import unittest
from build_context_revision_r2 import build, content_digest, render
from score_bilingual_context import score
ROOT=Path(__file__).resolve().parent.parent


class RevisionR2Tests(unittest.TestCase):
    def setUp(self):
        self.source=json.loads((ROOT/'evaluation/bilingual_context_revision_r1.json').read_text())
        self.audit=json.loads((ROOT/'evaluation/bilingual_context_instructions_audit.json').read_text())
        self.result=json.loads((ROOT/'evaluation/bilingual_context_revision_r2.json').read_text())

    def test_only_two_contexts_changed_and_ab_kept(self):
        parents={c['id']:c for c in self.source['cases']}
        self.assertEqual({'B04-r2','B06-r2'},{c['id'] for c in self.result['proposals']})
        for c in self.result['proposals']:
            p=parents[c['parent_id']]
            self.assertEqual(p['content_digest'],c['parent_content_digest'])
            self.assertEqual(p['texts'],c['parent_texts'])
            self.assertEqual(c['content_digest'],content_digest(c))
            for lang in ('ko','en'):
                for part in ('a','b'):self.assertEqual(p['texts'][lang][part],c['texts'][lang][part])
                self.assertNotEqual(p['texts'][lang]['context'],c['texts'][lang]['context'])

    def test_new_assumptions_bound_in_digest(self):
        c=copy.deepcopy(self.result['proposals'][1])
        c['texts']['en']['context']=c['texts']['en']['context'].replace('No strand is unclassified.','Some strands are unclassified.')
        self.assertNotEqual(content_digest(c),self.result['proposals'][1]['content_digest'])

    def test_no_approval_or_evidence_inheritance(self):
        for c in self.result['proposals']:
            self.assertEqual('pending_human',c['review']['status'])
            self.assertFalse(c['review']['inherited_approval'])
            self.assertIsNone(c['review']['label'])
            self.assertIsNone(c['review']['translation'])
            self.assertFalse(c['training_allowed'])
            self.assertEqual('synthetic_no_external_evidence',c['verification']['status'])
        with self.assertRaisesRegex(ValueError,'Unsupported schema'):score(self.result,{'predictions':[]})

    def test_stale_audit_rejected(self):
        changed=copy.deepcopy(self.source)
        changed['cases'][0]['texts']['en']['a']+=' changed'
        with self.assertRaisesRegex(ValueError,'source mismatch'):build(changed,self.audit)

    def test_contextual_b05_kept_without_white_insertion(self):
        p=next(c for c in self.source['cases'] if c['id']=='B05-r1')
        self.assertEqual(p['texts'],self.result['b05_context_review']['source_texts'])
        self.assertEqual(p['content_digest'],self.result['b05_context_review']['source_content_digest'])
        self.assertNotIn('white',self.result['b05_context_review']['source_texts']['en']['a'])

    def test_build_render_and_rerun_do_not_overwrite(self):
        self.assertEqual(build(self.source,self.audit),self.result)
        text=(ROOT/'evaluation/BILINGUAL_REVISION_R2.md').read_text()
        self.assertEqual(render(self.result),text)
        paths=[ROOT/'evaluation'/n for n in ('bilingual_context_revision_r1.json','BILINGUAL_REVISION_R1.md',
               'BILINGUAL_REVIEW_COMPANION.md','bilingual_context_revision_r2.json','BILINGUAL_REVISION_R2.md')]
        before=[p.read_bytes() for p in paths]
        r=subprocess.run([sys.executable,str(ROOT/'tools/build_context_revision_r2.py')],capture_output=True,text=True)
        self.assertNotEqual(0,r.returncode);self.assertIn('Refusing to overwrite',r.stderr)
        self.assertEqual(before,[p.read_bytes() for p in paths])


if __name__=='__main__':unittest.main()
