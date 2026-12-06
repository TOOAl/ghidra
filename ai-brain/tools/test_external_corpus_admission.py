#!/usr/bin/env python3
import unittest
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from brain_engine.external_corpus_admission import assess_candidate,REQUIRED


class ExternalCorpusAdmissionTests(unittest.TestCase):
    def test_missing_evidence_blocks_use(self):
        result=assess_candidate({})
        self.assertEqual(set(result['unresolved']),set(REQUIRED))
        self.assertFalse(result['may_download'])
        self.assertFalse(result['may_train'])
        self.assertFalse(result['may_install_weights'])

    def test_caller_claims_do_not_certify_rights(self):
        claimed={key:{'status':'reviewed','reference':'unverified caller statement'} for key in REQUIRED}
        result=assess_candidate(claimed)
        self.assertEqual(result['decision'],'manual_external_review_required')
        self.assertFalse(result['rights_certified'])
        self.assertFalse(result['may_train'])
        with self.assertRaises(ValueError):assess_candidate({'unrecognized':True})
        with self.assertRaises(ValueError):assess_candidate({'primary_source_rights':True})
        with self.assertRaises(ValueError):assess_candidate({'primary_source_rights':{'status':[], 'reference':'x'}})


if __name__=='__main__':unittest.main()
